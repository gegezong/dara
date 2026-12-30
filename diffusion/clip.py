import os
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from .base import GraphDiffusion
from utils.image import save_img
from utils.visualization import viz_normalization
from utils.evaluation import multi_thresholding
from utils.graph import energy_fn as energy_fn_base
from skimage import filters


class GraphDiffusionCLIP(GraphDiffusion):

    def __init__(
        self, *args, load_dino, relev, reg_bandwidth=None, logreg=None,
        reliable_support=None, dino_features=None, support_view_count=None, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.support_view_count = support_view_count
        self.reliable_support = reliable_support
        self.dino_features = dino_features
        self.load_dino = load_dino
        self.relev = relev
        self.reg_bandwidth = reg_bandwidth
        self.logreg_fn = None
        self.logreg = logreg
        self.Z = self.compute_Z()
        self.construct()

    def __call__(self, **kwargs):
        if self.knn_neighbor_indices is None:
            self.compute_knn_graph()
            self.precompute_weights()
        similarities = self.compute_similarities()
        reg_similarities = self.compute_regularizer()
        diffused_features = self.run_diffusion(similarities, unary_term=reg_similarities, **kwargs)
        return diffused_features

    def construct(self):
        a = self.relev.min(dim=1, keepdim=True).values
        b = self.relev.max(dim=1, keepdim=True).values
        span=(b-a).clamp_min(self.eps) if self.reliable_support is not None else b-a
        self.nrel = (self.relev - a) / span
        if self.reliable_support is not None:
            self.mask=torch.stack([r > filters.threshold_otsu(r[r>.5].cpu().numpy())
                                   if (r>.5).any() else torch.zeros_like(r,dtype=torch.bool) for r in self.nrel])
            self.initial_features=torch.stack([r*(r >= min(r.quantile(.999).item(),multi_thresholding(r[m].cpu().numpy(),degree=2)))
                                               if m.any() else torch.zeros_like(r) for r,m in zip(self.relev,self.mask)]).T
            self.degenerate_queries=[]
            return
        self.mask = torch.stack(
            [r > filters.threshold_otsu(r[r > .5].cpu().numpy()) for r in self.nrel]
        )
        self.initial_features = torch.stack(
            [
                r * (r >= min(r.quantile(.999).item(), multi_thresholding(r[m].cpu().numpy(), degree=2)))
                for r, m in zip(self.relev, self.mask)
            ]
        ).T
        print(
            "Number of positive nodes per prompt at graph initialization:",
            list(map(int, (self.initial_features>0).sum(dim=0).cpu().numpy()))
        )

    def compute_similarities(self):
        return self.energy_fn(self.similarities, self.feature_bandwidth)

    def precompute_weights(self):
        dinov2_features = (self.dino_features if self.dino_features is not None
                           else torch.from_numpy(np.load(self.load_dino)).cuda())
        if len(dinov2_features) != len(self.gaussian._xyz):
            raise ValueError('DINO rows must match graph Gaussian indices')
        dinov2_features = self.normalize_features(dinov2_features)
        self.precompute_similarities(dinov2_features)
        if self.logreg:
            dinov2_features = dinov2_features.cpu().numpy()
            probas = []
            for query_idx,mask in enumerate(self.mask):
                if self.reliable_support is not None:
                    effective=mask[self.Z.reshape(-1)>0]
                    if effective.numel()==0 or effective.unique().numel()<2:
                        self.degenerate_queries.append(query_idx)
                        # No two-class weighted regression can be fit. Keep the observed binary seed
                        # policy explicitly, with unsupported nodes set to zero; never alter GT.
                        probas.append((mask & (self.Z.reshape(-1)>0)).cpu().numpy().astype(np.float32))
                        continue
                logreg = LogisticRegression(
                    C=self.logreg, max_iter=1000, class_weight="balanced"
                ).fit(
                    dinov2_features,
                    mask.cpu().numpy().astype(int),
                    sample_weight=self.Z.squeeze().cpu().numpy(),
                )
                probas.append(logreg.predict_proba(dinov2_features)[:, 1])
            self.probas = torch.from_numpy(np.stack(probas)).cuda().type(torch.float32)
        else:
            masked_relev = (self.relev * self.mask)[:, :, None]
            average_features = (dinov2_features[None] * masked_relev).sum(
                dim=1
            ) / (masked_relev.sum(dim=1).clamp_min(self.eps) if self.reliable_support is not None else masked_relev.sum(dim=1))
            average_features /= 1e-6 + average_features.norm(dim=-1, keepdim=True)
            self.probas = torch.einsum(
                "md,nd->mn", average_features, dinov2_features
            )
            distance=2-2*self.probas
            self.probas = (distance.clamp_min(0) if self.reliable_support is not None else distance)**.5

    def precompute_similarities(self, features):
        if self.reliable_support is None:
            return super().precompute_similarities(features)
        # Same per-edge norm and neighbor ordering; bound the N x K x C temporary.
        self.similarities=torch.empty(self.knn_neighbor_indices.shape,device=features.device,dtype=features.dtype)
        for start in range(0,len(features),4096):
            stop=min(start+4096,len(features))
            self.similarities[start:stop]=torch.norm(
                features[start:stop,None]-features[self.knn_neighbor_indices[start:stop]],dim=-1)

    def compute_knn_graph(self):
        if self.reliable_support is not None:
            n=len(self.gaussian._xyz)
            if n==0: raise ValueError('Empty graph has no neighbors')
            if n==1:
                self.knn_neighbor_indices=np.zeros((1,1),dtype=np.int64)
                return
            # Existing query_neighbors includes the node itself (requested k + 1).
            from utils.graph import query_neighbors
            self.knn_neighbor_indices,_=query_neighbors(self.gaussian._xyz.detach(),
                                                        num_neighbors=min(self.num_neighbors,n-1))
            return
        super().compute_knn_graph()

    def compute_Z(self):
        if self.reliable_support is not None:
            if self.support_view_count is not None and self.support_view_count < 1:
                raise ValueError('support_view_count must be positive')
            support = self.reliable_support.reshape(-1, 1)
            if len(support) != len(self.gaussian._xyz) or not torch.isfinite(support).all() or (support < 0).any():
                raise ValueError('Invalid reliable graph support')
            return support / (self.support_view_count if self.support_view_count is not None else max(len(self.cameras), 1))
        feat_3d = torch.ones_like(self.gaussian._xyz)
        weights = torch.zeros_like(self.gaussian._opacity)
        feat_2d = torch.ones_like(self.render_fn(feat_3d, self.cameras[0]))
        for cam in self.cameras:
            self.gaussian.apply_weights(cam, feat_3d, weights, feat_2d)
        return weights / len(self.cameras)

    def energy_fn(self, x, bandwidth):
        median = torch.zeros(len(x), device="cuda", dtype=torch.float32)[:, None]
        amax = torch.argmax(self.relev, dim=0)
        for n in range(len(self.relev)):
            if torch.any(self.mask[n]):
                median[amax == n] = x[self.mask[n]].median()
        return torch.exp(-(x**2) / (bandwidth * median**2 + 1e-8))

    def compute_regularizer(self):
        if self.logreg:
            return (self.probas ** (1 / self.reg_bandwidth)).T
        if self.reliable_support is not None:
            median=self.probas.median(dim=1,keepdim=True).values
            denom=self.reg_bandwidth*median**2
            denom=torch.where(denom>0,denom,torch.full_like(denom,self.eps))
            return torch.exp(-(self.probas**2)/denom).T
        return energy_fn_base(self.probas, self.reg_bandwidth, dim=1).T
