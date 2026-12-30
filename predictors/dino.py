from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from dinov2.model import DINOv2
from utils.config import config_to_instance
from utils.image import resize, image_from_path
from .base import BaseDataset

class DINOv2Dataset(BaseDataset):
    def __init__(
        self,
        *args,
        dino_cfg,
        dino_ckpt,
        n_components,
        sliding_window=None,
        eigval_weighting=False,
        use_cuda=True,
        pca_subsample=500000,
        inference_mode=False,
        bounded_pca=False,
        model_device="cuda",
        resize_to_camera=False,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.model_device = torch.device(model_device)
        self.resize_to_camera = resize_to_camera
        self.model = DINOv2(dino_cfg, dino_ckpt, device=self.model_device)
        self.inference_mode = inference_mode
        if inference_mode: self.model.eval()
        self.n_components = n_components
        self.sliding_window = None
        if sliding_window is not None:
            self.sliding_window = config_to_instance(**sliding_window)
        self.eigval_weighting = eigval_weighting
        self.use_cuda = use_cuda
        self.pca_subsample = pca_subsample
        if bounded_pca:
            if self.sliding_window is not None or not inference_mode:
                raise ValueError("Bounded DINO extraction requires full-image frozen inference")
            self.extract_bounded()
        else:
            self.extract()

    def __getitem__(self, idx):
        feat = torch.from_numpy(self.features[idx]).cuda()
        if hasattr(self, "patch_shapes"):
            h, w, hr, wr = self.patch_shapes[idx]
            feat = feat.T.reshape(self.n_components, hr // 14, wr // 14)
            if self.eigval_weighting:
                feat = feat * self.eigvals.to(feat.device)[:, None, None]
            feat = nn.functional.interpolate(feat[None], size=(h, w), mode="bilinear")[0]
            return feat, self.cameras[idx]
        if self.sliding_window is not None:
            split_indices = np.cumsum(self.h * self.w * np.ones(self.n_patch).astype(int))
            feat = np.split(feat, split_indices[:-1], axis=0)
            feat = list(map(lambda x: x.T.reshape(self.n_components, self.h, self.w), feat))
            feat = self.sliding_window.fill(
                feat,
                self.sliding_window.indices[idx],
                (self.Hr, self.Wr),
                lambda i, img: resize(img, self.sliding_window.sizes[i]),
            )
        else:
            feat = feat.T.view(self.n_components, self.Hr // 14, self.Wr // 14)
        if self.eigval_weighting:
            feat.mul_(self.eigvals[:,None,None])
        feat = nn.functional.interpolate(
            feat[None], size=(self.H, self.W), mode="bilinear"
        ).squeeze(0)
        return feat, self.cameras[idx]

    def extract(self):
        print("Computing PCA...")
        features = None
        n_patch = 1
        for i, cam in enumerate(self.cameras):
            img = image_from_path(self.directory, cam.image_name, normalize=True)
            H, W = img.shape[1:]
            Hr, Wr = (H // 14) * 14, (W // 14) * 14
            img = nn.functional.interpolate(
                img[None], size=(Hr, Wr), mode="bilinear"
            ).squeeze()
            if self.sliding_window is not None:
                patches = self.sliding_window(img)
                patches = list(map(self.model.predict, patches))
                n_patch = len(patches)
                D, h, w = patches[0].shape
                flatten_fn = lambda x: x.view(D,-1) if self.use_cuda else x.view(D,-1).cpu().numpy()
                _features = list(map(flatten_fn, patches))
                _features = torch.hstack(_features).T
            else:
                feat = self.model.predict(img)
                D, h, w = feat.shape
                flatten_fn = lambda x: x.view(D,-1) if self.use_cuda else x.view(D,-1).cpu().numpy()
                _features = flatten_fn(feat).T
            npix = h*w*n_patch
            if features is None:
                if self.use_cuda:
                    features = torch.empty((npix*len(self.cameras), D), device='cuda', dtype=torch.float32)
                else:
                    features = np.empty((npix*len(self.cameras), D), dtype=np.float32)
            features[i*npix:(i+1)*npix] = _features
        features = self.apply_pca(features)
        split_indices = np.cumsum(npix * np.ones(len(self.cameras)).astype(int))
        self.features = np.split(features, split_indices[:-1], axis=0)
        self.n_patch = n_patch
        self.h, self.w = h, w
        self.H, self.W = H, W
        self.Hr, self.Wr = Hr, Wr

    @torch.no_grad()
    def extract_bounded(self):
        """Standardize across views and fit the LUDVIG PCA on sampled patch rows."""
        self.patch_shapes = []
        self.features = []
        counts = [0]
        total = squares = 0
        with TemporaryDirectory(prefix="dara-dino-") as scratch:
            paths = []
            for idx, cam in enumerate(self.cameras):
                image = image_from_path(self.directory, cam.image_name, normalize=True).to(self.model_device)
                if self.resize_to_camera:
                    image = nn.functional.interpolate(
                        image[None], size=(cam.image_height, cam.image_width),
                        mode="bilinear", align_corners=False)[0]
                h, w = image.shape[-2:]
                hr, wr = (h // 14) * 14, (w // 14) * 14
                patches = self.model.predict(image).flatten(1).T
                self.patch_shapes.append((h, w, hr, wr))
                rows = patches.float()
                total = total + rows.sum(dim=0, dtype=torch.float64)
                squares = squares + rows.square().sum(dim=0, dtype=torch.float64)
                counts.append(counts[-1] + len(rows))
                paths.append(Path(scratch) / f"{idx}.npy")
                np.save(paths[-1], patches.cpu().numpy())
            # Match the full-view sample mean and unbiased standard deviation.
            n = counts[-1]
            if n < self.n_components:
                raise ValueError("Too few DINO patch tokens for the configured PCA")
            mean = (total / n).float()
            std = ((squares - total.square() / n) / max(n - 1, 1)).clamp_min(0).sqrt().float().clamp_min(1e-8)
            sample_ids = (np.random.choice(n, self.pca_subsample, replace=False)
                          if n > self.pca_subsample else np.arange(n))
            order = np.argsort(sample_ids)
            boundaries = np.searchsorted(sample_ids[order], counts)
            sample = np.empty((len(sample_ids), len(mean)), dtype=np.float32)
            for idx, path in enumerate(paths):
                ids = order[boundaries[idx]:boundaries[idx + 1]]
                if len(ids):
                    patch_data = np.load(path, mmap_mode="r")
                    sample[ids] = patch_data[sample_ids[ids] - counts[idx]]
            sample -= mean.cpu().numpy()
            sample /= std.cpu().numpy()
            pca = PCA(n_components=self.n_components).fit(sample)
            del sample, self.model
            components = torch.as_tensor(pca.components_.T, device=mean.device)
            center = torch.as_tensor(pca.mean_, device=mean.device)
            self.eigvals = torch.as_tensor(pca.singular_values_, device=mean.device)
            for path in paths:
                rows = torch.as_tensor(np.load(path), device=mean.device).float()
                self.features.append((((rows - mean) / std - center) @ components).cpu().numpy())

    def apply_pca(self, features):
        pca = PCA(n_components=self.n_components)
        if self.use_cuda:
            features -= features.mean(dim=0)
            features /= (features.std(dim=0).clamp_min(1e-8) if self.inference_mode else features.std(dim=0))
            pca_on = features
            if len(pca_on)>self.pca_subsample:
                indices = np.random.choice(range(len(pca_on)), self.pca_subsample, replace=False)
                pca_on = pca_on[indices]
            pca.fit(pca_on.cpu().numpy())
            features -= torch.from_numpy(pca.mean_).cuda()
            features = features @ torch.from_numpy(pca.components_.T).cuda()
            features = features.cpu().numpy()
        else:
            features -= features.mean(axis=0)
            features /= features.std(axis=0)
            features = pca.fit_transform(features)
        self.eigvals = torch.from_numpy(pca.singular_values_).cuda()
        return features
