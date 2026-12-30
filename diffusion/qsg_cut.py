import gc
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


class QSGCut:
    """Seeded, Otsu-restricted Query-Sensitive Gaussian Cut.

    This implementation follows the intended QSG pipeline:

      1) Reuse the fixed LUDVIG k-NN/DINO graph.
      2) Use direct text relevance to define:
           - an Otsu candidate set (LUDVIG's existing ``graph_diffusion.mask``),
           - high-confidence positive seeds (top relevance quantile),
           - fixed background/negative seeds outside the Otsu candidate set.
      3) Run seeded graph diffusion only inside the candidate subgraph.
      4) Run s-t graph cut on the same candidate subgraph.
      5) Use the resulting 3D cut as a gate on the continuous LUDVIG-diffused
         relevance before rendering.

    Text relevance enters candidate/seed selection and query-sensitive edge
    agreement. DINO enters through LUDVIG's original edge affinity and its
    query-specific DINO regularizer.

    The class deliberately does NOT run a global 600k-node unconstrained cut:
    outside-Otsu nodes are fixed background seeds, and positive query seeds are
    hard foreground constraints.
    """

    def __init__(
        self,
        graph_diffusion,
        solver_edges_per_node=8,
        seed_quantile=0.999,
        diffusion_max_iterations=100,
        diffusion_tolerance=1e-4,
        pairwise_balance=1.0,
        capacity_scale=1000,
        hard_seed_multiplier=100.0,
        sigma_floor=0.03,
        eps=1e-8,
    ):
        self.gd = graph_diffusion
        self.solver_edges_per_node = int(solver_edges_per_node)
        self.seed_quantile = float(seed_quantile)
        self.diffusion_max_iterations = int(diffusion_max_iterations)
        self.diffusion_tolerance = float(diffusion_tolerance)
        self.pairwise_balance = float(pairwise_balance)
        self.capacity_scale = int(capacity_scale)
        self.hard_seed_multiplier = float(hard_seed_multiplier)
        self.sigma_floor = float(sigma_floor)
        self.eps = float(eps)

        if self.solver_edges_per_node <= 0:
            raise ValueError("solver_edges_per_node must be positive.")
        if not (0.0 < self.seed_quantile < 1.0):
            raise ValueError("seed_quantile must be in (0,1).")
        if self.diffusion_max_iterations <= 0:
            raise ValueError("diffusion_max_iterations must be positive.")
        if self.diffusion_tolerance <= 0:
            raise ValueError("diffusion_tolerance must be positive.")
        if self.pairwise_balance <= 0:
            raise ValueError("pairwise_balance must be positive.")
        if self.capacity_scale <= 0:
            raise ValueError("capacity_scale must be positive.")

        if self.gd.knn_neighbor_indices is None or not hasattr(self.gd, "similarities"):
            raise RuntimeError(
                "QSG-Cut must be called after LUDVIG diffusion has built the "
                "k-NN graph and precomputed DINO distances."
            )
        if not hasattr(self.gd, "mask") or not hasattr(self.gd, "nrel"):
            raise RuntimeError(
                "GraphDiffusionCLIP must expose its Otsu candidate mask and "
                "normalized direct text relevancies."
            )

        self.num_nodes = int(self.gd.knn_neighbor_indices.shape[0])
        self._prepare_fixed_graph()

    def _prepare_fixed_graph(self):
        """Cache strongest edges from the fixed LUDVIG graph.

        This is a CPU min-cut / seeded-diffusion sparsification budget only.
        It does not change the LUDVIG baseline graph used for method B.
        """
        with torch.no_grad():
            base_sim = self.gd.compute_similarities()
            base_sim = torch.nan_to_num(
                base_sim, nan=0.0, posinf=0.0, neginf=0.0
            )

            n, k = base_sim.shape
            keep = min(self.solver_edges_per_node, k)

            vals, local_idx = torch.topk(
                base_sim, k=keep, dim=1, largest=True, sorted=False
            )

            knn = self.gd.knn_neighbor_indices
            if torch.is_tensor(knn):
                knn_t = knn.to(device=local_idx.device, dtype=torch.long)
            else:
                knn_t = torch.as_tensor(
                    knn, device=local_idx.device, dtype=torch.long
                )
            nbr = torch.gather(knn_t, 1, local_idx)

            self.base_w = (
                vals.detach().cpu().numpy().astype(np.float32, copy=False).reshape(-1)
            )
            self.v = (
                nbr.detach().cpu().numpy().astype(np.int32, copy=False).reshape(-1)
            )

        self.u = np.repeat(np.arange(n, dtype=np.int32), keep)
        valid = (
            (self.u != self.v)
            & np.isfinite(self.base_w)
            & (self.base_w > 0)
        )
        self.u = self.u[valid]
        self.v = self.v[valid]
        self.base_w = self.base_w[valid]
        self.fixed_k = int(k)

        print(
            f"[QSG-Cut v2] Fixed graph cache: N={self.num_nodes}, "
            f"LUDVIG k={self.fixed_k}, solver edges/node={keep}, "
            f"directed cached edges={len(self.u)}."
        )

    def _normalized_diffusion(self, diffusion_rel, candidate):
        """Normalize standard LUDVIG diffusion relevance inside one candidate set."""
        x = diffusion_rel.detach().float().cpu().numpy().astype(np.float32, copy=False)
        vals = x[candidate]
        if vals.size == 0:
            return np.zeros_like(x, dtype=np.float32)

        lo = float(np.quantile(vals, 0.01))
        hi = float(np.quantile(vals, 0.99))
        if hi - lo <= self.eps:
            lo = float(vals.min())
            hi = float(vals.max())
        out = np.clip((x - lo) / (hi - lo + self.eps), 0.0, 1.0)
        return out.astype(np.float32, copy=False)

    def _query_edge_weights(self, q, text_score, candidate):
        """DINO/LUDVIG affinity × query-DINO regularizer × text agreement."""
        # LUDVIG's query-specific DINO node regularizer, shape [N, P].
        reg_all = self.gd.compute_regularizer()
        reg = (
            reg_all[:, q]
            .detach()
            .float()
            .cpu()
            .numpy()
            .astype(np.float32, copy=False)
        )
        reg = np.clip(reg, 0.0, None)

        delta = np.abs(text_score[self.u] - text_score[self.v]).astype(
            np.float32, copy=False
        )

        # Estimate query bandwidth from candidate-internal text differences.
        internal = candidate[self.u] & candidate[self.v]
        sample = delta[internal]
        if sample.size:
            stride = max(1, sample.size // 250_000)
            sample = sample[::stride]
            positive = sample[sample > self.eps]
            sigma = float(np.median(positive)) if positive.size else self.sigma_floor
        else:
            sigma = self.sigma_floor
        sigma = max(sigma, self.sigma_floor)

        text_agreement = np.exp(
            -0.5 * (delta / sigma) ** 2
        ).astype(np.float32, copy=False)

        reg_pair = np.sqrt(
            np.maximum(reg[self.u], 0.0) * np.maximum(reg[self.v], 0.0)
        ).astype(np.float32, copy=False)

        w = self.base_w * reg_pair * text_agreement
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32, copy=False
        )
        return w, sigma

    def _build_candidate_graph(self, candidate, edge_w):
        """Build the candidate-only graph and background boundary penalties."""
        cand_idx = np.flatnonzero(candidate).astype(np.int32, copy=False)
        m = int(cand_idx.size)
        global_to_local = np.full(self.num_nodes, -1, dtype=np.int32)
        global_to_local[cand_idx] = np.arange(m, dtype=np.int32)

        cu = candidate[self.u]
        cv = candidate[self.v]

        # Candidate-candidate edges.
        internal = cu & cv & (edge_w > 0)
        gu = self.u[internal]
        gv = self.v[internal]
        w = edge_w[internal]

        lu = global_to_local[gu]
        lv = global_to_local[gv]

        # Symmetrize exactly at the sparse-matrix level. Duplicate mutual k-NN
        # edges are summed, matching LUDVIG's coalesced symmetric construction.
        rows = np.concatenate([lu, lv])
        cols = np.concatenate([lv, lu])
        data = np.concatenate([w, w]).astype(np.float32, copy=False)

        W = csr_matrix((data, (rows, cols)), shape=(m, m), dtype=np.float32)
        W.sum_duplicates()
        W.eliminate_zeros()

        # Nodes outside the Otsu candidate are fixed negative/background seeds.
        # Their edges contribute to a boundary degree. During seeded diffusion
        # they carry value 0; during graph cut they penalize assigning a boundary
        # candidate node to foreground.
        cross = (cu ^ cv) & (edge_w > 0)
        cross_u = self.u[cross]
        cross_v = self.v[cross]
        cross_w = edge_w[cross]

        cand_global = np.where(candidate[cross_u], cross_u, cross_v)
        cand_local = global_to_local[cand_global]
        boundary = np.bincount(
            cand_local,
            weights=cross_w,
            minlength=m,
        ).astype(np.float32, copy=False)

        del global_to_local, rows, cols, data
        return cand_idx, W, boundary

    def _seeded_diffusion(self, W, boundary, positive_local):
        """Harmonic seeded diffusion with positive seeds=1, outside candidate=0."""
        m = W.shape[0]
        f = np.zeros(m, dtype=np.float32)
        if positive_local.size == 0:
            return f, 0

        f[positive_local] = 1.0

        internal_degree = np.asarray(W.sum(axis=1)).reshape(-1).astype(
            np.float32, copy=False
        )
        denom = internal_degree + boundary + self.eps

        seed_mask = np.zeros(m, dtype=np.bool_)
        seed_mask[positive_local] = True
        unknown = ~seed_mask

        used_iter = 0
        for it in range(self.diffusion_max_iterations):
            new_f = (W @ f) / denom
            new_f = np.clip(new_f, 0.0, 1.0).astype(np.float32, copy=False)
            new_f[positive_local] = 1.0

            if np.any(unknown):
                err = float(np.max(np.abs(new_f[unknown] - f[unknown])))
            else:
                err = 0.0

            f = new_f
            used_iter = it + 1
            if err < self.diffusion_tolerance:
                break

        return f, used_iter

    def _solve_candidate_cut(
        self,
        W,
        boundary,
        text_local,
        seeded_local,
        ludvig_diff_local,
        positive_local,
    ):
        """Solve seeded binary Potts cut on the Otsu candidate subgraph."""
        m = W.shape[0]

        # Text evidence + seeded propagation form the QSG unary.
        # The standard LUDVIG diffusion score is included as a third cue because
        # it is the strong segmentation baseline we want QSG to refine, not erase.
        p = (
            text_local + seeded_local + ludvig_diff_local
        ) / 3.0
        p = np.clip(p, 1e-5, 1.0 - 1e-5).astype(np.float32, copy=False)

        d_fg = -np.log(p).astype(np.float32, copy=False)
        d_bg = -np.log(1.0 - p).astype(np.float32, copy=False)

        # Fixed negative seeds live outside the candidate. Cutting an edge from
        # a foreground candidate node to a fixed-background outside node costs
        # its pairwise boundary weight.
        d_fg = d_fg + boundary

        # Auto-calibrate pairwise magnitude; pairwise_balance remains a global
        # method constant instead of a per-scene search.
        degree = np.asarray(W.sum(axis=1)).reshape(-1)
        nz = degree[degree > self.eps]
        med_degree = float(np.median(nz)) if nz.size else 1.0
        pair_scale = self.pairwise_balance / max(med_degree, self.eps)

        Wcut = W.copy()
        Wcut.data = (Wcut.data * pair_scale).astype(np.float32, copy=False)

        # Positive seeds are hard foreground terminals.
        finite_cost = np.concatenate([d_fg, d_bg])
        hard_cost = (
            self.hard_seed_multiplier
            * max(float(np.max(finite_cost)), 1.0)
        )
        d_bg = d_bg.copy()
        d_bg[positive_local] = hard_cost

        source, sink = m, m + 1
        scale = float(self.capacity_scale)

        c_bg = np.maximum(1, np.rint(d_bg * scale)).astype(np.int64)
        c_fg = np.maximum(1, np.rint(d_fg * scale)).astype(np.int64)

        coo = Wcut.tocoo()
        c_pair = np.rint(coo.data * scale).astype(np.int64)
        keep = c_pair > 0

        nodes = np.arange(m, dtype=np.int32)
        rows = np.concatenate([
            np.full(m, source, dtype=np.int32),
            nodes,
            coo.row[keep].astype(np.int32, copy=False),
        ])
        cols = np.concatenate([
            nodes,
            np.full(m, sink, dtype=np.int32),
            coo.col[keep].astype(np.int32, copy=False),
        ])
        data = np.concatenate([
            c_bg,
            c_fg,
            c_pair[keep],
        ])

        capacity = csr_matrix(
            (data, (rows, cols)),
            shape=(m + 2, m + 2),
            dtype=np.int64,
        )
        capacity.sum_duplicates()
        capacity.eliminate_zeros()

        result = maximum_flow(capacity, source, sink, method="dinic")
        residual = capacity - result.flow
        residual.data = (residual.data > 0).astype(np.int8)
        residual.eliminate_zeros()

        order = breadth_first_order(
            residual,
            source,
            directed=True,
            return_predecessors=False,
        )
        selected_local = np.zeros(m, dtype=np.bool_)
        selected_local[order[order < m]] = True

        flow_value = int(result.flow_value)
        solver_nnz = int(capacity.nnz)

        del (
            finite_cost,
            Wcut,
            coo,
            c_pair,
            rows,
            cols,
            data,
            capacity,
            result,
            residual,
            order,
        )
        gc.collect()

        return selected_local, p, flow_value, solver_nnz, pair_scale, med_degree

    def __call__(
        self,
        base_relevancies,
        diffusion_relevancies,
        prompts=None,
    ):
        """Return continuous QSG-gated per-Gaussian relevancies [P, N].

        The cut estimates object support; it does not replace the continuous
        LUDVIG relevance field with a binary feature.  Final output is:
            standard LUDVIG diffusion relevance × QSG cut membership.
        """
        if base_relevancies.ndim != 2 or diffusion_relevancies.ndim != 2:
            raise ValueError("Expected [P,N] base and diffusion relevancies.")
        if base_relevancies.shape != diffusion_relevancies.shape:
            raise ValueError("base_relevancies and diffusion_relevancies must match.")
        if base_relevancies.shape[1] != self.num_nodes:
            raise ValueError("Relevancy node count does not match graph.")

        candidate_masks = self.gd.mask.detach().cpu().numpy().astype(np.bool_)
        text_scores = self.gd.nrel.detach().float().cpu().numpy().astype(
            np.float32, copy=False
        )

        grouped = torch.zeros_like(diffusion_relevancies)

        for q in range(base_relevancies.shape[0]):
            prompt = prompts[q] if prompts is not None else f"query_{q}"

            candidate = candidate_masks[q].copy()
            text_score = text_scores[q]

            # Conservative positive seeds: exactly the top-0.1% style seed used
            # by LUDVIG, but without the old "min(..., multi_threshold)" branch
            # that can turn ~170k Gaussians into positives for some prompts.
            tq = float(np.quantile(text_score, self.seed_quantile))
            positive = (text_score >= tq) & candidate

            if not np.any(positive) and np.any(candidate):
                # Defensive fallback: the strongest candidate becomes a seed.
                cand_idx = np.flatnonzero(candidate)
                positive[cand_idx[np.argmax(text_score[cand_idx])]] = True

            if not np.any(candidate):
                print(f"[QSG-Cut v2] {prompt}: empty Otsu candidate; selecting 0.")
                continue

            edge_w, sigma = self._query_edge_weights(
                q=q,
                text_score=text_score,
                candidate=candidate,
            )
            cand_idx, W, boundary = self._build_candidate_graph(
                candidate=candidate,
                edge_w=edge_w,
            )

            positive_local = np.flatnonzero(positive[cand_idx]).astype(
                np.int32, copy=False
            )
            seeded_local, used_iter = self._seeded_diffusion(
                W=W,
                boundary=boundary,
                positive_local=positive_local,
            )

            ludvig_diff = self._normalized_diffusion(
                diffusion_relevancies[q],
                candidate,
            )
            text_local = text_score[cand_idx]
            ludvig_diff_local = ludvig_diff[cand_idx]

            (
                selected_local,
                unary_score,
                flow_value,
                solver_nnz,
                pair_scale,
                med_degree,
            ) = self._solve_candidate_cut(
                W=W,
                boundary=boundary,
                text_local=text_local,
                seeded_local=seeded_local,
                ludvig_diff_local=ludvig_diff_local,
                positive_local=positive_local,
            )

            selected_global = np.zeros(self.num_nodes, dtype=np.bool_)
            selected_global[cand_idx[selected_local]] = True

            # Preserve continuous standard LUDVIG diffusion relevance inside the
            # cut support. QSG therefore acts as query-sensitive object support
            # pruning, not a destructive 3D binary replacement.
            gate_t = torch.from_numpy(selected_global).to(
                device=diffusion_relevancies.device
            )
            grouped[q] = diffusion_relevancies[q] * gate_t.to(
                diffusion_relevancies.dtype
            )

            print(
                f"[QSG-Cut v2] {prompt}: "
                f"candidate={int(candidate.sum())}/{self.num_nodes} "
                f"({100.0*candidate.mean():.2f}%), "
                f"pos_seed={int(positive.sum())}, "
                f"neg_seed={int((~candidate).sum())}, "
                f"seed_diff_iter={used_iter}, "
                f"text_sigma={sigma:.4f}, "
                f"selected={int(selected_global.sum())}/{self.num_nodes} "
                f"({100.0*selected_global.mean():.3f}%), "
                f"pair_scale={pair_scale:.4f}, "
                f"median_degree={med_degree:.4f}, "
                f"flow={flow_value}, solver_nnz={solver_nnz}."
            )

            del (
                edge_w,
                cand_idx,
                W,
                boundary,
                seeded_local,
                ludvig_diff,
                selected_global,
                gate_t,
                unary_score,
            )
            gc.collect()

        return grouped
