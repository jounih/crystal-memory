"""Hallucination-Aware Global RAG Calibration via Exact-Partition Voronoi Cumulants.

Standard Top-K vector retrieval drops the unretrieved ``N - K`` corpus chunks and
renormalizes softmax / similarity scores strictly inside the Top-K window. As a
result, Top-K retrieval cannot distinguish:
  1. A **sharp** query where the Top-K chunks genuinely hold ``85%`` of global
     corpus relevance mass, from
  2. A **diffuse** synthesis query (where ``500+`` corpus chunks share strong
     relevance so Top-1 cosine is STILL high, yet Top-32 holds ``< 15%`` of global
     mass), or an **out-of-domain** query where mass is smeared uniformly across
     all ``N`` chunks.

``CalibratedGlobalRetriever`` wraps ``ExactPartitionVoronoiMemory`` and augments
each Voronoi cell with an optional exact additive rank-``r`` principal-subspace
covariance sketch plus isotropic orthogonal residual ``(sum_zzT, sum_perp_norm2)``.
At query time, the fine Top-K chunks ``U`` are subtracted **exactly** from their
owning Voronoi cells (``C \\ominus U``) in ``O(K r^2)``, and the unretrieved global
partition sum ``Z_cold`` is estimated across all remaining cells via the closed-form
right-truncated Mills-ratio Gaussian cumulant ``truncated_gaussian_cumulant``.

Every corpus chunk in ``[0, N)`` is accounted for once and only once — yielding an
``O(K + C)`` calibrated ``retrieved_mass_fraction = Z_fine / (Z_fine + Z_cold)``
that triggers adaptive Top-K widening or abstention before generation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from .cumulant_voronoi import ExactPartitionVoronoiMemory, truncated_gaussian_cumulant
from .embedder import TextEmbedder, make_embedder
from .primal_dual_cache import (
    IMSandwichCertificate,
    PrimalDualLRUCacheController,
    bennett_variance_cumulant_ub,
)

RAGCalibrationMode = Literal[
    "sparse_drop",
    "cell_mean",
    "i_projection",
    "untruncated_cumulant",
    "diag_truncated_cumulant",
    "subspace_truncated_cumulant",
    "m_projection",
]


@dataclass(frozen=True)
class RAGChunk:
    """A single indexed text chunk in a calibrated global retrieval corpus."""

    chunk_id: int
    text: str
    source: str = ""
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class CalibratedRAGResult:
    """Calibrated Top-K retrieval result with global partition-mass coverage diagnostics."""

    chunks: List[RAGChunk]
    indices: np.ndarray               # (K_eff,) int64 indices, sorted descending by score
    scores: np.ndarray                # (K_eff,) float64 scaled logits (scale * <q, k>)
    cosines: np.ndarray               # (K_eff,) float64 raw inner products <q, k>
    context_vector: np.ndarray        # (d_v,) exact-partition attention summary over all N chunks
    retrieved_mass_fraction: float    # Z_fine / (Z_fine + Z_cold) in (0, 1] at effective_top_k
    initial_mass_fraction: float      # Z_fine / (Z_fine + Z_cold) at initial top_k before widening
    should_widen_or_abstain: bool     # True iff initial_mass_fraction < coverage_threshold
    widened: bool                     # True iff adaptive widening increased top_k
    abstain: bool                     # True iff final retrieved_mass_fraction < abstain_threshold
    effective_top_k: int              # Final number of retrieved fine chunks |U|
    top1_cosine: float                # Highest raw similarity <q, k_1> (standard naive heuristic)
    top1_topk_margin: float           # <q, k_1> - <q, k_K> within initial Top-K
    cold_chunk_count: int             # Exact remaining cold count N - |U|
    active_cold_cells: int            # Number of non-empty cold Voronoi cells in C \ominus U
    im_sandwich: Optional[IMSandwichCertificate] = None  # Online two-sided I/M partition certificate
    probed_cells: int = 0             # Number of Voronoi cells probed during retrieval


def _l2_normalize_rows(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def _fit_top_r_basis(keys: np.ndarray, rank: int, seed: int = 0) -> np.ndarray:
    """Fast deterministic top-r orthonormal principal basis P in R^{d x r} (P^T P = I_r)."""
    n_samples, dim = keys.shape
    r_eff = min(max(1, int(rank)), dim, n_samples)
    centered = keys - np.mean(keys, axis=0, keepdims=True)

    # Subsample at most 8,192 rows for fast O(n_sub * d^2) or randomized SVD
    if n_samples > 8192:
        rng = np.random.default_rng(seed)
        sub_idx = rng.choice(n_samples, size=8192, replace=False)
        sample = centered[sub_idx]
    else:
        sample = centered

    if r_eff >= dim:
        u_mat, _, vt = np.linalg.svd(sample, full_matrices=False)
        _ = u_mat
        return np.ascontiguousarray(vt[:r_eff].T, dtype=np.float64)

    # 2-iteration randomized subspace SVD: exact to ~1e-4 on decaying neural spectra in <15 ms
    rng = np.random.default_rng(seed + 17)
    oversample = min(dim, r_eff + 12)
    omega = rng.standard_normal((dim, oversample))
    y_mat = sample @ omega
    q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
    for _ in range(2):
        z_mat = sample.T @ q_mat
        q_z, _ = np.linalg.qr(z_mat, mode="reduced")
        y_mat = sample @ q_z
        q_mat, _ = np.linalg.qr(y_mat, mode="reduced")
    b_mat = q_mat.T @ sample
    _, _, vt = np.linalg.svd(b_mat, full_matrices=False)
    return np.ascontiguousarray(vt[:r_eff].T, dtype=np.float64)


class CalibratedGlobalRetriever:
    """Global-partition-calibrated RAG engine built on ``ExactPartitionVoronoiMemory``."""

    def __init__(
        self,
        embeddings: np.ndarray,
        chunks: Optional[Sequence[Union[RAGChunk, str]]] = None,
        *,
        values: Optional[np.ndarray] = None,
        num_cells: int = 128,
        subspace_rank: int = 32,
        scale: float = 25.0,
        normalize: bool = True,
        kmeans_iters: int = 10,
        coverage_threshold: float = 0.50,
        abstain_threshold: float = 0.15,
        embedder: Optional[TextEmbedder] = None,
        seed: int = 0,
    ) -> None:
        raw_k = np.asarray(embeddings, dtype=np.float64)
        if raw_k.ndim != 2 or raw_k.shape[0] == 0:
            raise ValueError("embeddings must be a non-empty 2D array (N, d)")
        if scale <= 0.0:
            raise ValueError("scale must be strictly positive")

        self.normalize = bool(normalize)
        keys = _l2_normalize_rows(raw_k) if self.normalize else np.ascontiguousarray(raw_k)
        vals = keys if values is None else np.ascontiguousarray(values, dtype=np.float64)
        if vals.ndim != 2 or vals.shape[0] != keys.shape[0]:
            raise ValueError("values must be 2D with the same row count N as embeddings")

        self.n_chunks, self.d_k = keys.shape
        self.d_v = vals.shape[1]
        self.scale = float(scale)
        self.coverage_threshold = float(coverage_threshold)
        self.abstain_threshold = float(abstain_threshold)
        self.embedder = embedder

        if chunks is None:
            self.chunks: List[RAGChunk] = [RAGChunk(chunk_id=i, text=f"chunk_{i}") for i in range(self.n_chunks)]
        else:
            if len(chunks) != self.n_chunks:
                raise ValueError(f"len(chunks)={len(chunks)} != embeddings.shape[0]={self.n_chunks}")
            parsed: List[RAGChunk] = []
            for idx, item in enumerate(chunks):
                if isinstance(item, RAGChunk):
                    parsed.append(item)
                else:
                    parsed.append(RAGChunk(chunk_id=idx, text=str(item)))
            self.chunks = parsed

        # Underlying ExactPartitionVoronoiMemory holds Voronoi routing + coordinate-diagonal moments
        self.voronoi = ExactPartitionVoronoiMemory(
            keys=keys,
            values=vals,
            num_cells=min(int(num_cells), self.n_chunks),
            kmeans_iters=kmeans_iters,
            seed=seed,
        )
        self.num_cells = self.voronoi.num_cells

        # Exact additive rank-r PCA subspace covariance + orthogonal isotropic residual per cell
        self.subspace_rank = min(max(1, int(subspace_rank)), self.d_k)
        self.pca_basis = _fit_top_r_basis(self.voronoi.keys, self.subspace_rank, seed=seed)  # (d_k, r)
        self._keys_proj = np.ascontiguousarray(self.voronoi.keys @ self.pca_basis)           # (N, r)
        key_norm2 = np.sum(self.voronoi.keys * self.voronoi.keys, axis=1)
        proj_norm2 = np.sum(self._keys_proj * self._keys_proj, axis=1)
        self._keys_perp2 = np.maximum(key_norm2 - proj_norm2, 0.0)                           # (N,)

        self.cell_sum_z = np.zeros((self.num_cells, self.subspace_rank), dtype=np.float64)
        self.cell_sum_zzT = np.zeros(
            (self.num_cells, self.subspace_rank, self.subspace_rank), dtype=np.float64
        )
        self.cell_sum_k_norm2 = np.zeros(self.num_cells, dtype=np.float64)
        self.cell_sum_perp2 = np.zeros(self.num_cells, dtype=np.float64)

        labels = self.voronoi.labels
        np.add.at(self.cell_sum_z, labels, self._keys_proj)
        np.add.at(self.cell_sum_k_norm2, labels, key_norm2)
        np.add.at(self.cell_sum_perp2, labels, self._keys_perp2)

        # Precompute intact cell ||k_bar||^2 for fast O(1) untouched-cell variance
        self._cell_k_bar_norm2 = np.zeros(self.num_cells, dtype=np.float64)
        non_empty = self.voronoi.cell_count > 0
        if np.any(non_empty):
            k_means = self.voronoi.cell_sum_k[non_empty] / self.voronoi.cell_count[non_empty, None].astype(np.float64)
            self._cell_k_bar_norm2[non_empty] = np.sum(k_means * k_means, axis=1)

        # Aggregate exact outer products & centered radii per cell in O(N r^2) via CSR slices
        offsets = self.voronoi._cell_offsets
        order = self.voronoi._slot_order
        self.cell_radius = np.array([st.radius for st in self.voronoi.cell_chan], dtype=np.float64)
        for c in range(self.num_cells):
            lo, hi = int(offsets[c]), int(offsets[c + 1])
            if hi > lo:
                zc = self._keys_proj[order[lo:hi]]
                self.cell_sum_zzT[c] = zc.T @ zc

    @classmethod
    def from_texts(
        cls,
        texts: Sequence[str],
        *,
        sources: Optional[Sequence[str]] = None,
        embedder: Optional[TextEmbedder] = None,
        embedder_backend: str = "auto",
        batch_size: int = 64,
        num_cells: int = 128,
        subspace_rank: int = 32,
        scale: float = 25.0,
        coverage_threshold: float = 0.50,
        abstain_threshold: float = 0.15,
        seed: int = 0,
    ) -> "CalibratedGlobalRetriever":
        """Embed a text corpus and build a ``CalibratedGlobalRetriever``."""
        if len(texts) == 0:
            raise ValueError("texts must be non-empty")
        emb_engine = embedder if embedder is not None else make_embedder(embedder_backend)
        text_list = [str(t) for t in texts]
        emb_engine.fit(text_list)
        if batch_size > 0 and len(text_list) > batch_size:
            parts = [
                emb_engine.encode(text_list[i : i + batch_size])
                for i in range(0, len(text_list), batch_size)
            ]
            vecs = np.concatenate(parts, axis=0)
        else:
            vecs = emb_engine.encode(text_list)
        chunks = [
            RAGChunk(
                chunk_id=i,
                text=str(texts[i]),
                source="" if sources is None else str(sources[i]),
            )
            for i in range(len(texts))
        ]
        return cls(
            embeddings=vecs,
            chunks=chunks,
            num_cells=num_cells,
            subspace_rank=subspace_rank,
            scale=scale,
            normalize=True,
            coverage_threshold=coverage_threshold,
            abstain_threshold=abstain_threshold,
            embedder=emb_engine,
            seed=seed,
        )

    def _prepare_query_vec(self, query: Union[str, np.ndarray]) -> np.ndarray:
        if isinstance(query, str):
            if self.embedder is None:
                raise ValueError("String query passed but retriever was initialized without an embedder")
            enc = np.asarray(self.embedder.encode([query]), dtype=np.float64)
            q = enc[0] if enc.ndim == 2 else enc
        else:
            q = np.asarray(query, dtype=np.float64)
        if q.ndim != 1 or q.shape[0] != self.d_k:
            raise ValueError(f"Expected 1D query vector of length {self.d_k}, got shape {q.shape}")
        if self.normalize:
            nrm = float(np.linalg.norm(q))
            if nrm > 1e-12:
                q = q / nrm
        return q

    def _single_pass_read(
        self,
        q: np.ndarray,
        *,
        top_k: int,
        n_probe: int,
        sc: float,
        mode: RAGCalibrationMode,
        cumulant_cap: Optional[float],
        lru_controller: Optional[PrimalDualLRUCacheController] = None,
        explicit_probed_cells: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, int, int, IMSandwichCertificate, int]:
        """Execute one Top-K retrieval + exact C \\ominus U cold-partition estimation & I/M sandwich."""
        k_eff = min(max(1, int(top_k)), self.n_chunks)
        all_corpus_scored = False
        if explicit_probed_cells is not None:
            top_cells = np.asarray(explicit_probed_cells, dtype=np.int64)
            cand_chunks = [
                self.voronoi._slot_order[self.voronoi._cell_offsets[c] : self.voronoi._cell_offsets[c + 1]]
                for c in top_cells
                if self.voronoi.cell_count[c] > 0
            ]
            if cand_chunks:
                cand = np.concatenate(cand_chunks)
            else:
                cand = np.arange(self.n_chunks, dtype=np.int64)
                all_corpus_scored = True
            c_sc = (self.voronoi.keys[cand] @ q) * sc
            if cand.shape[0] <= k_eff:
                sel = cand.astype(np.int64)
            else:
                sel = cand[np.argpartition(c_sc, -k_eff)[-k_eff:]].astype(np.int64)
            probed_exact_logits = c_sc
            probed_set = set(int(c) for c in top_cells.tolist())
            n_probed_eff = len(probed_set)
        else:
            p_eff = min(max(1, int(n_probe)), self.num_cells)
            c_scores = q @ self.voronoi.centroids.T
            if lru_controller is not None:
                top_cells = lru_controller.select_top_k(c_scores, p_eff).selected_ids
            elif p_eff < self.num_cells:
                top_cells = np.argpartition(c_scores, -p_eff)[-p_eff:]
            else:
                top_cells = np.arange(self.num_cells, dtype=np.int64)
            probed_set = set(int(c) for c in top_cells.tolist())
            n_probed_eff = len(probed_set)
            cand_chunks = [
                self.voronoi._slot_order[self.voronoi._cell_offsets[c] : self.voronoi._cell_offsets[c + 1]]
                for c in top_cells
                if self.voronoi.cell_count[c] > 0
            ]
            if cand_chunks:
                cand = np.concatenate(cand_chunks)
            else:
                cand = np.arange(self.n_chunks, dtype=np.int64)
                all_corpus_scored = True
            if cand.shape[0] < k_eff:
                all_sc = (q @ self.voronoi.keys.T) * sc
                sel = np.argpartition(all_sc, -k_eff)[-k_eff:].astype(np.int64)
                probed_exact_logits = all_sc
                all_corpus_scored = True
            elif cand.shape[0] == k_eff:
                c_sc = (self.voronoi.keys[cand] @ q) * sc
                sel = cand.astype(np.int64)
                probed_exact_logits = c_sc
            else:
                c_sc = (self.voronoi.keys[cand] @ q) * sc
                sel = cand[np.argpartition(c_sc, -k_eff)[-k_eff:]].astype(np.int64)
                probed_exact_logits = c_sc

        k_eff = int(sel.shape[0])
        fine_k = self.voronoi.keys[sel]
        fine_v = self.voronoi.values[sel]
        fine_cos = fine_k @ q
        fine_logits = fine_cos * sc

        # Sort retrieved fine slots best-first
        ord_desc = np.argsort(-fine_logits, kind="stable")
        sel = sel[ord_desc]
        fine_k = fine_k[ord_desc]
        fine_v = fine_v[ord_desc]
        fine_cos = fine_cos[ord_desc]
        fine_logits = fine_logits[ord_desc]
        tau_cutoff = float(fine_logits[-1])

        f_max = float(np.max(fine_logits))
        log_z_fine = f_max + math.log(float(np.sum(np.exp(fine_logits - f_max))))

        if mode == "sparse_drop" or k_eff >= self.n_chunks:
            w = np.exp(fine_logits - f_max)
            w /= float(np.sum(w))
            ctx = w @ fine_v
            cert_trivial = IMSandwichCertificate(
                log_z_lower_i=log_z_fine,
                log_z_m_proj=log_z_fine,
                log_z_upper_ub=log_z_fine,
                certified_kl_bound=0.0,
                certified_l2_bound_unit_v=0.0,
                mass_fraction_lower=1.0,
                mass_fraction_upper=1.0,
            )
            return sel, fine_logits, fine_cos, ctx, 1.0, self.n_chunks - k_eff, 0, cert_trivial, n_probed_eff

        # Exact O(K) additive subtraction of retrieved slots U from Voronoi cells C
        labels = self.voronoi.labels
        sel_cells = labels[sel]
        rem_count = self.voronoi.cell_count.copy()
        np.add.at(rem_count, sel_cells, -1)

        active = rem_count > 0
        n_active = int(np.sum(active))
        cold_tokens = int(np.sum(rem_count[active]))
        if n_active == 0:
            w = np.exp(fine_logits - f_max)
            w /= float(np.sum(w))
            cert_all = IMSandwichCertificate(
                log_z_lower_i=log_z_fine,
                log_z_m_proj=log_z_fine,
                log_z_upper_ub=log_z_fine,
                certified_kl_bound=0.0,
                certified_l2_bound_unit_v=0.0,
                mass_fraction_lower=1.0,
                mass_fraction_upper=1.0,
            )
            return sel, fine_logits, fine_cos, w @ fine_v, 1.0, 0, 0, cert_all, n_probed_eff

        m_c = rem_count[active].astype(np.float64)
        cell_dot_q = self.voronoi.cell_sum_k @ q
        np.add.at(cell_dot_q, sel_cells, -fine_cos)
        mean_logit = (cell_dot_q[active] / m_c) * sc

        # Always compute subspace variance + radius bound for the two-sided I/M-Sandwich certificate
        q_proj = self.pca_basis.T @ q  # (r,)
        q_norm2 = float(np.dot(q, q))
        q_norm = math.sqrt(max(q_norm2, 0.0))
        q_proj_norm2 = float(np.dot(q_proj, q_proj))
        q_perp_norm2 = max(q_norm2 - q_proj_norm2, 0.0)

        fine_z = self._keys_proj[sel]
        fine_perp2 = self._keys_perp2[sel]
        rem_sum_z = self.cell_sum_z.copy()
        rem_sum_perp2 = self.cell_sum_perp2.copy()
        np.add.at(rem_sum_z, sel_cells, -fine_z)
        np.add.at(rem_sum_perp2, sel_cells, -fine_perp2)

        base_quad = np.einsum("r,crs,s->c", q_proj, self.cell_sum_zzT, q_proj)
        fine_zq = fine_z @ q_proj
        np.add.at(base_quad, sel_cells, -(fine_zq * fine_zq))

        z_bar = rem_sum_z[active] / m_c[:, None]
        mean_zq = z_bar @ q_proj
        var_par = np.maximum(base_quad[active] / m_c - mean_zq * mean_zq, 0.0)

        d_perp = max(self.d_k - self.subspace_rank, 1)
        rad_all = self.cell_radius.copy()
        if q_perp_norm2 > 1e-14 and self.d_k > self.subspace_rank:
            k_bar_norm2_all = self._cell_k_bar_norm2.copy()
            touched = np.unique(sel_cells)
            touched_act = touched[rem_count[touched] > 0]
            if touched_act.size > 0:
                local_map = np.full(self.num_cells, -1, dtype=np.int64)
                local_map[touched_act] = np.arange(touched_act.size, dtype=np.int64)
                rem_k_t = self.voronoi.cell_sum_k[touched_act].copy()
                valid_u = local_map[sel_cells] >= 0
                np.add.at(rem_k_t, local_map[sel_cells[valid_u]], -fine_k[valid_u])
                kb_t = rem_k_t / rem_count[touched_act, None].astype(np.float64)
                k_bar_norm2_all[touched_act] = np.sum(kb_t * kb_t, axis=1)
                # Triangle inequality radius update on excised cells
                orig_means_t = self.voronoi.cell_sum_k[touched_act] / self.voronoi.cell_count[touched_act, None].astype(np.float64)
                rad_all[touched_act] += np.linalg.norm(kb_t - orig_means_t, axis=1)

            k_bar_norm2 = k_bar_norm2_all[active]
            z_bar_norm2 = np.sum(z_bar * z_bar, axis=1)
            mean_perp2 = np.maximum(k_bar_norm2 - z_bar_norm2, 0.0)
            total_var_perp = np.maximum(rem_sum_perp2[active] / m_c - mean_perp2, 0.0)
            var_perp = (total_var_perp / float(d_perp)) * q_perp_norm2
        else:
            var_perp = 0.0

        var_subspace = (sc * sc) * (var_par + var_perp)

        if mode in ("cell_mean", "i_projection"):
            delta = np.zeros_like(mean_logit)
        elif mode == "diag_truncated_cumulant":
            q_sq = q * q
            cell_k2_q2 = self.voronoi.cell_sum_k2 @ q_sq
            np.add.at(cell_k2_q2, sel_cells, -((fine_k * fine_k) @ q_sq))
            rem_sum_k_act = self.voronoi.cell_sum_k.copy()
            np.add.at(rem_sum_k_act, sel_cells, -fine_k)
            k_bar = rem_sum_k_act[active] / m_c[:, None]
            var_proj = (sc * sc) * np.maximum(cell_k2_q2[active] / m_c - (k_bar * k_bar) @ q_sq, 0.0)
            delta = truncated_gaussian_cumulant(mean_logit, var_proj, tau_cutoff)
        elif mode == "untruncated_cumulant":
            delta = 0.5 * var_subspace
            if cumulant_cap is not None:
                delta = cumulant_cap * np.tanh(delta / cumulant_cap)
        elif mode in ("subspace_truncated_cumulant", "m_projection"):
            delta = truncated_gaussian_cumulant(mean_logit, var_subspace, tau_cutoff)
        else:
            raise ValueError(f"Unknown RAGCalibrationMode: {mode}")

        # Online two-sided I/M-Sandwich certificate: Z_hat^I <= Z <= Z_hat^UB
        # Probed cells already have exact chunk logits `probed_exact_logits` computed above;
        # unprobed cells contribute exact I-projection floor (Delta=0) vs Bennett/cosh upper bound!
        active_ids = np.where(active)[0]
        unprobed_act = np.array([int(cid) not in probed_set for cid in active_ids], dtype=bool)
        r_logit_act = sc * q_norm * rad_all[active]
        ub_unprobed = bennett_variance_cumulant_ub(var_subspace, r_logit_act)
        delta_m_ref = truncated_gaussian_cumulant(mean_logit, var_subspace, tau_cutoff)

        def _logsumexp_pair(fine_l: np.ndarray, cold_l: np.ndarray) -> float:
            if cold_l.size == 0:
                mx_f = float(np.max(fine_l))
                return mx_f + math.log(float(np.sum(np.exp(fine_l - mx_f))))
            comb = np.concatenate([fine_l, cold_l], axis=0)
            mx = float(np.max(comb))
            return mx + math.log(float(np.sum(np.exp(comb - mx))))

        log_mc = np.log(m_c)
        if all_corpus_scored or not np.any(unprobed_act):
            mx_p = float(np.max(probed_exact_logits))
            lz_exact = mx_p + math.log(float(np.sum(np.exp(probed_exact_logits - mx_p))))
            log_z_i = lz_exact
            log_z_ub = lz_exact
        else:
            unp_i = (log_mc + mean_logit)[unprobed_act]
            unp_ub = (log_mc + mean_logit + ub_unprobed)[unprobed_act]
            log_z_i = _logsumexp_pair(probed_exact_logits, unp_i)
            log_z_ub = max(_logsumexp_pair(probed_exact_logits, unp_ub), log_z_i)
        log_z_m = _logsumexp_pair(fine_logits, log_mc + mean_logit + delta_m_ref)
        kl_cert = max(log_z_ub - log_z_i, 0.0)
        cert = IMSandwichCertificate(
            log_z_lower_i=log_z_i,
            log_z_m_proj=log_z_m,
            log_z_upper_ub=log_z_ub,
            certified_kl_bound=kl_cert,
            certified_l2_bound_unit_v=math.sqrt(2.0 * kl_cert),
            mass_fraction_lower=math.exp(min(log_z_fine - log_z_ub, 0.0)),
            mass_fraction_upper=math.exp(min(log_z_fine - log_z_i, 0.0)),
        )

        cold_logits = log_mc + mean_logit + delta
        all_logits = np.concatenate([fine_logits, cold_logits], axis=0)

        m_max = float(np.max(all_logits))
        w = np.exp(all_logits - m_max)
        w_sum = float(np.sum(w))
        w_norm = w / w_sum
        mass_frac = float(np.sum(w_norm[:k_eff]))

        alpha_all = np.zeros(self.num_cells, dtype=np.float64)
        alpha_all[active] = w_norm[k_eff:] / m_c
        eff_fine_w = w_norm[:k_eff] - alpha_all[sel_cells]
        ctx = (eff_fine_w @ fine_v) + (alpha_all @ self.voronoi.cell_sum_v)
        return sel, fine_logits, fine_cos, ctx, mass_frac, cold_tokens, n_active, cert, n_probed_eff

    def retrieve(
        self,
        query: Union[str, np.ndarray],
        *,
        top_k: int = 32,
        n_probe: int = 16,
        scale: Optional[float] = None,
        mode: RAGCalibrationMode = "subspace_truncated_cumulant",
        coverage_threshold: Optional[float] = None,
        abstain_threshold: Optional[float] = None,
        auto_widen: bool = False,
        widen_factor: int = 4,
        max_top_k: int = 256,
        cumulant_cap: Optional[float] = 12.0,
        lru_controller: Optional[PrimalDualLRUCacheController] = None,
    ) -> CalibratedRAGResult:
        """Retrieve Top-K chunks with global ``C \\ominus U`` partition-mass calibration."""
        q = self._prepare_query_vec(query)
        sc = self.scale if scale is None else float(scale)
        cov_thr = self.coverage_threshold if coverage_threshold is None else float(coverage_threshold)
        abs_thr = self.abstain_threshold if abstain_threshold is None else float(abstain_threshold)

        sel, logits, cosines, ctx, mass_init, cold_cnt, n_act, cert, n_probed = self._single_pass_read(
            q,
            top_k=top_k,
            n_probe=n_probe,
            sc=sc,
            mode=mode,
            cumulant_cap=cumulant_cap,
            lru_controller=lru_controller,
        )
        top1_cos = float(cosines[0])
        top1_margin = float(cosines[0] - cosines[-1]) if len(cosines) > 1 else 0.0
        needs_action = bool(mass_init < cov_thr)
        widened = False
        mass_final = mass_init

        if auto_widen and needs_action:
            k_wide = min(max(int(top_k) * max(2, int(widen_factor)), int(top_k)), int(max_top_k), self.n_chunks)
            if k_wide > len(sel):
                probe_wide = min(max(int(n_probe) * 2, int(n_probe) + 8), self.num_cells)
                sel, logits, cosines, ctx, mass_final, cold_cnt, n_act, cert, n_probed = self._single_pass_read(
                    q,
                    top_k=k_wide,
                    n_probe=probe_wide,
                    sc=sc,
                    mode=mode,
                    cumulant_cap=cumulant_cap,
                    lru_controller=lru_controller,
                )
                widened = True

        hit_chunks = [self.chunks[int(idx)] for idx in sel]
        return CalibratedRAGResult(
            chunks=hit_chunks,
            indices=sel,
            scores=logits,
            cosines=cosines,
            context_vector=ctx,
            retrieved_mass_fraction=mass_final,
            initial_mass_fraction=mass_init,
            should_widen_or_abstain=needs_action,
            widened=widened,
            abstain=bool(mass_final < abs_thr),
            effective_top_k=int(len(sel)),
            top1_cosine=top1_cos,
            top1_topk_margin=top1_margin,
            cold_chunk_count=cold_cnt,
            active_cold_cells=n_act,
            im_sandwich=cert,
            probed_cells=n_probed,
        )

    def retrieve_anytime(
        self,
        query: Union[str, np.ndarray],
        *,
        target_kl_eps: float = 0.25,
        top_k: int = 32,
        initial_probe: int = 2,
        max_probe: int = 48,
        scale: Optional[float] = None,
        mode: RAGCalibrationMode = "subspace_truncated_cumulant",
    ) -> CalibratedRAGResult:
        """Adaptive anytime branch-and-bound RAG: greedily probes ONLY the unprobed Voronoi
        cell with largest live I/M partition gap ``m_c exp(mu_c) (exp(Delta_c^UB) - 1)``
        until ``certified_kl_bound <= target_kl_eps`` or ``max_probe`` is reached."""
        q = self._prepare_query_vec(query)
        sc = self.scale if scale is None else float(scale)
        p_init = min(max(1, int(initial_probe)), self.num_cells)
        p_max = min(max(p_init, int(max_probe)), self.num_cells)

        c_scores = q @ self.voronoi.centroids.T
        init_cells = np.argsort(-c_scores)[:p_init].astype(np.int64)
        probed_list = [int(c) for c in init_cells.tolist()]
        probed_set = set(probed_list)

        # Precompute intact unprobed cell upper-bound gaps log(m_c * exp(mu_c) * (exp(Delta_UB) - 1))
        non_empty = self.voronoi.cell_count > 0
        m_all = np.maximum(self.voronoi.cell_count.astype(np.float64), 1.0)
        mu_all = ((self.voronoi.cell_sum_k @ q) / m_all) * sc
        q_proj = self.pca_basis.T @ q
        q_norm = math.sqrt(max(float(np.dot(q, q)), 0.0))
        q_perp2 = max(float(np.dot(q, q)) - float(np.dot(q_proj, q_proj)), 0.0)
        base_quad = np.einsum("r,crs,s->c", q_proj, self.cell_sum_zzT, q_proj)
        z_bar_all = self.cell_sum_z / m_all[:, None]
        var_par_all = np.maximum(base_quad / m_all - (z_bar_all @ q_proj) ** 2, 0.0)
        d_perp = max(self.d_k - self.subspace_rank, 1)
        mean_perp2_all = np.maximum(self._cell_k_bar_norm2 - np.sum(z_bar_all * z_bar_all, axis=1), 0.0)
        var_perp_all = (np.maximum(self.cell_sum_perp2 / m_all - mean_perp2_all, 0.0) / float(d_perp)) * q_perp2
        var_all = (sc * sc) * (var_par_all + var_perp_all)
        r_all = sc * q_norm * self.cell_radius
        delta_ub_intact = bennett_variance_cumulant_ub(var_all, r_all)
        # Log live gap = log(m_c) + mu_c + log(expm1(delta_ub))
        safe_expm1 = np.where(delta_ub_intact > 20.0, delta_ub_intact, np.log(np.maximum(np.expm1(delta_ub_intact), 1e-30)))
        log_gap_intact = np.where(non_empty, np.log(m_all) + mu_all + safe_expm1, -1e30)

        sel, logits, cosines, ctx, mass_cur, cold_cnt, n_act, cert, n_probed = self._single_pass_read(
            q,
            top_k=top_k,
            n_probe=len(probed_list),
            sc=sc,
            mode=mode,
            cumulant_cap=12.0,
            explicit_probed_cells=np.asarray(probed_list, dtype=np.int64),
        )
        mass_init = mass_cur

        while cert.certified_kl_bound > float(target_kl_eps) and len(probed_list) < p_max:
            # Pick unprobed cell with largest live I/M partition gap
            best_c = -1
            best_gap = -1e30
            for c_id in range(self.num_cells):
                if c_id not in probed_set and non_empty[c_id] and log_gap_intact[c_id] > best_gap:
                    best_gap = float(log_gap_intact[c_id])
                    best_c = c_id
            if best_c < 0:
                break
            probed_list.append(best_c)
            probed_set.add(best_c)
            sel, logits, cosines, ctx, mass_cur, cold_cnt, n_act, cert, n_probed = self._single_pass_read(
                q,
                top_k=top_k,
                n_probe=len(probed_list),
                sc=sc,
                mode=mode,
                cumulant_cap=12.0,
                explicit_probed_cells=np.asarray(probed_list, dtype=np.int64),
            )

        hit_chunks = [self.chunks[int(idx)] for idx in sel]
        top1_cos = float(cosines[0])
        top1_margin = float(cosines[0] - cosines[-1]) if len(cosines) > 1 else 0.0
        return CalibratedRAGResult(
            chunks=hit_chunks,
            indices=sel,
            scores=logits,
            cosines=cosines,
            context_vector=ctx,
            retrieved_mass_fraction=mass_cur,
            initial_mass_fraction=mass_init,
            should_widen_or_abstain=bool(mass_init < self.coverage_threshold),
            widened=len(probed_list) > p_init,
            abstain=bool(mass_cur < self.abstain_threshold),
            effective_top_k=int(len(sel)),
            top1_cosine=top1_cos,
            top1_topk_margin=top1_margin,
            cold_chunk_count=cold_cnt,
            active_cold_cells=n_act,
            im_sandwich=cert,
            probed_cells=n_probed,
        )

    def retrieve_batch(
        self,
        queries: Union[Sequence[str], np.ndarray],
        *,
        top_k: int = 32,
        n_probe: int = 16,
        scale: Optional[float] = None,
        mode: RAGCalibrationMode = "subspace_truncated_cumulant",
        coverage_threshold: Optional[float] = None,
        abstain_threshold: Optional[float] = None,
        auto_widen: bool = False,
        widen_factor: int = 4,
        max_top_k: int = 256,
        cumulant_cap: Optional[float] = 12.0,
        lru_controller: Optional[PrimalDualLRUCacheController] = None,
    ) -> List[CalibratedRAGResult]:
        """Batch retrieval returning a ``CalibratedRAGResult`` per query."""
        if isinstance(queries, np.ndarray):
            if queries.ndim != 2:
                raise ValueError("2D array expected for ndarray queries in retrieve_batch")
            items: Sequence[Union[str, np.ndarray]] = [queries[i] for i in range(queries.shape[0])]
        else:
            items = queries
        return [
            self.retrieve(
                q,
                top_k=top_k,
                n_probe=n_probe,
                scale=scale,
                mode=mode,
                coverage_threshold=coverage_threshold,
                abstain_threshold=abstain_threshold,
                auto_widen=auto_widen,
                widen_factor=widen_factor,
                max_top_k=max_top_k,
                cumulant_cap=cumulant_cap,
                lru_controller=lru_controller,
            )
            for q in items
        ]

    def exact_dense_reference(
        self,
        query: Union[str, np.ndarray],
        *,
        top_k: int = 32,
        selected_indices: Optional[np.ndarray] = None,
        scale: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Exact O(N) global softmax reference for ground-truth calibration auditing."""
        q = self._prepare_query_vec(query)
        sc = self.scale if scale is None else float(scale)
        logits = (self.voronoi.keys @ q) * sc
        m_max = float(np.max(logits))
        w = np.exp(logits - m_max)
        w /= float(np.sum(w))
        ctx = w @ self.voronoi.values

        k_eff = min(max(1, int(top_k)), self.n_chunks)
        exact_top_idx = np.argpartition(logits, -k_eff)[-k_eff:]
        exact_top_idx = exact_top_idx[np.argsort(-logits[exact_top_idx])]
        exact_topk_mass = float(np.sum(w[exact_top_idx]))

        if selected_indices is not None:
            sel_mass = float(np.sum(w[np.asarray(selected_indices, dtype=np.int64)]))
        else:
            sel_mass = exact_topk_mass

        return {
            "context_vector": ctx,
            "exact_topk_indices": exact_top_idx,
            "exact_topk_mass": exact_topk_mass,
            "selected_mass": sel_mass,
        }
