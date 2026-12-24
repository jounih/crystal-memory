/* Zero-Python-Loop Native ARM64 NEON Accelerator for DuckIR Local-Shard PDX
 * & 128-Bit Binary SDM Retrieval (crystal-memory).
 *
 * Moves the ENTIRE multi-shard search (centroid scoring, adaptive shard sorting,
 * top-n_probe bucket selection, 4-wide NEON vertical PDX early-exit, and top-k
 * merge) into ONE native C call — zero Python per-shard or per-bucket loops.
 *
 * Compile on Apple Silicon:
 *   clang -O3 -mcpu=native -shared -fPIC pdx_neon.c -o libpdx_neon.dylib
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HAS_NEON 1
#else
#define HAS_NEON 0
#endif

static inline float dot_f32_neon(const float * __restrict__ a, const float * __restrict__ b, int D) {
    int d = 0;
#if HAS_NEON
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (; d + 7 < D; d += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + d), vld1q_f32(b + d));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + d + 4), vld1q_f32(b + d + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float sum = 0.0f;
#endif
    for (; d < D; ++d) sum += a[d] * b[d];
    return sum;
}

static inline void topk_insert(float *scores, int64_t *ids, int k, float sc, int64_t id, int *min_pos, float *min_val) {
    if (sc <= *min_val) return;
    int mp = *min_pos;
    scores[mp] = sc;
    ids[mp] = id;
    float mv = scores[0];
    int mi = 0;
    for (int i = 1; i < k; ++i) {
        if (scores[i] < mv) { mv = scores[i]; mi = i; }
    }
    *min_pos = mi;
    *min_val = mv;
}

/* --------------------------------------------------------------------------
 * 1. Flat-Buffer Zero-Python-Loop Multi-Shard DuckIR Vertical PDX Search
 *
 * All shards & buckets are packed into flat contiguous arrays:
 *   centroids:    (n_shards * n_clusters, D) float32
 *   bucket_offs:  (n_shards * n_clusters + 1,) int64 — element offsets into vert_data/gids
 *   vert_data:    concatenated per-bucket (D, n_b) float32 vertical blocks
 *                 starting at byte/float offset `bucket_offs[b] * D`
 *   gids:         concatenated global IDs (total_rows,) int64
 *   queries:      (n_queries, D) float32 (already FWHT-rotated)
 *   filter_shard: (n_queries,) int32 (-1 = scan all shards, >=0 = zone-map single shard)
 * -------------------------------------------------------------------------- */
void pdx_batch_search_neon(
    const float * __restrict__ centroids,
    const int64_t * __restrict__ bucket_offs,
    const float * __restrict__ vert_data,
    const int64_t * __restrict__ gids,
    const float * __restrict__ queries,
    const int32_t * __restrict__ filter_shard,
    int n_shards,
    int n_clusters,
    int D,
    int d_pre,
    int n_queries,
    int top_k,
    int n_probe,
    int use_early_exit,
    float prune_margin_sigma,
    int64_t * __restrict__ out_ids,
    float * __restrict__ out_scores,
    double * __restrict__ out_dims_frac
) {
    float frac = (float)d_pre / (float)D;
    float sigma_pre = sqrtf(frac * (1.0f - frac) / (float)D);
    float margin = prune_margin_sigma * sigma_pre;

    /* Find max bucket size for scratch buffers */
    int64_t max_b = 0;
    int total_buckets = n_shards * n_clusters;
    for (int b = 0; b < total_buckets; ++b) {
        int64_t len = bucket_offs[b + 1] - bucket_offs[b];
        if (len > max_b) max_b = len;
    }

    float *c_sims = (float *)malloc((size_t)total_buckets * sizeof(float));
    float *shard_max = (float *)malloc((size_t)n_shards * sizeof(float));
    int *shard_ord = (int *)malloc((size_t)n_shards * sizeof(int));
    int *probe_idx = (int *)malloc((size_t)n_probe * sizeof(int));
    float *probe_val = (float *)malloc((size_t)n_probe * sizeof(float));
    float *scratch_pre = (float *)malloc((size_t)(max_b + 8) * sizeof(float));
    int *surv_idx = (int *)malloc((size_t)(max_b + 8) * sizeof(int));
    float *surv_sc = (float *)malloc((size_t)(max_b + 8) * sizeof(float));
    if (!c_sims || !shard_max || !shard_ord || !probe_idx || !probe_val || !scratch_pre || !surv_idx || !surv_sc) {
        free(c_sims); free(shard_max); free(shard_ord); free(probe_idx);
        free(probe_val); free(scratch_pre); free(surv_idx); free(surv_sc);
        return;
    }

    double total_pre_items = 0.0;
    double total_surv_items = 0.0;

    for (int q = 0; q < n_queries; ++q) {
        const float *qv = queries + (size_t)q * (size_t)D;
        int fsh = filter_shard ? filter_shard[q] : -1;

        float *best_s = out_scores + (size_t)q * (size_t)top_k;
        int64_t *best_i = out_ids + (size_t)q * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) {
            best_s[k] = -1e30f;
            best_i[k] = -1;
        }
        int min_pos = 0;
        float kth = -1e30f;
        if (fsh >= n_shards || fsh < -1) {
            continue;
        }

        /* 1. Score centroids of surviving shards and rank shards descending */
        int n_active_shards = 0;
        int s_lo = (fsh >= 0) ? fsh : 0;
        int s_hi = (fsh >= 0) ? (fsh + 1) : n_shards;
        for (int s = s_lo; s < s_hi; ++s) {
            float smax = -1e30f;
            int base_c = s * n_clusters;
            for (int c = 0; c < n_clusters; ++c) {
                float sc = dot_f32_neon(centroids + (size_t)(base_c + c) * (size_t)D, qv, D);
                c_sims[base_c + c] = sc;
                if (sc > smax) smax = sc;
            }
            shard_max[s] = smax;
            shard_ord[n_active_shards++] = s;
        }
        /* Insertion sort active shards descending by max centroid similarity */
        for (int a = 1; a < n_active_shards; ++a) {
            int key_s = shard_ord[a];
            float key_v = shard_max[key_s];
            int b = a - 1;
            while (b >= 0 && shard_max[shard_ord[b]] < key_v) {
                shard_ord[b + 1] = shard_ord[b];
                b--;
            }
            shard_ord[b + 1] = key_s;
        }

        /* 2. Visit shards in adaptive descending order */
        for (int si = 0; si < n_active_shards; ++si) {
            int s = shard_ord[si];
            int base_c = s * n_clusters;
            /* Select top n_probe clusters in this shard */
            int kp = (n_probe < n_clusters) ? n_probe : n_clusters;
            for (int p = 0; p < kp; ++p) { probe_val[p] = -1e30f; probe_idx[p] = 0; }
            for (int c = 0; c < n_clusters; ++c) {
                float sc = c_sims[base_c + c];
                if (sc > probe_val[kp - 1]) {
                    int pos = kp - 1;
                    while (pos > 0 && sc > probe_val[pos - 1]) {
                        probe_val[pos] = probe_val[pos - 1];
                        probe_idx[pos] = probe_idx[pos - 1];
                        pos--;
                    }
                    probe_val[pos] = sc;
                    probe_idx[pos] = c;
                }
            }

            for (int p = 0; p < kp; ++p) {
                int b_id = base_c + probe_idx[p];
                int64_t off = bucket_offs[b_id];
                int nb = (int)(bucket_offs[b_id + 1] - off);
                if (nb <= 0) continue;

                const float *vert = vert_data + off * (int64_t)D;
                const int64_t *bgids = gids + off;
                total_pre_items += (double)nb;

                int do_ee = (use_early_exit && d_pre < D && kth > -1e20f);
                if (!do_ee) {
                    /* Full vertical NEON FMA scan */
                    int j = 0;
#if HAS_NEON
                    for (; j + 3 < nb; j += 4) vst1q_f32(scratch_pre + j, vdupq_n_f32(0.0f));
#endif
                    for (; j < nb; ++j) scratch_pre[j] = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        const float *row = vert + (size_t)d * (size_t)nb;
                        float qd = qv[d];
                        int k = 0;
#if HAS_NEON
                        float32x4_t vq = vdupq_n_f32(qd);
                        for (; k + 3 < nb; k += 4) {
                            float32x4_t acc = vld1q_f32(scratch_pre + k);
                            acc = vfmaq_f32(acc, vq, vld1q_f32(row + k));
                            vst1q_f32(scratch_pre + k, acc);
                        }
#endif
                        for (; k < nb; ++k) scratch_pre[k] += qd * row[k];
                    }
                    total_surv_items += (double)nb;
                    for (int k = 0; k < nb; ++k) {
                        if (scratch_pre[k] > kth) {
                            topk_insert(best_s, best_i, top_k, scratch_pre[k], bgids[k], &min_pos, &kth);
                        }
                    }
                } else {
                    /* Phase 1: Vertical NEON scan on ONLY first d_pre dims */
                    int j = 0;
#if HAS_NEON
                    for (; j + 3 < nb; j += 4) vst1q_f32(scratch_pre + j, vdupq_n_f32(0.0f));
#endif
                    for (; j < nb; ++j) scratch_pre[j] = 0.0f;
                    for (int d = 0; d < d_pre; ++d) {
                        const float *row = vert + (size_t)d * (size_t)nb;
                        float qd = qv[d];
                        int k = 0;
#if HAS_NEON
                        float32x4_t vq = vdupq_n_f32(qd);
                        for (; k + 3 < nb; k += 4) {
                            float32x4_t acc = vld1q_f32(scratch_pre + k);
                            acc = vfmaq_f32(acc, vq, vld1q_f32(row + k));
                            vst1q_f32(scratch_pre + k, acc);
                        }
#endif
                        for (; k < nb; ++k) scratch_pre[k] += qd * row[k];
                    }
                    /* Phase 2: Prune dead candidates */
                    float cutoff = frac * kth - margin;
                    int n_surv = 0;
                    for (int k = 0; k < nb; ++k) {
                        if (scratch_pre[k] >= cutoff) {
                            surv_idx[n_surv] = k;
                            surv_sc[n_surv] = scratch_pre[k];
                            n_surv++;
                        }
                    }
                    if (n_surv == 0) continue;
                    total_surv_items += (double)n_surv;
                    /* Phase 3: Finish remaining dims ONLY on survivors */
                    for (int d = d_pre; d < D; ++d) {
                        const float *row = vert + (size_t)d * (size_t)nb;
                        float qd = qv[d];
                        for (int u = 0; u < n_surv; ++u) {
                            surv_sc[u] += qd * row[surv_idx[u]];
                        }
                    }
                    for (int u = 0; u < n_surv; ++u) {
                        if (surv_sc[u] > kth) {
                            topk_insert(best_s, best_i, top_k, surv_sc[u], bgids[surv_idx[u]], &min_pos, &kth);
                        }
                    }
                }
            }
        }

        /* Sort final top_k descending */
        for (int a = 1; a < top_k; ++a) {
            float ks = best_s[a]; int64_t ki = best_i[a];
            int b = a - 1;
            while (b >= 0 && best_s[b] < ks) {
                best_s[b + 1] = best_s[b]; best_i[b + 1] = best_i[b]; b--;
            }
            best_s[b + 1] = ks; best_i[b + 1] = ki;
        }
    }

    if (out_dims_frac) {
        *out_dims_frac = (total_pre_items > 0.0)
            ? (total_pre_items * d_pre + total_surv_items * (D - d_pre)) / (total_pre_items * D)
            : 1.0;
    }

    free(c_sims); free(shard_max); free(shard_ord);
    free(probe_idx); free(probe_val);
    free(scratch_pre); free(surv_idx); free(surv_sc);
}

/* --------------------------------------------------------------------------
 * 2. Native ARM64 NEON 128-bit Binary SDM Top-1 Search (veorq_u8 + vcntq_u8)
 * -------------------------------------------------------------------------- */
void sdm_binary128_top1_neon(
    const uint8_t * __restrict__ keys,
    const uint8_t * __restrict__ queries,
    int n_slots,
    int n_queries,
    int32_t * __restrict__ out_idx,
    int32_t * __restrict__ out_score
) {
    for (int q = 0; q < n_queries; ++q) {
        const uint8_t *qp = queries + (size_t)q * 16;
        int best_dist = 129;
        int best_i = 0;
#if HAS_NEON
        uint8x16_t vq = vld1q_u8(qp);
        int s = 0;
        for (; s + 3 < n_slots; s += 4) {
            const uint8_t *kp = keys + (size_t)s * 16;
            uint8x16_t d0 = vcntq_u8(veorq_u8(vq, vld1q_u8(kp)));
            uint8x16_t d1 = vcntq_u8(veorq_u8(vq, vld1q_u8(kp + 16)));
            uint8x16_t d2 = vcntq_u8(veorq_u8(vq, vld1q_u8(kp + 32)));
            uint8x16_t d3 = vcntq_u8(veorq_u8(vq, vld1q_u8(kp + 48)));
            int c0 = (int)vaddvq_u8(d0);
            int c1 = (int)vaddvq_u8(d1);
            int c2 = (int)vaddvq_u8(d2);
            int c3 = (int)vaddvq_u8(d3);
            if (c0 < best_dist) { best_dist = c0; best_i = s; }
            if (c1 < best_dist) { best_dist = c1; best_i = s + 1; }
            if (c2 < best_dist) { best_dist = c2; best_i = s + 2; }
            if (c3 < best_dist) { best_dist = c3; best_i = s + 3; }
        }
        for (; s < n_slots; ++s) {
            int c = (int)vaddvq_u8(vcntq_u8(veorq_u8(vq, vld1q_u8(keys + (size_t)s * 16))));
            if (c < best_dist) { best_dist = c; best_i = s; }
        }
#else
        const uint64_t *q64 = (const uint64_t *)qp;
        uint64_t qa = q64[0], qb = q64[1];
        for (int s = 0; s < n_slots; ++s) {
            const uint64_t *k64 = (const uint64_t *)(keys + (size_t)s * 16);
            int c = __builtin_popcountll(qa ^ k64[0]) + __builtin_popcountll(qb ^ k64[1]);
            if (c < best_dist) { best_dist = c; best_i = s; }
        }
#endif
        out_idx[q] = best_i;
        out_score[q] = 128 - best_dist;
    }
}

/* --------------------------------------------------------------------------
 * 3. Zero-Extra-Bit Vertical 64-Bit Half-Sliced 128-bit Binary SDM (2 x N x uint64)
 *    Exact same 16 bytes/slot as row-major AoS, split into 2 vertical 64-bit
 *    planes. On 64-bit Plane 0, random slots have mean distance 32 (sigma=4),
 *    so for realistic noisy lookups (dist < 20) 99.93% of slots prune in NEON
 *    WITHOUT ever touching Plane 1 -> ~2x less DRAM traffic, ZERO extra bits!
 * -------------------------------------------------------------------------- */
void sdm_binary128_vertical_early_exit_neon(
    const uint32_t * __restrict__ planes,   /* (2, n_slots) uint64 passed as uint32 ptr */
    const uint32_t * __restrict__ queries,  /* (n_queries, 4) uint32 */
    int n_slots,
    int n_queries,
    int max_dist_hint,                      /* e.g. 22 for noisy lookup, or 129 for exact */
    int32_t * __restrict__ out_idx,
    int32_t * __restrict__ out_score,
    double  * __restrict__ out_planes_frac
) {
    const uint64_t *p0 = (const uint64_t *)planes;
    const uint64_t *p1 = p0 + (size_t)n_slots;
    const uint64_t *q64 = (const uint64_t *)queries;
    double total_half_reads = 0.0;

    for (int q = 0; q < n_queries; ++q) {
        uint64_t qa = q64[q * 2 + 0];
        uint64_t qb = q64[q * 2 + 1];
        int best_dist = (max_dist_hint > 0 && max_dist_hint < 129) ? max_dist_hint : 129;
        int best_i = 0;
        int64_t p1_reads = 0;

#if HAS_NEON
        uint8x16_t vqa = vreinterpretq_u8_u64(vdupq_n_u64(qa));
        int s = 0;
        for (; s + 7 < n_slots; s += 8) {
            uint8x16_t x0 = vcntq_u8(veorq_u8(vqa, vreinterpretq_u8_u64(vld1q_u64(p0 + s))));
            uint8x16_t x1 = vcntq_u8(veorq_u8(vqa, vreinterpretq_u8_u64(vld1q_u64(p0 + s + 2))));
            uint8x16_t x2 = vcntq_u8(veorq_u8(vqa, vreinterpretq_u8_u64(vld1q_u64(p0 + s + 4))));
            uint8x16_t x3 = vcntq_u8(veorq_u8(vqa, vreinterpretq_u8_u64(vld1q_u64(p0 + s + 6))));
            uint64x2_t d0 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(x0)));
            uint64x2_t d1 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(x1)));
            uint64x2_t d2 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(x2)));
            uint64x2_t d3 = vpaddlq_u32(vpaddlq_u16(vpaddlq_u8(x3)));
            uint64x2_t m01 = vminq_u32(vreinterpretq_u32_u64(d0), vreinterpretq_u32_u64(d1));
            uint64x2_t m23 = vminq_u32(vreinterpretq_u32_u64(d2), vreinterpretq_u32_u64(d3));
            /* Fast 8-slot skip: check if ANY of the 8 slots beat best_dist! */
            uint32_t d_arr[8] = {
                (uint32_t)vgetq_lane_u64(d0, 0), (uint32_t)vgetq_lane_u64(d0, 1),
                (uint32_t)vgetq_lane_u64(d1, 0), (uint32_t)vgetq_lane_u64(d1, 1),
                (uint32_t)vgetq_lane_u64(d2, 0), (uint32_t)vgetq_lane_u64(d2, 1),
                (uint32_t)vgetq_lane_u64(d3, 0), (uint32_t)vgetq_lane_u64(d3, 1)
            };
            (void)m01; (void)m23;
            uint32_t min8 = d_arr[0];
            for (int k = 1; k < 8; ++k) if (d_arr[k] < min8) min8 = d_arr[k];
            if ((int)min8 < best_dist) {
                for (int k = 0; k < 8; ++k) {
                    if ((int)d_arr[k] < best_dist) {
                        p1_reads++;
                        int d = (int)d_arr[k] + __builtin_popcountll(qb ^ p1[s + k]);
                        if (d < best_dist) { best_dist = d; best_i = s + k; }
                    }
                }
            }
        }
        for (; s < n_slots; ++s) {
            int d = __builtin_popcountll(qa ^ p0[s]);
            if (d < best_dist) {
                p1_reads++;
                d += __builtin_popcountll(qb ^ p1[s]);
                if (d < best_dist) { best_dist = d; best_i = s; }
            }
        }
#else
        for (int s = 0; s < n_slots; ++s) {
            int d = __builtin_popcountll(qa ^ p0[s]);
            if (d < best_dist) {
                p1_reads++;
                d += __builtin_popcountll(qb ^ p1[s]);
                if (d < best_dist) { best_dist = d; best_i = s; }
            }
        }
#endif
        if (best_dist == max_dist_hint && max_dist_hint < 129) {
            best_dist = 129;
            for (int s = 0; s < n_slots; ++s) {
                int d = __builtin_popcountll(qa ^ p0[s]) + __builtin_popcountll(qb ^ p1[s]);
                if (d < best_dist) { best_dist = d; best_i = s; }
            }
            p1_reads += n_slots;
        }
        out_idx[q] = best_i;
        out_score[q] = 128 - best_dist;
        total_half_reads += (double)(n_slots + p1_reads);
    }
    if (out_planes_frac) {
        *out_planes_frac = (n_queries > 0 && n_slots > 0)
            ? total_half_reads / (2.0 * (double)n_queries * (double)n_slots)
            : 1.0;
    }
}

/* --------------------------------------------------------------------------
 * 4. Exact Zero-Build Raw-PDX (Cauchy-Schwarz Tail Bound, 100.0% Exact Top-K)
 *    vert: (D, N) float32 vertical layout; tail_norms: (N,) float32 L2 norm
 *    of dims [d_pre..D). Prunes whenever partial + q_tail * v_tail <= kth.
 * -------------------------------------------------------------------------- */
void raw_pdx_exact_search_neon(
    const float * __restrict__ vert,        /* (D, N) float32 */
    const float * __restrict__ tail_norms,  /* (N,) float32 */
    const float * __restrict__ queries,     /* (Q, D) float32 */
    int N, int D, int d_pre, int Q, int top_k,
    int64_t * __restrict__ out_ids,
    float   * __restrict__ out_scores,
    double  * __restrict__ out_dims_frac
) {
    const int BLK = 256;
    float p_sc[256];
    int surv[256];
    double tot_pre = 0.0, tot_surv = 0.0;

    for (int q = 0; q < Q; ++q) {
        const float *qv = queries + (size_t)q * (size_t)D;
        float q_tail_sq = 0.0f;
        for (int d = d_pre; d < D; ++d) q_tail_sq += qv[d] * qv[d];
        float q_tail = sqrtf(q_tail_sq);

        float *best_s = out_scores + (size_t)q * (size_t)top_k;
        int64_t *best_i = out_ids + (size_t)q * (size_t)top_k;
        for (int k = 0; k < top_k; ++k) { best_s[k] = -1e30f; best_i[k] = -1; }
        int min_pos = 0;
        float kth = -1e30f;

        for (int b0 = 0; b0 < N; b0 += BLK) {
            int nb = (b0 + BLK <= N) ? BLK : (N - b0);
            tot_pre += (double)nb;
            for (int i = 0; i < nb; ++i) p_sc[i] = 0.0f;
            for (int d = 0; d < d_pre; ++d) {
                const float *row = vert + (size_t)d * (size_t)N + b0;
                float qd = qv[d];
                int i = 0;
#if HAS_NEON
                float32x4_t vq = vdupq_n_f32(qd);
                for (; i + 3 < nb; i += 4) {
                    vst1q_f32(p_sc + i, vfmaq_f32(vld1q_f32(p_sc + i), vq, vld1q_f32(row + i)));
                }
#endif
                for (; i < nb; ++i) p_sc[i] += qd * row[i];
            }
            int ns = 0;
            const float *tn = tail_norms + b0;
            for (int i = 0; i < nb; ++i) {
                if (p_sc[i] + q_tail * tn[i] > kth) {
                    surv[ns++] = i;
                }
            }
            if (ns == 0) continue;
            tot_surv += (double)ns;
            for (int d = d_pre; d < D; ++d) {
                const float *row = vert + (size_t)d * (size_t)N + b0;
                float qd = qv[d];
                for (int u = 0; u < ns; ++u) {
                    int idx = surv[u];
                    p_sc[idx] += qd * row[idx];
                }
            }
            for (int u = 0; u < ns; ++u) {
                int idx = surv[u];
                if (p_sc[idx] > kth) {
                    topk_insert(best_s, best_i, top_k, p_sc[idx], (int64_t)(b0 + idx), &min_pos, &kth);
                }
            }
        }
        for (int a = 1; a < top_k; ++a) {
            float ks = best_s[a]; int64_t ki = best_i[a];
            int b = a - 1;
            while (b >= 0 && best_s[b] < ks) {
                best_s[b + 1] = best_s[b]; best_i[b + 1] = best_i[b]; b--;
            }
            best_s[b + 1] = ks; best_i[b + 1] = ki;
        }
    }
    if (out_dims_frac) {
        *out_dims_frac = (tot_pre > 0.0)
            ? (tot_pre * d_pre + tot_surv * (D - d_pre)) / (tot_pre * D)
            : 1.0;
    }
}
