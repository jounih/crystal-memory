"""AsyncMemorySidecar: 1-step asynchronous background associative lookup.

Runs balanced Voronoi zero-softmax retrieval on a persistent background CPU
thread using double-buffered ping-pong events, overlapping lookup latency
with main-thread compute while guaranteeing exact deterministic 1-step shift
parity (``y[t]`` is bit-for-bit identical to ``bank.query(q[t-1])``).
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from .bank import RecallResult, ZeroSoftmaxBank


@dataclass(frozen=True)
class AsyncProfileStats:
    """Measured latency, overlap hiding, and deterministic parity statistics."""

    n_steps: int
    solo_compute_median_ms: float
    solo_lookup_median_ms: float
    sync_median_ms: float
    async_median_ms: float
    overhead_ms: float
    hidden_pct: float
    speedup_vs_sync: float
    max_parity_diff: float


class _PingPongSlot:
    """Single reusable request/response buffer guarded by two Events."""

    __slots__ = ("req_event", "done_event", "query", "kwargs", "result", "error", "lookup_ms")

    def __init__(self) -> None:
        self.req_event = threading.Event()
        self.done_event = threading.Event()
        self.query: Optional[np.ndarray] = None
        self.kwargs: Dict[str, Any] = {}
        self.result: Optional[RecallResult] = None
        self.error: Optional[BaseException] = None
        self.lookup_ms: float = 0.0


class AsyncMemorySidecar:
    """1-step asynchronous background sidecar wrapping a :class:`ZeroSoftmaxBank`.

    Workflow per step ``t``:
      1. Collect ``y[t - 1]`` (completed during step ``t - 1``'s compute; exact zero at ``t = 0``).
      2. Submit ``q[t]`` to the persistent background worker thread.
      3. Run step ``t``'s main compute using ``y[t - 1]`` in parallel with ``lookup(q[t])``.

    Because NumPy BLAS inner products and ``argpartition`` release the Python GIL,
    background Voronoi lookups genuinely overlap with main-thread numeric/GPU/IO work.
    """

    def __init__(self, bank: ZeroSoftmaxBank, *, default_query_kwargs: Optional[Dict[str, Any]] = None) -> None:
        self.bank = bank
        self.default_query_kwargs: Dict[str, Any] = dict(default_query_kwargs or {})
        self._slots = (_PingPongSlot(), _PingPongSlot())
        self._stop_event = threading.Event()
        self._next_submit_slot = 0
        self._inflight_slot: Optional[int] = None
        self._step_count = 0
        self._last_lookup_ms: float = 0.0
        self._lookup_times_ms: List[float] = []
        self._thread = threading.Thread(target=self._worker_loop, name="crystal-memory-async", daemon=True)
        self._closed = False
        self._thread.start()

    def _silent_result(self, top_k: int = 2) -> RecallResult:
        k = max(1, int(top_k))
        return RecallResult(
            values=np.zeros((self.bank.val_dim,), dtype=np.float32),
            fired=np.asarray(False),
            top_scores=np.zeros((k,), dtype=np.float32),
            slot_ids=np.full((k,), -1, dtype=np.int64),
            write_steps=np.full((k,), -1, dtype=np.int64),
            weights=np.zeros((k,), dtype=np.float32),
            predicted_valence=np.asarray(0.0, dtype=np.float32),
            sparsity_gini=0.0,
        )

    def _worker_loop(self) -> None:
        slot_idx = 0
        while not self._stop_event.is_set():
            slot = self._slots[slot_idx]
            # Wait briefly so shutdown is prompt even when idle
            if not slot.req_event.wait(timeout=0.05):
                continue
            slot.req_event.clear()
            if self._stop_event.is_set():
                slot.done_event.set()
                break
            try:
                assert slot.query is not None
                t0 = time.perf_counter()
                slot.result = self.bank.query(slot.query, **slot.kwargs)
                slot.lookup_ms = (time.perf_counter() - t0) * 1000.0
                slot.error = None
            except BaseException as exc:  # pragma: no cover - surfaced to caller on collect
                slot.result = None
                slot.error = exc
            finally:
                slot.done_event.set()
            slot_idx ^= 1

    def submit(self, query: np.ndarray, **query_kwargs: Any) -> None:
        """Enqueue ``query`` for background lookup in the next ping-pong buffer."""
        if self._closed:
            raise RuntimeError("AsyncMemorySidecar is closed")
        slot_idx = self._next_submit_slot
        slot = self._slots[slot_idx]
        merged = dict(self.default_query_kwargs)
        merged.update(query_kwargs)
        slot.query = np.asarray(query, dtype=np.float32)
        slot.kwargs = merged
        slot.result = None
        slot.error = None
        slot.done_event.clear()
        self._inflight_slot = slot_idx
        self._next_submit_slot ^= 1
        slot.req_event.set()

    def collect(self, *, top_k: int = 2) -> RecallResult:
        """Collect the previously submitted lookup (or exact zero/silent if none in flight)."""
        if self._inflight_slot is None:
            return self._silent_result(top_k=top_k)
        slot = self._slots[self._inflight_slot]
        slot.done_event.wait()
        self._inflight_slot = None
        if slot.error is not None:
            raise slot.error
        self._last_lookup_ms = slot.lookup_ms
        self._lookup_times_ms.append(slot.lookup_ms)
        assert slot.result is not None
        return slot.result

    def step(
        self,
        query: np.ndarray,
        compute_fn: Optional[Callable[[RecallResult], Any]] = None,
        **query_kwargs: Any,
    ) -> Tuple[RecallResult, Any]:
        """Execute one deterministic 1-step shifted async cycle.

        Returns ``(y_prev, compute_output)`` where ``y_prev`` is the retrieval result
        for ``query[t - 1]`` (exact zeros at ``t = 0``), while ``query[t]`` executes
        concurrently with ``compute_fn(y_prev)``.
        """
        top_k = int(query_kwargs.get("top_k", self.default_query_kwargs.get("top_k", 2)))
        y_prev = self.collect(top_k=top_k)
        self.submit(query, **query_kwargs)
        compute_out = compute_fn(y_prev) if compute_fn is not None else None
        self._step_count += 1
        return y_prev, compute_out

    def reset(self) -> None:
        """Flush any in-flight lookup and reset step counter to 0."""
        if self._inflight_slot is not None:
            self.collect()
        self._step_count = 0
        self._lookup_times_ms.clear()

    @property
    def last_lookup_ms(self) -> float:
        return self._last_lookup_ms

    @property
    def lookup_times_ms(self) -> List[float]:
        return list(self._lookup_times_ms)

    def close(self) -> None:
        """Cleanly terminate the background worker thread."""
        if self._closed:
            return
        if self._inflight_slot is not None:
            try:
                self.collect()
            except BaseException:
                pass
        self._closed = True
        self._stop_event.set()
        for slot in self._slots:
            slot.req_event.set()
        self._thread.join(timeout=2.0)

    def __enter__(self) -> "AsyncMemorySidecar":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def benchmark_overlap(
        self,
        queries: np.ndarray,
        *,
        compute_fn: Optional[Callable[[int, RecallResult], Any]] = None,
        compute_ms: float = 2.0,
        warmup: int = 5,
        **query_kwargs: Any,
    ) -> AsyncProfileStats:
        """Profile solo compute, synchronous lookup+compute, and 1-step async overlap.

        Also verifies exact ``0.0`` bit-identical parity between async delivered vectors
        ``y_async[t]`` and shifted synchronous vectors ``y_sync[t - 1]``.
        """
        q_arr = np.asarray(queries, dtype=np.float32)
        if q_arr.ndim != 2 or q_arr.shape[0] < warmup + 2:
            raise ValueError(f"queries must have shape (T, key_dim) with T >= {warmup + 2}")
        t_total = int(q_arr.shape[0])
        merged_kw = dict(self.default_query_kwargs)
        merged_kw.update(query_kwargs)
        top_k = int(merged_kw.get("top_k", 2))

        if compute_fn is None:
            # Default single-call GIL-releasing C ufunc workload calibrated to ~compute_ms
            # (simulates a GPU kernel / C decode step where the GIL stays continuously released)
            rng = np.random.default_rng(12345)
            probe_n = 131072
            probe_vec = rng.standard_normal((probe_n,), dtype=np.float32)
            probe_out = np.empty_like(probe_vec)
            # Warm up once, then calibrate array length for ONE continuous C call of ~compute_ms
            np.tanh(probe_vec, out=probe_out)
            t_cal0 = time.perf_counter()
            np.tanh(probe_vec, out=probe_out)
            one_ms = max((time.perf_counter() - t_cal0) * 1000.0, 0.02)
            target_n = int(np.clip(round(probe_n * (float(compute_ms) / one_ms)), 65536, 4_194_304))
            work_vec = rng.standard_normal((target_n,), dtype=np.float32)
            out_buf = np.empty_like(work_vec)

            def _default_compute(_step: int, _mem: RecallResult) -> np.ndarray:
                np.tanh(work_vec, out=out_buf)
                return out_buf

            work_fn = _default_compute
        else:
            work_fn = compute_fn

        silent = self._silent_result(top_k=top_k)

        # Ensure Voronoi index is warm before timing
        _ = self.bank.query(q_arr[0], **merged_kw)

        # 1. Solo compute timing
        solo_c_times: List[float] = []
        for t in range(t_total):
            t0 = time.perf_counter()
            work_fn(t, silent)
            dt = (time.perf_counter() - t0) * 1000.0
            if t >= warmup:
                solo_c_times.append(dt)

        # 2. Synchronous (lookup + compute) timing + shifted reference values
        sync_times: List[float] = []
        solo_l_times: List[float] = []
        sync_vals: List[np.ndarray] = []
        for t in range(t_total):
            t0 = time.perf_counter()
            tl0 = time.perf_counter()
            rec = self.bank.query(q_arr[t], **merged_kw)
            tl_ms = (time.perf_counter() - tl0) * 1000.0
            work_fn(t, rec)
            dt = (time.perf_counter() - t0) * 1000.0
            sync_vals.append(rec.values.copy())
            if t >= warmup:
                sync_times.append(dt)
                solo_l_times.append(tl_ms)

        # 3. 1-step Async overlap timing
        self.reset()
        async_times: List[float] = []
        async_vals: List[np.ndarray] = []
        for t in range(t_total):
            t0 = time.perf_counter()
            y_prev, _ = self.step(
                q_arr[t],
                compute_fn=lambda mem, step_idx=t: work_fn(step_idx, mem),
                **merged_kw,
            )
            dt = (time.perf_counter() - t0) * 1000.0
            async_vals.append(y_prev.values.copy())
            if t >= warmup:
                async_times.append(dt)
        self.reset()

        # Verify bit-identical 1-step shifted parity:
        # async_vals[0] == 0.0, and async_vals[t] == sync_vals[t - 1] for all t >= 1
        max_diff = float(np.max(np.abs(async_vals[0])))
        for t in range(1, t_total):
            d = float(np.max(np.abs(async_vals[t] - sync_vals[t - 1])))
            if d > max_diff:
                max_diff = d

        med_c = float(np.median(solo_c_times))
        med_l = float(np.median(solo_l_times))
        med_sync = float(np.median(sync_times))
        med_async = float(np.median(async_times))
        overhead = med_async - med_c
        sync_stall = max(med_sync - med_c, 1e-6)
        hidden_pct = float(np.clip((1.0 - max(overhead, 0.0) / sync_stall) * 100.0, 0.0, 100.0))
        speedup = med_sync / max(med_async, 1e-6)

        return AsyncProfileStats(
            n_steps=t_total - warmup,
            solo_compute_median_ms=med_c,
            solo_lookup_median_ms=med_l,
            sync_median_ms=med_sync,
            async_median_ms=med_async,
            overhead_ms=overhead,
            hidden_pct=hidden_pct,
            speedup_vs_sync=speedup,
            max_parity_diff=max_diff,
        )


__all__ = ["AsyncMemorySidecar", "AsyncProfileStats"]
