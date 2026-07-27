"""Shared, resource-bounded runtime for local embedding and reranker models.

The application uses one managed SentenceTransformer instance per model/device
pair. All inference passes through one process-wide semaphore so concurrent web
requests cannot oversubscribe a small CPU host.
"""

from __future__ import annotations

import math
import os
import hashlib
import threading
import time
from collections import OrderedDict, defaultdict, deque
from contextlib import contextmanager
from typing import Any, Callable, Iterable, Optional

import numpy as np

import config
from langchain_core.embeddings import Embeddings
from utils.logger import log, log_json


_registry_lock = threading.RLock()
_embedding_models: dict[tuple[str, str], "ManagedSentenceTransformer"] = {}
_rerankers: dict[tuple[str, str], "LazyCrossEncoder"] = {}
_torch_configured = False

_inference_limit = max(1, int(getattr(config, "MODEL_MAX_CONCURRENT_INFERENCE", 1)))
_inference_slots = threading.BoundedSemaphore(_inference_limit)

_metrics_lock = threading.Lock()
_latencies_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=256))
_active_inference = 0
_waiting_inference = 0
_monitor_stop: Optional[threading.Event] = None
_monitor_thread: Optional[threading.Thread] = None
_psutil_process = None


def _configure_torch_runtime() -> None:
    """Apply conservative CPU thread limits once, before model construction."""
    global _torch_configured
    if _torch_configured:
        return
    with _registry_lock:
        if _torch_configured:
            return

        cpu_threads = max(1, int(getattr(config, "MODEL_CPU_THREADS", 2)))
        interop_threads = max(1, int(getattr(config, "MODEL_CPU_INTEROP_THREADS", 1)))
        os.environ.setdefault("OMP_NUM_THREADS", str(cpu_threads))
        os.environ.setdefault("MKL_NUM_THREADS", str(cpu_threads))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

        try:
            import torch

            torch.set_num_threads(cpu_threads)
            try:
                torch.set_num_interop_threads(interop_threads)
            except RuntimeError:
                # PyTorch only permits setting inter-op threads before its first
                # parallel operation. Intra-op limiting still remains active.
                log.debug("MODEL RUNTIME: PyTorch inter-op pool was already initialized")
            log.info(
                "MODEL RUNTIME: CPU threads=%d interop=%d max_concurrent=%d",
                cpu_threads,
                interop_threads,
                _inference_limit,
            )
        except ImportError:
            log.warning("MODEL RUNTIME: PyTorch unavailable; local models cannot load")
        _torch_configured = True


def _record_latency(operation: str, elapsed_ms: float) -> None:
    with _metrics_lock:
        _latencies_ms[operation].append(float(elapsed_ms))


@contextmanager
def inference_slot(operation: str):
    """Bound process-wide local model concurrency and record queue/inference time."""
    global _active_inference, _waiting_inference
    wait_started = time.perf_counter()
    with _metrics_lock:
        _waiting_inference += 1
    _inference_slots.acquire()
    wait_ms = (time.perf_counter() - wait_started) * 1000.0
    with _metrics_lock:
        _waiting_inference -= 1
        _active_inference += 1

    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        with _metrics_lock:
            _active_inference -= 1
        _inference_slots.release()
        _record_latency(operation, elapsed_ms)
        slow_threshold = float(getattr(config, "MODEL_SLOW_INFERENCE_MS", 2000.0))
        logger = log.warning if elapsed_ms >= slow_threshold else log.debug
        logger(
            "MODEL INFERENCE: operation=%s elapsed_ms=%.1f queue_wait_ms=%.1f",
            operation,
            elapsed_ms,
            wait_ms,
        )


def run_inference(operation: str, func: Callable[..., Any], *args, **kwargs):
    with inference_slot(operation):
        return func(*args, **kwargs)


class ManagedSentenceTransformer:
    """SentenceTransformer facade that serializes and measures encode calls."""

    def __init__(self, client: Any, model_name: str, device: str):
        self._client = client
        self.model_name = model_name
        self.device_name = device

    def encode(self, *args, **kwargs):
        return run_inference("embedding", self._client.encode, *args, **kwargs)

    @property
    def client(self):
        return self._client

    def __getattr__(self, name: str):
        return getattr(self._client, name)


def get_sentence_transformer(
    model_name: str,
    *,
    local_files_only: Optional[bool] = None,
    device: Optional[str] = None,
) -> ManagedSentenceTransformer:
    """Return the process-wide managed instance for a model/device pair."""
    resolved_device = device or getattr(config, "MODEL_INFERENCE_DEVICE", "cpu")
    key = (model_name, resolved_device)
    cached = _embedding_models.get(key)
    if cached is not None:
        return cached

    with _registry_lock:
        cached = _embedding_models.get(key)
        if cached is not None:
            return cached

        started = time.perf_counter()
        _configure_torch_runtime()
        from sentence_transformers import SentenceTransformer

        local_only = (
            getattr(config, "EMBEDDING_LOCAL_FILES_ONLY", True)
            if local_files_only is None
            else bool(local_files_only)
        )
        client = SentenceTransformer(
            model_name,
            device=resolved_device,
            local_files_only=local_only,
        )
        managed = ManagedSentenceTransformer(client, model_name, resolved_device)
        _embedding_models[key] = managed
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        _record_latency("embedding_model_load", elapsed_ms)
        log.info(
            "MODEL RUNTIME: shared embedding model loaded model=%s device=%s elapsed_ms=%.1f",
            model_name,
            resolved_device,
            elapsed_ms,
        )
        log_runtime_metrics(reason="embedding_model_loaded")
        return managed


class SharedLangChainEmbeddings(Embeddings):
    """LangChain embedding adapter backed by the shared model registry."""

    def __init__(
        self,
        model_name: str,
        *,
        normalize_embeddings: bool = True,
        local_files_only: Optional[bool] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.normalize_embeddings = normalize_embeddings
        self._model = get_sentence_transformer(
            model_name,
            local_files_only=local_files_only,
            device=device,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        clean_texts = [text.replace("\n", " ") for text in texts]
        vectors = self._model.encode(
            clean_texts,
            show_progress_bar=False,
            normalize_embeddings=self.normalize_embeddings,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class LazyCrossEncoder:
    """Load a cross-encoder once, on the first score request."""

    def __init__(
        self,
        model_name: str,
        *,
        local_files_only: bool = True,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = device
        self.local_files_only = local_files_only
        self._client = None
        self._load_lock = threading.Lock()
        self._load_error: Optional[Exception] = None
        self._score_cache_size = max(
            0,
            int(getattr(config, "MODEL_RERANKER_CACHE_SIZE", 512)),
        )
        self._score_cache: OrderedDict[str, float] = OrderedDict()
        self._score_cache_lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._client is not None

    @property
    def load_failed(self) -> bool:
        return self._load_error is not None

    def _ensure_loaded(self):
        if self._client is not None:
            return self._client
        if self._load_error is not None:
            raise RuntimeError(f"reranker model unavailable: {self._load_error}")

        with self._load_lock:
            if self._client is not None:
                return self._client
            if self._load_error is not None:
                raise RuntimeError(f"reranker model unavailable: {self._load_error}")

            try:
                with _registry_lock:
                    started = time.perf_counter()
                    _configure_torch_runtime()
                    from sentence_transformers import CrossEncoder

                    self._client = CrossEncoder(
                        self.model_name,
                        device=self.device,
                        local_files_only=self.local_files_only,
                    )
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                _record_latency("reranker_model_load", elapsed_ms)
                log.info(
                    "MODEL RUNTIME: lazy reranker loaded model=%s device=%s elapsed_ms=%.1f",
                    self.model_name,
                    self.device,
                    elapsed_ms,
                )
                log_runtime_metrics(reason="reranker_model_loaded")
            except Exception as exc:
                self._load_error = exc
                raise
        return self._client

    @staticmethod
    def _pair_cache_key(pair: tuple[str, str]) -> str:
        left, right = pair
        digest = hashlib.sha256()
        digest.update(str(left).encode("utf-8", errors="replace"))
        digest.update(b"\0")
        digest.update(str(right).encode("utf-8", errors="replace"))
        return digest.hexdigest()

    def score(self, text_pairs: list[tuple[str, str]]):
        pairs = [(str(left), str(right)) for left, right in text_pairs]
        if not pairs:
            return np.asarray([], dtype=np.float32)

        results: list[Optional[float]] = [None] * len(pairs)
        misses: OrderedDict[str, dict[str, Any]] = OrderedDict()
        cache_hits = 0

        for index, pair in enumerate(pairs):
            key = self._pair_cache_key(pair)
            cached = None
            if self._score_cache_size > 0:
                with self._score_cache_lock:
                    if key in self._score_cache:
                        cached = self._score_cache[key]
                        self._score_cache.move_to_end(key)
            if cached is not None:
                results[index] = float(cached)
                cache_hits += 1
                continue

            item = misses.setdefault(key, {"pair": pair, "indexes": []})
            item["indexes"].append(index)

        if misses:
            client = self._ensure_loaded()
            missing_items = list(misses.items())
            raw_scores = run_inference(
                "reranking",
                client.predict,
                [item["pair"] for _key, item in missing_items],
            )
            if getattr(raw_scores, "ndim", 1) > 1:
                predicted = [float(row[1]) for row in raw_scores]
            else:
                predicted = [float(value) for value in raw_scores]

            for (key, item), score in zip(missing_items, predicted):
                for index in item["indexes"]:
                    results[index] = score
                if self._score_cache_size > 0:
                    with self._score_cache_lock:
                        self._score_cache[key] = score
                        self._score_cache.move_to_end(key)
                        while len(self._score_cache) > self._score_cache_size:
                            self._score_cache.popitem(last=False)

        log.debug(
            "MODEL RUNTIME: reranker pairs=%d cache_hits=%d unique_misses=%d",
            len(pairs),
            cache_hits,
            len(misses),
        )
        return np.asarray(
            [float(value) for value in results],
            dtype=np.float32,
        )


def get_lazy_cross_encoder(
    model_name: str,
    *,
    local_files_only: bool = True,
    device: Optional[str] = None,
) -> LazyCrossEncoder:
    resolved_device = device or getattr(config, "MODEL_INFERENCE_DEVICE", "cpu")
    key = (model_name, resolved_device)
    with _registry_lock:
        reranker = _rerankers.get(key)
        if reranker is None:
            reranker = LazyCrossEncoder(
                model_name,
                local_files_only=local_files_only,
                device=resolved_device,
            )
            _rerankers[key] = reranker
        return reranker


def _percentile(values: Iterable[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, max(0, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


def runtime_snapshot() -> dict[str, Any]:
    """Return process and local-model metrics without failing the application."""
    global _psutil_process
    with _metrics_lock:
        latency = {
            name: {
                "count": len(values),
                "avg_ms": round(sum(values) / len(values), 1) if values else 0.0,
                "p95_ms": round(_percentile(values, 0.95), 1),
                "max_ms": round(max(values), 1) if values else 0.0,
            }
            for name, values in _latencies_ms.items()
        }
        active = _active_inference
        waiting = _waiting_inference

    snapshot: dict[str, Any] = {
        "embedding_models": len(_embedding_models),
        "rerankers_configured": len(_rerankers),
        "rerankers_loaded": sum(item.is_loaded for item in _rerankers.values()),
        "active_inference": active,
        "waiting_inference": waiting,
        "max_concurrent_inference": _inference_limit,
        "latency": latency,
    }
    try:
        import psutil

        if _psutil_process is None:
            _psutil_process = psutil.Process(os.getpid())
        process = _psutil_process
        memory = process.memory_info()
        full_memory = process.memory_full_info()
        snapshot.update(
            {
                "pid": process.pid,
                "cpu_percent": process.cpu_percent(interval=None),
                "working_set_mb": round(memory.rss / (1024 * 1024), 1),
                "private_memory_mb": round(
                    getattr(full_memory, "private", getattr(full_memory, "uss", memory.rss))
                    / (1024 * 1024),
                    1,
                ),
            }
        )
    except Exception:
        snapshot["process_metrics_available"] = False
    return snapshot


def log_runtime_metrics(*, reason: str = "periodic") -> None:
    if not getattr(config, "MODEL_RUNTIME_MONITORING_ENABLED", False):
        return
    log_json("model_runtime_metrics", reason=reason, **runtime_snapshot())


def start_runtime_monitor(interval_seconds: Optional[int] = None) -> Callable[[], None]:
    """Start one low-overhead daemon monitor and return its stop callback."""
    global _monitor_stop, _monitor_thread
    if not getattr(config, "MODEL_RUNTIME_MONITORING_ENABLED", False):
        return lambda: None

    with _registry_lock:
        if _monitor_thread is not None and _monitor_thread.is_alive():
            return stop_runtime_monitor

        interval = max(
            5,
            int(
                interval_seconds
                if interval_seconds is not None
                else getattr(config, "MODEL_RUNTIME_METRICS_INTERVAL_SECONDS", 60)
            ),
        )
        _monitor_stop = threading.Event()

        def _monitor() -> None:
            log_runtime_metrics(reason="startup")
            while _monitor_stop is not None and not _monitor_stop.wait(interval):
                log_runtime_metrics(reason="periodic")

        _monitor_thread = threading.Thread(
            target=_monitor,
            name="model-runtime-monitor",
            daemon=True,
        )
        _monitor_thread.start()
        return stop_runtime_monitor


def stop_runtime_monitor() -> None:
    global _monitor_stop, _monitor_thread
    with _registry_lock:
        if _monitor_stop is not None:
            _monitor_stop.set()
        _monitor_stop = None
        _monitor_thread = None


def _reset_for_tests() -> None:
    """Clear process-wide registries. Intended only for isolated unit tests."""
    global _torch_configured, _psutil_process
    stop_runtime_monitor()
    with _registry_lock:
        _embedding_models.clear()
        _rerankers.clear()
        _torch_configured = False
        _psutil_process = None
    with _metrics_lock:
        _latencies_ms.clear()
