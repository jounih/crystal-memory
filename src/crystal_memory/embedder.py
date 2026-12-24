"""Pluggable text embedders for ResearchNotebook.

Ships a fast, zero-dependency, offline ``SpectralHashEmbedder`` (word unigrams +
bigrams + character n-grams via deterministic signed feature hashing + smooth
IDF + corpus background centering) AND an optional ``SentenceTransformerEmbedder``
when ``sentence-transformers`` is installed.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import re
from typing import Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

from .read_rules import l2_normalize

_RE_WORD = re.compile(r"[a-zA-Z0-9]+(?:[._-][a-zA-Z0-9]+)*")
_RE_SPLIT = re.compile(r"[-_.]|(?<=[a-z])(?=[A-Z])")

_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "do", "does", "done", "for", "from", "had", "has", "have",
        "how", "if", "in", "into", "is", "it", "its", "may", "might", "more",
        "most", "no", "not", "of", "on", "only", "or", "other", "our", "out",
        "over", "per", "so", "some", "such", "than", "that", "the", "their",
        "them", "then", "there", "these", "they", "this", "to", "too", "under",
        "up", "use", "using", "via", "was", "we", "were", "what", "when", "where",
        "which", "while", "who", "why", "will", "with", "within", "without",
    }
)


@runtime_checkable
class TextEmbedder(Protocol):
    """Minimal protocol satisfied by all pluggable text embedders."""

    @property
    def dim(self) -> int: ...

    def fit(self, texts: Sequence[str]) -> "TextEmbedder": ...

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _extract_features(text: str, *, include_bigrams: bool = True, include_char_ngrams: bool = True) -> List[Tuple[str, float]]:
    """Extract weighted word unigrams, bigrams, and character 4-grams."""
    if not text:
        return []
    words: List[str] = []
    for raw in _RE_WORD.findall(text):
        low = raw.lower()
        subparts = [p.lower() for p in _RE_SPLIT.split(raw) if len(p) >= 2]
        if len(low) >= 2 and low not in _STOPWORDS:
            words.append(low)
        for sp in subparts:
            if sp != low and sp not in _STOPWORDS:
                words.append(sp)

    feats: List[Tuple[str, float]] = [(f"w:{w}", 1.5) for w in words]
    if include_bigrams and len(words) >= 2:
        for i in range(len(words) - 1):
            feats.append((f"b:{words[i]}_{words[i + 1]}", 1.15))
    if include_char_ngrams:
        for w in words:
            if len(w) >= 5:
                padded = f"<{w}>"
                for i in range(len(padded) - 3):
                    feats.append((f"c:{padded[i : i + 4]}", 0.45))
    return feats


def _hash_bucket_sign(feature: str, dim: int, salt: str) -> Tuple[int, float]:
    digest = hashlib.blake2b(f"{salt}|{feature}".encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little", signed=False)
    idx = (val >> 1) % dim
    sign = 1.0 if (val & 1) == 0 else -1.0
    return idx, sign


class SpectralHashEmbedder:
    """Zero-dependency deterministic spectral text embedder (NumPy + stdlib only).

    Projects word unigrams, bigrams, and character 4-grams via signed feature
    hashing into ``dim`` dimensions, applies smooth IDF weighting, and optionally
    subtracts the corpus mean direction (rank-1 background shaving) when fitted
    on a collection of notes so semantically unrelated queries stay near-orthogonal.
    """

    def __init__(
        self,
        dim: int = 384,
        *,
        seed: int = 42,
        include_bigrams: bool = True,
        include_char_ngrams: bool = True,
        center_corpus: bool = True,
    ) -> None:
        if dim < 16:
            raise ValueError(f"dim must be >= 16, got {dim}")
        self._dim = int(dim)
        self.seed = int(seed)
        self._salt = f"cm-spec-{self.seed}"
        self.include_bigrams = bool(include_bigrams)
        self.include_char_ngrams = bool(include_char_ngrams)
        self.center_corpus = bool(center_corpus)
        self.idf_table: Dict[str, float] = {}
        self.default_idf: float = 1.0
        self.corpus_mean: Optional[np.ndarray] = None
        self._hash_cache: Dict[str, Tuple[int, float]] = {}

    @property
    def dim(self) -> int:
        return self._dim

    def _bucket(self, feat: str) -> Tuple[int, float]:
        cached = self._hash_cache.get(feat)
        if cached is not None:
            return cached
        res = _hash_bucket_sign(feat, self._dim, self._salt)
        if len(self._hash_cache) < 200_000:
            self._hash_cache[feat] = res
        return res

    def _raw_encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros((self._dim,), dtype=np.float32)
        feats = _extract_features(
            text,
            include_bigrams=self.include_bigrams,
            include_char_ngrams=self.include_char_ngrams,
        )
        if not feats:
            return vec
        counts: Counter[str] = Counter()
        base_w: Dict[str, float] = {}
        for f_name, w in feats:
            counts[f_name] += 1
            if f_name not in base_w:
                base_w[f_name] = w
        for f_name, tf in counts.items():
            idx, sign = self._bucket(f_name)
            idf = self.idf_table.get(f_name, self.default_idf)
            weight = base_w[f_name] * (1.0 + math.log(float(tf))) * idf
            vec[idx] += np.float32(sign * weight)
        return vec

    def fit(self, texts: Sequence[str]) -> "SpectralHashEmbedder":
        """Fit smooth corpus IDF weights and optional background mean direction."""
        n_docs = len(texts)
        if n_docs == 0:
            return self
        df: Counter[str] = Counter()
        for t in texts:
            feats = _extract_features(
                t,
                include_bigrams=self.include_bigrams,
                include_char_ngrams=self.include_char_ngrams,
            )
            for f_name in {name for name, _ in feats}:
                df[f_name] += 1
        self.idf_table = {
            f_name: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0
            for f_name, count in df.items()
        }
        self.default_idf = math.log(n_docs + 1.0) + 1.0

        if self.center_corpus and n_docs >= 4:
            raw = np.stack([l2_normalize(self._raw_encode_one(t), axis=-1) for t in texts], axis=0)
            mean_v = np.mean(raw, axis=0).astype(np.float32)
            # Gentle 0.35 damping removes shared boilerplate without collapsing tiny corpora
            self.corpus_mean = np.float32(0.35) * mean_v
        else:
            self.corpus_mean = None
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode a sequence of texts into unit-normalized ``(N, dim)`` float32 vectors."""
        if len(texts) == 0:
            return np.zeros((0, self._dim), dtype=np.float32)
        mat = np.stack([self._raw_encode_one(t) for t in texts], axis=0)
        mat = l2_normalize(mat, axis=-1)
        if self.corpus_mean is not None:
            non_empty = np.linalg.norm(mat, axis=-1, keepdims=True) > 1e-6
            mat = np.where(non_empty, mat - self.corpus_mean[None, :], mat)
            mat = l2_normalize(mat, axis=-1)
        return mat.astype(np.float32, copy=False)

    def state_dict(self) -> Dict[str, np.ndarray]:
        """Serialize embedder IDF and background state to pure NumPy arrays."""
        keys = np.asarray(list(self.idf_table.keys()), dtype=str)
        vals = np.asarray([self.idf_table[k] for k in keys], dtype=np.float32)
        out: Dict[str, np.ndarray] = {
            "emb_meta": np.asarray(
                [self._dim, self.seed, int(self.include_bigrams), int(self.include_char_ngrams), int(self.center_corpus)],
                dtype=np.int64,
            ),
            "emb_default_idf": np.asarray([self.default_idf], dtype=np.float32),
            "emb_idf_keys": keys,
            "emb_idf_vals": vals,
        }
        if self.corpus_mean is not None:
            out["emb_corpus_mean"] = self.corpus_mean
        return out

    @classmethod
    def from_state_dict(cls, data: Dict[str, np.ndarray]) -> "SpectralHashEmbedder":
        meta = data["emb_meta"]
        emb = cls(
            dim=int(meta[0]),
            seed=int(meta[1]),
            include_bigrams=bool(meta[2]),
            include_char_ngrams=bool(meta[3]),
            center_corpus=bool(meta[4]),
        )
        emb.default_idf = float(data["emb_default_idf"][0])
        emb.idf_table = {
            str(k): float(v)
            for k, v in zip(data["emb_idf_keys"].tolist(), data["emb_idf_vals"].tolist())
        }
        if "emb_corpus_mean" in data:
            emb.corpus_mean = np.asarray(data["emb_corpus_mean"], dtype=np.float32)
        return emb


class SentenceTransformerEmbedder:
    """Optional dense neural embedder backed by ``sentence-transformers``."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", *, device: Optional[str] = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "SentenceTransformerEmbedder requires optional dependency `sentence-transformers`. "
                "Install it with: pip install 'crystal-memory[embed]'"
            ) from exc
        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        self._dim = int(self._model.get_sentence_embedding_dimension())

    @property
    def dim(self) -> int:
        return self._dim

    def fit(self, texts: Sequence[str]) -> "SentenceTransformerEmbedder":
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if len(texts) == 0:
            return np.zeros((0, self._dim), dtype=np.float32)
        vecs = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def make_embedder(embedder: str | TextEmbedder = "spectral", *, dim: int = 384) -> TextEmbedder:
    """Resolve an embedder specifier (``"spectral"``, ``"auto"``, ``"bge"``, or custom instance)."""
    if isinstance(embedder, TextEmbedder):
        return embedder
    name = str(embedder).strip().lower()
    if name in ("spectral", "hash", "default"):
        return SpectralHashEmbedder(dim=dim)
    if name in ("bge", "sentence-transformers", "st"):
        return SentenceTransformerEmbedder()
    if name == "auto":
        try:
            return SentenceTransformerEmbedder()
        except Exception:
            return SpectralHashEmbedder(dim=dim)
    # Treat any other string (e.g. "all-MiniLM-L6-v2") as a SentenceTransformer model ID
    return SentenceTransformerEmbedder(model_name=str(embedder))


__all__ = [
    "SentenceTransformerEmbedder",
    "SpectralHashEmbedder",
    "TextEmbedder",
    "make_embedder",
]
