"""ResearchNotebook: drop-in persistent semantic memory for folders of notes & code.

Combines a :class:`ZeroSoftmaxBank` (balanced Voronoi zero-softmax retrieval,
signed valence, Bayesian eviction, 1-shot live overwrite) with a lightweight
SQLite metadata store and a pluggable embedder (instant offline
:class:`SpectralHashEmbedder` by default, or optional ``sentence-transformers``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import datetime
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .bank import ZeroSoftmaxBank
from .embedder import SpectralHashEmbedder, TextEmbedder, make_embedder
from .read_rules import l2_normalize

DEFAULT_EXTENSIONS = (".md", ".txt", ".rst", ".py", ".json", ".yaml", ".yml", ".toml")
SKIP_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv", ".mypy_cache"})
_RE_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class NotebookHit:
    """Single retrieved note/chunk from :class:`ResearchNotebook`."""

    doc_id: str
    title: str
    text: str
    score: float
    weight: float
    valence: float
    pinned: bool
    source_path: str = ""
    tags: List[str] = field(default_factory=list)
    slot_id: int = -1
    hop: int = 1


@dataclass
class ConnectionBridge:
    """Multi-hop associative connection discovered between ``topic_a`` and ``topic_b``."""

    topic_a: str
    topic_b: str
    anchors_a: List[NotebookHit]
    anchors_b: List[NotebookHit]
    bridges: List[NotebookHit]


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _chunk_text(text: str, *, title: str, chunk_chars: int = 800, overlap_chars: int = 120) -> List[Tuple[str, str]]:
    """Split markdown or plain text into clean heading-aware chunks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_chars:
        return [(title, cleaned)]

    # Split markdown on top-level headings first when present
    matches = list(_RE_HEADING.finditer(cleaned))
    sections: List[Tuple[str, str]] = []
    if matches:
        if matches[0].start() > 0:
            preamble = cleaned[: matches[0].start()].strip()
            if preamble:
                sections.append((title, preamble))
        for idx, m in enumerate(matches):
            sec_title = f"{title} :: {m.group(2).strip()}" if title else m.group(2).strip()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
            body = cleaned[m.start() : end].strip()
            if body:
                sections.append((sec_title, body))
    else:
        sections.append((title, cleaned))

    chunks: List[Tuple[str, str]] = []
    step = max(128, int(chunk_chars) - int(overlap_chars))
    for sec_title, body in sections:
        if len(body) <= chunk_chars:
            chunks.append((sec_title, body))
            continue
        start = 0
        part = 1
        while start < len(body):
            piece = body[start : start + chunk_chars].strip()
            if piece:
                chunks.append((f"{sec_title} [{part}]", piece))
                part += 1
            if start + chunk_chars >= len(body):
                break
            start += step
    return chunks


class ResearchNotebook:
    """Persistent semantic notebook backed by SQLite metadata + ``.npz`` ZeroSoftmaxBank.

    Example:
        >>> nb = ResearchNotebook()
        >>> nb.add("k-WTA lateral inhibition prevents softmax filler dilution.", title="Zero-Softmax", valence=1.0)
        >>> hits = nb.search("filler dilution")
    """

    def __init__(
        self,
        *,
        embedder: str | TextEmbedder = "spectral",
        dim: int = 384,
        max_slots: int = 65536,
        read_rule: str = "kwta",
        tau: float = 0.22,
        margin: float = 0.02,
        voronoi_min_slots: int = 512,
        seed: int = 42,
    ) -> None:
        self.embedder: TextEmbedder = make_embedder(embedder, dim=dim)
        self.bank = ZeroSoftmaxBank(
            key_dim=self.embedder.dim,
            val_dim=self.embedder.dim,
            max_slots=max_slots,
            read_rule=read_rule,
            tau=tau,
            margin=margin,
            voronoi_min_slots=voronoi_min_slots,
            seed=seed,
        )
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS entries (
                slot_id INTEGER PRIMARY KEY,
                doc_id TEXT UNIQUE NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                source_path TEXT NOT NULL DEFAULT '',
                valence REAL NOT NULL DEFAULT 0.0,
                pinned INTEGER NOT NULL DEFAULT 0,
                tags_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                updated_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_entries_doc_id ON entries(doc_id);
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __len__(self) -> int:
        return self.bank.size

    def _make_doc_id(self, title: str, text: str) -> str:
        digest = hashlib.sha256(f"{title}|{text}".encode("utf-8")).hexdigest()[:12]
        slug = re.sub(r"[^a-z0-9]+", "-", (title or "note").lower()).strip("-")[:28] or "note"
        return f"{slug}-{digest}"

    def add(
        self,
        text: str,
        *,
        title: str = "",
        doc_id: Optional[str] = None,
        source_path: str = "",
        valence: float = 0.0,
        surprise: float = 1.0,
        pinned: bool = False,
        tags: Optional[Sequence[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Add a note or perform an exact 1-shot in-place overwrite if ``doc_id`` exists."""
        body = text.strip()
        if not body:
            raise ValueError("Cannot add empty text to ResearchNotebook")
        did = doc_id or self._make_doc_id(title, body)
        embed_input = f"{title}\n{body}" if title else body
        vec = self.embedder.encode([embed_input])[0]

        slot = int(
            self.bank.write(
                vec,
                vec,
                valence=valence,
                surprise=surprise,
                pinned=pinned,
                key_ids=[did],
                force=True,
            )
        )
        if slot < 0:
            raise RuntimeError("Failed to allocate memory slot (bank full of pinned entries)")

        # Remove any stale SQLite row that previously occupied this evicted slot
        self._conn.execute("DELETE FROM entries WHERE slot_id = ? AND doc_id != ?", (slot, did))
        self._conn.execute(
            """
            INSERT INTO entries (slot_id, doc_id, title, text, source_path, valence, pinned, tags_json, metadata_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                slot_id = excluded.slot_id,
                title = excluded.title,
                text = excluded.text,
                source_path = excluded.source_path,
                valence = excluded.valence,
                pinned = excluded.pinned,
                tags_json = excluded.tags_json,
                metadata_json = excluded.metadata_json,
                updated_at = excluded.updated_at
            """,
            (
                slot,
                did,
                title or did,
                body,
                source_path,
                float(max(-1.0, min(1.0, valence))),
                1 if pinned else 0,
                json.dumps(list(tags or [])),
                json.dumps(metadata or {}),
                _utc_now(),
            ),
        )
        self._conn.commit()
        return did

    def overwrite(
        self,
        doc_id: str,
        text: str,
        *,
        title: Optional[str] = None,
        valence: Optional[float] = None,
        pinned: Optional[bool] = None,
        tags: Optional[Sequence[str]] = None,
    ) -> str:
        """1-shot live update of an existing note with zero forgetting of other entries."""
        row = self._conn.execute("SELECT * FROM entries WHERE doc_id = ?", (doc_id,)).fetchone()
        if row is None:
            return self.add(
                text,
                title=title or doc_id,
                doc_id=doc_id,
                valence=0.0 if valence is None else valence,
                pinned=False if pinned is None else pinned,
                tags=tags,
            )
        eff_title = row["title"] if title is None else title
        eff_val = float(row["valence"]) if valence is None else float(valence)
        eff_pin = bool(row["pinned"]) if pinned is None else bool(pinned)
        eff_tags = json.loads(row["tags_json"]) if tags is None else list(tags)
        return self.add(
            text,
            title=eff_title,
            doc_id=doc_id,
            source_path=row["source_path"],
            valence=eff_val,
            pinned=eff_pin,
            tags=eff_tags,
            metadata=json.loads(row["metadata_json"]),
        )

    def pin(self, doc_id: str, pinned: bool = True) -> None:
        """Pin or unpin a note so Bayesian eviction never drops it."""
        self.bank.pin(doc_id, pinned=pinned)
        self._conn.execute("UPDATE entries SET pinned = ? WHERE doc_id = ?", (1 if pinned else 0, doc_id))
        self._conn.commit()

    def evict(self, doc_id: str) -> bool:
        """Remove a note from both the vector bank and metadata table."""
        removed = self.bank.evict(doc_id)
        self._conn.execute("DELETE FROM entries WHERE doc_id = ?", (doc_id,))
        self._conn.commit()
        return removed

    def index_folder(
        self,
        folder: Union[str, Path],
        *,
        extensions: Sequence[str] = DEFAULT_EXTENSIONS,
        chunk_chars: int = 800,
        overlap_chars: int = 120,
        max_files: int = 5000,
    ) -> Dict[str, int]:
        """Index a folder of markdown/text/code files in one vectorized batch."""
        root = Path(folder).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Folder does not exist: {root}")

        ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        files: List[Path] = []
        for path in sorted(root.rglob("*")):
            if len(files) >= max_files:
                break
            if not path.is_file():
                continue
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if path.suffix.lower() not in ext_set:
                continue
            files.append(path)

        records: List[Tuple[str, str, str, str]] = []  # (doc_id, title, body, rel_path)
        for path in files:
            try:
                raw = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            rel = str(path.relative_to(root))
            chunks = _chunk_text(raw, title=rel, chunk_chars=chunk_chars, overlap_chars=overlap_chars)
            for c_idx, (c_title, c_body) in enumerate(chunks):
                did = f"{rel}#chunk-{c_idx}"
                records.append((did, c_title, c_body, rel))

        if not records:
            return {"files": len(files), "chunks": 0}

        embed_texts = [f"{title}\n{body}" for _, title, body, _ in records]
        self.embedder.fit(embed_texts)
        vecs = self.embedder.encode(embed_texts)

        doc_ids = [r[0] for r in records]
        slots = self.bank.write(vecs, vecs, key_ids=doc_ids, force=True)

        now = _utc_now()
        rows_to_upsert = []
        for (did, title, body, rel), slot_i in zip(records, slots.tolist()):
            if slot_i < 0:
                continue
            rows_to_upsert.append((int(slot_i), did, title, body, rel, 0.0, 0, "[]", "{}", now))

        # Keep SQLite synchronized with exact bank slot IDs
        used_slots = [(r[0], r[1]) for r in rows_to_upsert]
        self._conn.executemany("DELETE FROM entries WHERE slot_id = ? AND doc_id != ?", used_slots)
        self._conn.executemany(
            """
            INSERT INTO entries (slot_id, doc_id, title, text, source_path, valence, pinned, tags_json, metadata_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                slot_id = excluded.slot_id,
                title = excluded.title,
                text = excluded.text,
                source_path = excluded.source_path,
                updated_at = excluded.updated_at
            """,
            rows_to_upsert,
        )
        self._conn.commit()
        if self.bank.size >= self.bank.voronoi_min_slots:
            self.bank.build_voronoi_index()
        return {"files": len(files), "chunks": len(rows_to_upsert)}

    def _rows_by_slots(self, slot_ids: Iterable[int]) -> Dict[int, sqlite3.Row]:
        valid = sorted({int(s) for s in slot_ids if int(s) >= 0})
        if not valid:
            return {}
        placeholders = ",".join("?" for _ in valid)
        rows = self._conn.execute(
            f"SELECT * FROM entries WHERE slot_id IN ({placeholders})",
            valid,
        ).fetchall()
        return {int(r["slot_id"]): r for r in rows}

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        hops: int = 1,
        valence: Optional[float] = None,
        rule: Optional[str] = None,
        tau: Optional[float] = None,
        margin: Optional[float] = None,
        update_precision: bool = True,
    ) -> List[NotebookHit]:
        """Semantic search returning ranked :class:`NotebookHit` objects (or ``[]`` when silent)."""
        if self.bank.size == 0 or not query.strip():
            return []
        q_vec = self.embedder.encode([query])[0]
        if float(np.linalg.norm(q_vec)) < 1e-6:
            return []

        res = self.bank.query(
            q_vec,
            rule=rule,
            top_k=top_k,
            hops=hops,
            hop_blend=0.25 if hops > 1 else 0.0,
            tau=tau,
            margin=margin,
            query_valence=valence,
            update_precision=update_precision,
        )

        # Collect hits across all hops when hops > 1, deduplicating by slot_id
        traces = res.hop_trace if (hops > 1 and res.hop_trace is not None) else [res]
        collected: List[Tuple[int, float, float, int]] = []  # (slot_id, score, weight, hop_num)
        seen_slots: set[int] = set()
        for h_idx, h_res in enumerate(traces, start=1):
            fired_flag = bool(np.any(h_res.fired))
            if not fired_flag:
                continue
            s_ids = np.asarray(h_res.slot_ids).reshape(-1).tolist()
            s_sc = np.asarray(h_res.top_scores).reshape(-1).tolist()
            s_wt = np.asarray(h_res.weights).reshape(-1).tolist()
            for sid, sc, wt in zip(s_ids, s_sc, s_wt):
                if sid < 0 or sid in seen_slots or wt <= 1e-6:
                    continue
                seen_slots.add(sid)
                collected.append((sid, float(sc), float(wt), h_idx))

        if not collected:
            return []

        row_map = self._rows_by_slots(sid for sid, _, _, _ in collected)
        hits: List[NotebookHit] = []
        for sid, sc, wt, hop_num in collected:
            row = row_map.get(sid)
            if row is None:
                continue
            hits.append(
                NotebookHit(
                    doc_id=str(row["doc_id"]),
                    title=str(row["title"]),
                    text=str(row["text"]),
                    score=sc,
                    weight=wt,
                    valence=float(row["valence"]),
                    pinned=bool(row["pinned"]),
                    source_path=str(row["source_path"]),
                    tags=json.loads(row["tags_json"]),
                    slot_id=sid,
                    hop=hop_num,
                )
            )
        return hits

    def connect(
        self,
        topic_a: str,
        topic_b: str,
        *,
        top_k: int = 3,
        max_bridges: int = 5,
        tau: Optional[float] = None,
    ) -> ConnectionBridge:
        """Connect two distant concepts via multi-hop associative bridge discovery.

        Finds resonant anchors for ``topic_a`` and ``topic_b``, then surfaces
        bridge notes that jointly resonate with both endpoints and their 1-hop
        semantic neighborhoods.
        """
        anchors_a = self.search(topic_a, top_k=top_k, hops=1, tau=tau, margin=0.0)
        anchors_b = self.search(topic_b, top_k=top_k, hops=1, tau=tau, margin=0.0)

        if self.bank.size == 0:
            return ConnectionBridge(topic_a, topic_b, anchors_a, anchors_b, [])

        qa, qb = self.embedder.encode([topic_a, topic_b])
        active = np.flatnonzero(self.bank.active_mask)
        k_act = self.bank.keys[active]

        # Build enriched neighborhood prototypes for A and B (query + top anchor keys)
        proto_a = qa.copy()
        if anchors_a:
            a_slots = [h.slot_id for h in anchors_a if h.slot_id >= 0]
            if a_slots:
                proto_a = l2_normalize(0.65 * qa + 0.35 * np.mean(self.bank.keys[a_slots], axis=0), axis=-1)
        proto_b = qb.copy()
        if anchors_b:
            b_slots = [h.slot_id for h in anchors_b if h.slot_id >= 0]
            if b_slots:
                proto_b = l2_normalize(0.65 * qb + 0.35 * np.mean(self.bank.keys[b_slots], axis=0), axis=-1)

        sim_a = np.maximum(k_act @ proto_a, np.float32(0.0))
        sim_b = np.maximum(k_act @ proto_b, np.float32(0.0))
        # Geometric-mean bridge score: strictly requires non-zero resonance with BOTH topics!
        bridge_score = np.sqrt(sim_a * sim_b)

        eff_tau = float(self.bank.tau * 0.65) if tau is None else float(tau * 0.65)
        cand_mask = (sim_a >= eff_tau * 0.5) & (sim_b >= eff_tau * 0.5) & (bridge_score >= eff_tau)
        cand_local = np.flatnonzero(cand_mask)

        bridges: List[NotebookHit] = []
        if cand_local.size > 0:
            order = np.argsort(-bridge_score[cand_local])[:max_bridges]
            chosen_local = cand_local[order]
            chosen_slots = active[chosen_local].tolist()
            row_map = self._rows_by_slots(chosen_slots)
            scores_sel = bridge_score[chosen_local]
            norm_w = scores_sel / max(float(np.sum(scores_sel)), 1e-8)
            for sid, sc, wt in zip(chosen_slots, scores_sel.tolist(), norm_w.tolist()):
                row = row_map.get(sid)
                if row is None:
                    continue
                bridges.append(
                    NotebookHit(
                        doc_id=str(row["doc_id"]),
                        title=str(row["title"]),
                        text=str(row["text"]),
                        score=float(sc),
                        weight=float(wt),
                        valence=float(row["valence"]),
                        pinned=bool(row["pinned"]),
                        source_path=str(row["source_path"]),
                        tags=json.loads(row["tags_json"]),
                        slot_id=sid,
                        hop=2,
                    )
                )

        return ConnectionBridge(
            topic_a=topic_a,
            topic_b=topic_b,
            anchors_a=anchors_a,
            anchors_b=anchors_b,
            bridges=bridges,
        )

    def stats(self) -> Dict[str, Any]:
        """Return compact operational telemetry for the notebook."""
        total_rows = int(self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0])
        pinned_rows = int(self._conn.execute("SELECT COUNT(*) FROM entries WHERE pinned = 1").fetchone()[0])
        return {
            "entries": total_rows,
            "active_slots": self.bank.size,
            "max_slots": self.bank.max_slots,
            "pinned": pinned_rows,
            "dim": self.bank.key_dim,
            "read_rule": self.bank.read_rule,
            "tau": self.bank.tau,
            "voronoi_clusters": 0 if self.bank.router is None else self.bank.router.k_clusters,
            "ram_mb": round(self.bank.memory_bytes() / (1024.0 * 1024.0), 3),
        }

    def save(self, path: Union[str, Path]) -> Path:
        """Persist SQLite metadata + ``.npz`` vector bank + embedder state into a directory."""
        dst = Path(path)
        dst.mkdir(parents=True, exist_ok=True)
        self.bank.save(dst / "bank.npz")

        if isinstance(self.embedder, SpectralHashEmbedder):
            np.savez(dst / "embedder.npz", **self.embedder.state_dict())
            emb_meta = {"type": "spectral"}
        else:
            emb_meta = {"type": "custom", "class": type(self.embedder).__name__}
        (dst / "notebook.json").write_text(json.dumps(emb_meta, indent=2), encoding="utf-8")

        db_path = dst / "metadata.db"
        if db_path.exists():
            db_path.unlink()
        disk_conn = sqlite3.connect(str(db_path))
        try:
            self._conn.backup(disk_conn)
        finally:
            disk_conn.close()
        return dst

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        embedder: Optional[Union[str, TextEmbedder]] = None,
    ) -> "ResearchNotebook":
        """Load a persisted :class:`ResearchNotebook` directory with exact state parity."""
        src = Path(path)
        if not src.exists():
            raise FileNotFoundError(f"Notebook directory not found: {src}")

        meta_path = src / "notebook.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {"type": "spectral"}

        if embedder is not None:
            resolved_emb = make_embedder(embedder)
        elif meta.get("type") == "spectral" and (src / "embedder.npz").exists():
            with np.load(src / "embedder.npz", allow_pickle=False) as edata:
                resolved_emb = SpectralHashEmbedder.from_state_dict({k: edata[k] for k in edata.files})
        else:
            resolved_emb = SpectralHashEmbedder()

        bank = ZeroSoftmaxBank.load(src / "bank.npz")
        nb = cls.__new__(cls)
        nb.embedder = resolved_emb
        nb.bank = bank
        nb._conn = sqlite3.connect(":memory:", check_same_thread=False)
        nb._conn.row_factory = sqlite3.Row

        db_path = src / "metadata.db"
        if db_path.exists():
            disk_conn = sqlite3.connect(str(db_path))
            try:
                disk_conn.backup(nb._conn)
            finally:
                disk_conn.close()
        else:
            nb._init_schema()
        return nb


__all__ = ["ConnectionBridge", "NotebookHit", "ResearchNotebook"]
