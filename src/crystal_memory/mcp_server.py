"""Minimal zero-dependency stdio JSON-RPC 2.0 MCP server for ``crystal-memory``.

Exposes 5 compact tools over the Model Context Protocol (MCP):
  - ``memory_search``: Zero-softmax semantic search (returns explicit ``silent: true`` on no match)
  - ``memory_remember``: 1-shot live add or in-place overwrite with signed valence & pinning
  - ``memory_connect``: Multi-hop associative bridge discovery between two topics
  - ``memory_pin``: Protect/unprotect an entry against Bayesian eviction
  - ``memory_stats``: Bank size, Voronoi clusters, and RAM usage
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

from .notebook import ResearchNotebook

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "crystal-memory-mcp", "version": "0.1.0"}

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "memory_search",
        "description": "Zero-softmax semantic search over persistent memory; stays explicitly silent when nothing matches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural-language search query."},
                "top_k": {"type": "integer", "default": 5, "description": "Maximum results to return."},
                "hops": {"type": "integer", "default": 1, "description": "Associative recall hops (1 or 2)."},
                "valence": {"type": "number", "description": "Optional signed valence bias in [-1, +1]."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_remember",
        "description": "Add a new memory or 1-shot overwrite an existing doc_id with signed valence and optional pin.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Fact, note, or insight to remember."},
                "title": {"type": "string", "default": "", "description": "Short title."},
                "doc_id": {"type": "string", "description": "Optional logical ID; existing IDs are overwritten in-place."},
                "valence": {"type": "number", "default": 0.0, "description": "Signed valence: +1 verified, 0 neutral, -1 warning/falsified."},
                "pinned": {"type": "boolean", "default": False, "description": "Pin against Bayesian eviction."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memory_connect",
        "description": "Find multi-hop associative bridge notes connecting two distant topics.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic_a": {"type": "string", "description": "First topic."},
                "topic_b": {"type": "string", "description": "Second topic."},
                "top_k": {"type": "integer", "default": 3, "description": "Anchors per topic."},
            },
            "required": ["topic_a", "topic_b"],
        },
    },
    {
        "name": "memory_pin",
        "description": "Pin or unpin a memory entry to protect it from Bayesian eviction.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Target memory doc_id."},
                "pinned": {"type": "boolean", "default": True, "description": "Pin state."},
            },
            "required": ["doc_id"],
        },
    },
    {
        "name": "memory_stats",
        "description": "Return capacity, Voronoi cluster count, pinned count, and RAM usage.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class CrystalMemoryMCPServer:
    """In-process JSON-RPC 2.0 MCP handler backed by a :class:`ResearchNotebook`."""

    def __init__(self, db_dir: Path) -> None:
        self.db_dir = Path(db_dir)
        if (self.db_dir / "bank.npz").exists():
            self.notebook = ResearchNotebook.load(self.db_dir)
        else:
            self.notebook = ResearchNotebook()

    def close(self) -> None:
        self.notebook.close()

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if name == "memory_search":
            hits = self.notebook.search(
                str(arguments["query"]),
                top_k=int(arguments.get("top_k", 5)),
                hops=int(arguments.get("hops", 1)),
                valence=None if arguments.get("valence") is None else float(arguments["valence"]),
            )
            return {
                "silent": len(hits) == 0,
                "hits": [
                    {
                        "doc_id": h.doc_id,
                        "title": h.title,
                        "text": h.text,
                        "score": round(h.score, 4),
                        "valence": h.valence,
                        "pinned": h.pinned,
                        "hop": h.hop,
                    }
                    for h in hits
                ],
            }

        if name == "memory_remember":
            did = self.notebook.add(
                str(arguments["text"]),
                title=str(arguments.get("title", "")),
                doc_id=arguments.get("doc_id"),
                valence=float(arguments.get("valence", 0.0)),
                pinned=bool(arguments.get("pinned", False)),
            )
            self.notebook.save(self.db_dir)
            return {"stored": True, "doc_id": did, "entries": len(self.notebook)}

        if name == "memory_connect":
            conn = self.notebook.connect(
                str(arguments["topic_a"]),
                str(arguments["topic_b"]),
                top_k=int(arguments.get("top_k", 3)),
            )
            return {
                "topic_a": conn.topic_a,
                "topic_b": conn.topic_b,
                "anchors_a": [{"doc_id": h.doc_id, "title": h.title, "score": round(h.score, 4)} for h in conn.anchors_a],
                "anchors_b": [{"doc_id": h.doc_id, "title": h.title, "score": round(h.score, 4)} for h in conn.anchors_b],
                "bridges": [
                    {"doc_id": h.doc_id, "title": h.title, "score": round(h.score, 4), "text": h.text}
                    for h in conn.bridges
                ],
            }

        if name == "memory_pin":
            doc_id = str(arguments["doc_id"])
            pinned = bool(arguments.get("pinned", True))
            self.notebook.pin(doc_id, pinned=pinned)
            self.notebook.save(self.db_dir)
            return {"doc_id": doc_id, "pinned": pinned}

        if name == "memory_stats":
            return self.notebook.stats()

        raise ValueError(f"Unknown MCP tool: {name}")

    def handle_request(self, msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 request dict and return a response dict (or None for notifications)."""
        req_id = msg.get("id")
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            return None

        try:
            if method == "initialize":
                result: Dict[str, Any] = {
                    "protocolVersion": PROTOCOL_VERSION,
                    "serverInfo": SERVER_INFO,
                    "capabilities": {"tools": {}},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": TOOL_SCHEMAS}
            elif method == "tools/call":
                tool_name = str(params.get("name", ""))
                tool_args = params.get("arguments") or {}
                payload = self._call_tool(tool_name, tool_args)
                result = {"content": [{"type": "text", "text": json.dumps(payload)}]}
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": str(exc)},
            }

    def serve_stdio(self) -> None:  # pragma: no cover
        """Serve newline-delimited JSON-RPC 2.0 messages over stdin/stdout."""
        for line in sys.stdin:
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue
            resp = self.handle_request(msg)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def main(argv: Optional[Sequence[str]] = None) -> int:  # pragma: no cover
    parser = argparse.ArgumentParser(prog="crystal-memory-mcp", description="Minimal stdio MCP server for crystal-memory.")
    parser.add_argument("--db", default=".crystal_memory_db", help="Directory for persistent notebook storage.")
    args = parser.parse_args(list(argv) if argv is not None else None)
    server = CrystalMemoryMCPServer(Path(args.db))
    try:
        server.serve_stdio()
    finally:
        server.close()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
