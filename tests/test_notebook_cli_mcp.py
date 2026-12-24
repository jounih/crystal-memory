"""Tests for ResearchNotebook, CLI subcommands, and minimal MCP JSON-RPC server."""

from __future__ import annotations

import json
from pathlib import Path

from crystal_memory import ResearchNotebook
from crystal_memory.cli import main as cli_main
from crystal_memory.mcp_server import CrystalMemoryMCPServer


def test_research_notebook_folder_search_connect_overwrite_and_persistence(tmp_path: Path):
    docs_dir = tmp_path / "notes"
    docs_dir.mkdir()
    (docs_dir / "zero_softmax.md").write_text(
        "# Zero-Softmax Lateral Inhibition\n"
        "k-WTA lateral inhibition subtracts the runner-up noise ceiling so unrelated queries remain silent.\n",
        encoding="utf-8",
    )
    (docs_dir / "voronoi_bridge.md").write_text(
        "# Balanced Voronoi Routing\n"
        "Balanced Voronoi clustering speeds up k-WTA lateral inhibition and connects directly to asynchronous CPU threads.\n",
        encoding="utf-8",
    )
    (docs_dir / "async_threads.md").write_text(
        "# Asynchronous CPU Threads\n"
        "Double-buffered asynchronous CPU threads hide memory lookup latency behind main compute steps.\n",
        encoding="utf-8",
    )

    nb = ResearchNotebook()
    counts = nb.index_folder(docs_dir)
    assert counts["files"] == 3
    assert counts["chunks"] == 3

    # Semantic search hits the exact relevant note
    hits = nb.search("lateral inhibition runner-up silence", top_k=2)
    assert len(hits) >= 1
    assert "zero_softmax" in hits[0].doc_id

    # Explicit silence on totally unrelated query
    silent_hits = nb.search("quantum crochet recipe for marsupials", top_k=2)
    assert silent_hits == []

    # Multi-hop connect finds the bridge note linking zero-softmax and async threads
    conn = nb.connect("k-WTA lateral inhibition", "asynchronous CPU threads")
    bridge_ids = [h.doc_id for h in conn.bridges]
    assert any("voronoi_bridge" in bid for bid in bridge_ids)

    # Live 1-shot add, overwrite, pin, evict
    did = nb.add("Initial draft of learning rate schedule: 1e-3.", title="LR Policy", doc_id="lr-policy", valence=0.5)
    assert did == "lr-policy"
    nb.overwrite("lr-policy", "Updated cosine learning rate schedule: 3e-4.", valence=1.0, pinned=True)
    hits_lr = nb.search("cosine learning rate schedule 3e-4", top_k=2)
    assert any(h.doc_id == "lr-policy" and "3e-4" in h.text and h.pinned for h in hits_lr)

    # Save & reload roundtrip
    save_dir = tmp_path / "saved_nb"
    nb.save(save_dir)
    reloaded = ResearchNotebook.load(save_dir)
    assert len(reloaded) == len(nb)
    hits_rel = reloaded.search("cosine learning rate schedule 3e-4", top_k=2)
    assert any(h.doc_id == "lr-policy" for h in hits_rel)

    assert reloaded.evict("lr-policy") is True
    assert reloaded.evict("lr-policy") is False
    reloaded.close()
    nb.close()


def test_cli_end_to_end(tmp_path: Path, capsys):
    rc_demo = cli_main(["demo", "--json"])
    assert rc_demo == 0
    demo_data = json.loads(capsys.readouterr().out)
    assert demo_data["rules"]["kwta"]["far_count"] == 0
    assert demo_data["rules"]["softmax"]["far_count"] > 0
    assert demo_data["async_overlap"]["max_parity_diff"] == 0.0

    notes_dir = tmp_path / "corpus"
    notes_dir.mkdir()
    (notes_dir / "a.md").write_text("# Memory\nVoronoi routing accelerates associative lookup.\n", encoding="utf-8")
    (notes_dir / "b.md").write_text("# Async\nVoronoi routing runs on a background thread.\n", encoding="utf-8")
    db_dir = tmp_path / "cli_db"

    assert cli_main(["index", str(notes_dir), "--db", str(db_dir)]) == 0
    capsys.readouterr()

    assert cli_main(["add", "Pinned safety rule: never drop pinned slots.", "--db", str(db_dir), "--id", "safety", "--pin"]) == 0
    capsys.readouterr()

    assert cli_main(["search", "pinned safety rule", "--db", str(db_dir), "--json"]) == 0
    search_out = json.loads(capsys.readouterr().out)
    assert search_out["silent"] is False
    assert any(h["doc_id"] == "safety" for h in search_out["hits"])

    assert cli_main(["connect", "associative lookup", "background thread", "--db", str(db_dir), "--json"]) == 0
    conn_out = json.loads(capsys.readouterr().out)
    assert "bridges" in conn_out

    assert cli_main(["stats", "--db", str(db_dir), "--json"]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["entries"] == 3
    assert stats_out["pinned"] == 1


def test_mcp_server_jsonrpc_protocol(tmp_path: Path):
    server = CrystalMemoryMCPServer(tmp_path / "mcp_db")
    try:
        init = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert init is not None and "result" in init
        assert init["result"]["serverInfo"]["name"] == "crystal-memory-mcp"

        assert server.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

        tools = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert tools is not None
        names = [t["name"] for t in tools["result"]["tools"]]
        assert set(names) == {"memory_search", "memory_remember", "memory_connect", "memory_pin", "memory_stats"}

        # Remember 2 notes
        r1 = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "memory_remember",
                    "arguments": {
                        "doc_id": "mcp-1",
                        "title": "Zero-Softmax",
                        "text": "k-WTA lateral inhibition yields zero false alarms under distractors.",
                        "valence": 1.0,
                    },
                },
            }
        )
        assert r1 is not None and json.loads(r1["result"]["content"][0]["text"])["stored"] is True

        # Search matching + silent non-matching
        s_hit = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "memory_search", "arguments": {"query": "lateral inhibition false alarms"}},
            }
        )
        assert s_hit is not None
        hit_payload = json.loads(s_hit["result"]["content"][0]["text"])
        assert hit_payload["silent"] is False
        assert hit_payload["hits"][0]["doc_id"] == "mcp-1"

        s_miss = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "memory_search", "arguments": {"query": "banana smoothie blender"}},
            }
        )
        assert s_miss is not None
        assert json.loads(s_miss["result"]["content"][0]["text"])["silent"] is True

        # Pin & stats
        p_resp = server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "memory_pin", "arguments": {"doc_id": "mcp-1", "pinned": True}},
            }
        )
        assert p_resp is not None and json.loads(p_resp["result"]["content"][0]["text"])["pinned"] is True

        st_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "memory_stats", "arguments": {}}}
        )
        assert st_resp is not None and json.loads(st_resp["result"]["content"][0]["text"])["pinned"] == 1
    finally:
        server.close()
