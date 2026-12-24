"""A local branchable notebook. No generator, service, or network access."""

import argparse
import json
from pathlib import Path

from .embedder import SpectralHashEmbedder
from .reversible import Agent, Claim, Journal


def reader(query):
    """Pick a cited note from the current branch. Rerank if any active note changes."""
    agent = Agent()

    @agent.step("candidates")
    def notes(c):
        latest = {e.claim.key: e for e in c.scan("note/")}
        return [
            {
                "id": e.id,
                "source": e.claim.source,
                "name": e.claim.key[5:],
                "text": e.value,
            }
            for e in latest.values()
        ]

    @agent.step("answer")
    def rank(c):
        rows = c.use("candidates")
        if not rows:
            return None
        passages = [r["text"] for r in rows]
        encoder = SpectralHashEmbedder(dim=1024).fit(passages)
        vectors = encoder.encode(passages + [query])
        scores = vectors[:-1] @ vectors[-1]
        best = int(scores.argmax())
        if scores[best] < 0.1:
            return None
        return rows[best]

    return agent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("db", type=Path)
    p.add_argument(
        "revision", type=int, help="Exact parent or query revision. Start at 0."
    )
    subs = p.add_subparsers(dest="command", required=True)
    put = subs.add_parser("put")
    put.add_argument("source")
    put.add_argument("name")
    put.add_argument("text")
    drop = subs.add_parser("withdraw")
    drop.add_argument("sources", nargs="+")
    ask = subs.add_parser("ask")
    ask.add_argument("query")
    ask.add_argument("--without", action="append", default=[])
    ask.add_argument("--audit", type=int, default=0)
    ask.add_argument("--why", action="store_true")
    subs.add_parser("history")
    a = p.parse_args(argv)
    with Journal(a.db) as j:
        if a.command == "put":
            rev = j.commit(
                a.revision,
                [Claim.fact(a.source, "note/" + a.name, a.text)],
                note="put " + a.name,
            )
            output = {"revision": rev}
        elif a.command == "withdraw":
            rev = j.commit(
                a.revision, withdraw=a.sources, note="withdraw " + ", ".join(a.sources)
            )
            output = {"revision": rev}
        elif a.command == "history":
            output = {"history": j.history(a.revision)}
        else:
            view = j.snapshot(a.revision).without(*a.without)
            agent = reader(a.query)
            r = agent.run(view, "answer")["answer"]
            output = {"answer": r.value}
            if a.why:
                output["reads"] = r.explain()
            if a.audit:
                audit = agent.audit(view, "answer", depth=a.audit)
                output["views"] = audit.examined
                output["minimal_changes"] = [
                    dict(withdraw=sorted(c), answer=v.value)
                    for c, v in audit.cuts.items()
                ]
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
