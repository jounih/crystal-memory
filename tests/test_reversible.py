from itertools import combinations
from random import Random
import pytest
from crystal_memory.reversible import Agent, Journal, Claim, Request

f = Claim.fact


def test_branches_and_reuse(tmp_path):
    path = tmp_path / "local.sqlite"
    with Journal(path) as store:
        first = store.commit(
            0, [f("a", "origin", 1), f("b", "origin", 2)], note="initial"
        )
        left = store.commit(
            first, [f("b", "origin", 3)], withdraw=["b"], note="correction"
        )
        right = store.commit(first, remove=[1], note="other branch")
        assert [e.value for e in store.snapshot(left).rows("origin")] == [1, 3]
        assert [e.value for e in store.snapshot(right).rows("origin")] == [2]
        assert store.snapshot(first).without("b").rows("origin")[0].value == 1
        with pytest.raises(KeyError):
            store.commit(right, remove=[3])
        with pytest.raises(KeyError):
            store.commit(100)
        with pytest.raises(ValueError):
            store.commit(0)
        with pytest.raises(ValueError):
            store.commit(first, [f("ok", "x", 1), Claim("bad", "y", "!")])
        with pytest.raises(TypeError):
            store.commit(first, withdraw="a")
        with pytest.raises(TypeError):
            store.snapshot(left).entries[1] = None
        assert store.snapshot(0).entries == {}
    with Journal(path) as store:
        assert store.history(left) == (
            (0, "empty"),
            (first, "initial"),
            (left, "correction"),
        )
        assert store.snapshot(right).rows("origin")[0].value == 2
        with Journal(path) as second:
            new = second.commit(left, [f("a", "t", 6)])
            assert store.snapshot(new).rows("t")[0].value == 6


def test_dependencies_and_negative_queries():
    agent = Agent()
    agent.step("a")(lambda c: c.latest("a"))
    agent.step("b")(lambda c: c.latest("b"))
    agent.step("pick")(lambda c: c.use("a" if c.latest("select") else "b"))
    agent.step("all")(lambda c: [e.value for e in c.scan("item/")])
    with Journal() as j:
        rev = j.commit(0, [f("s", "a", 4), f("s", "b", 5)])
        old = agent.run(j.snapshot(rev), "pick", "all")
        assert old["pick"].value == 5 and "a" not in old.results
        rev = j.commit(rev, [f("ui", "select", True), f("ui", "item/1", 2)])
        new = agent.run(j.snapshot(rev), "pick", "all")
        assert new["all"].value == [2]
        assert old.delta(new) == {
            "pick": "changed",
            "a": "added",
            "b": "retired",
            "all": "changed",
        }
        rev = j.commit(rev, [f("t", "a", 4)])
        newer = agent.run(j.snapshot(rev), "pick", "all")
        assert newer.reused == ("all",)
        assert new.delta(newer) == {"a": "provenance", "pick": "provenance"}
        assert {e.claim.source for e in newer["pick"].evidence()} == {"ui", "t"}
        v = newer["all"].value
        v.append(10)
        assert newer["all"].value == [2]
        assert not old.delta(
            agent.run(j.snapshot(rev).without("t", "ui"), "pick", "all")
        )


def test_block_then_resume_and_rollback():
    agent = Agent()
    agent.step("tool")(
        lambda c: c.tool("lookup", dict(account=c.latest("customer"), version=1))
    )
    agent.step("answer")(lambda c: c.use("tool") + 1)
    with Journal() as j:
        rev = j.commit(0, [f("user", "customer", "old")])
        need = agent.run(j.snapshot(rev))["answer"]
        assert need.request == Request("lookup", '{"account":"old","version":1}')
        with pytest.raises(LookupError):
            _ = need.value
        with pytest.raises(LookupError):
            agent.audit(j.snapshot(rev), "answer")
        rev = j.commit(rev, [Claim.reply("archive", need.request, 41)])
        view = j.snapshot(rev)
        assert agent.run(view)["answer"].value == 42
        assert agent.run(view.without("user"))["answer"].request.args["account"] is None
        cuts = agent.audit(view, "answer").cuts
        assert len(cuts) == 2 and all(not v.ready for v in cuts.values())
        assert agent.run(view)["answer"].value == 42


def test_audit_needs_dynamic_reads():
    agent = Agent()
    agent.step("vote")(lambda c: c.latest("claim", False))
    with Journal() as j:
        r = j.commit(
            0,
            [f("old", "claim", True), f("new", "claim", True)]
            + [f(str(i), "misc", i) for i in range(100)],
        )
        view = j.snapshot(r)
        audit = agent.audit(view, "vote")
        assert list(audit.cuts) == [frozenset(("old", "new"))] and audit.examined == 3
        assert not agent.audit(view, "vote", editable=["new"]).cuts
        with pytest.raises(OverflowError):
            agent.audit(view, "vote", limit=1)


def test_random_history_and_full_enumeration():
    rng = Random(911)
    agent = Agent()
    agent.step("all")(lambda c: sum(e.value for e in c.rows("score")) % 3)
    agent.step("recent")(lambda c: c.latest("priority", 1))
    agent.step("vote")(
        lambda c: c.use("recent") if c.latest("select", False) else c.use("all")
    )
    agent.step("result")(lambda c: (c.use("vote") + len(c.scan("detail/"))) % 5)
    names = list("abcdef")
    with Journal() as j:
        for _ in range(35):
            events = [
                (
                    rng.choice(names),
                    rng.choice(["score", "select", "priority", "detail/a", "detail/b"]),
                    rng.randrange(5),
                )
                for _ in range(24)
            ]
            r = j.commit(0, [f(*e) for e in events])
            base = j.snapshot(r)

            def truth(drop):
                saved = [(k, v) for s, k, v in events if s not in drop]
                d = dict(saved)
                vote = (
                    d.get("priority", 1)
                    if d.get("select")
                    else sum(v for k, v in saved if k == "score") % 3
                )
                return (vote + sum(k.startswith("detail/") for k, v in saved)) % 5

            changed = set()
            for n in range(4):
                for s in combinations(names, n):
                    view = base.without(*s)
                    run = agent.run(view, "result")
                    assert run["result"].value == truth(s)
                    assert not run.delta(agent.run(view, "result", fresh=True))
                    if truth(s) != truth(()) and not any(c <= set(s) for c in changed):
                        changed.add(frozenset(s))
            assert set(agent.audit(base, "result", depth=3).cuts) == changed


def test_reject_bad_values_and_cycle():
    with pytest.raises(ValueError):
        f("x", "y", float("nan"))
    with pytest.raises(TypeError):
        f("x", "y", {0: "bad"})
    a = Agent()
    a.step("A")(lambda c: c.use("B"))
    a.step("B")(lambda c: c.use("A"))
    with Journal() as j, pytest.raises(ValueError, match="cycle"):
        a.run(j.snapshot(0))


def test_real_notebook_cli(tmp_path, capsys):
    from crystal_memory.recall import main
    import json

    def run(*args):
        main([str(tmp_path / "notes.db"), *args])
        return json.loads(capsys.readouterr().out)

    one = run("0", "put", "original", "handoff", "The parcel destination is Paris")[
        "revision"
    ]
    two = run(
        str(one), "put", "revision", "handoff", "The parcel destination is Berlin"
    )["revision"]
    ans = run(str(two), "ask", "parcel destination", "--audit", "2", "--why")
    assert "Berlin" in ans["answer"]["text"]
    assert (
        len(ans["minimal_changes"]) == 1
        and "Paris" in ans["minimal_changes"][0]["answer"]["text"]
    )
    three = run(str(two), "withdraw", "revision")["revision"]
    assert (
        run(str(three), "ask", "parcel destination")["answer"]
        == run(str(two), "ask", "parcel destination", "--without", "revision")["answer"]
    )
    assert len(run(str(three), "history")["history"]) == 4
