"""Persistent, branchable evidence and demand-driven replay of pure Python steps.

The journal records facts and externally observed tool responses. A counterfactual
never calls a tool. It returns a request when its input has not been observed.
The cache is a local optimization, disposable on restart.
"""

from __future__ import annotations

from dataclasses import dataclass
from collections import deque
import json
import sqlite3
from types import MappingProxyType
from typing import Any, Callable


def _text(x):
    if not isinstance(x, str) or not x:
        raise ValueError("Expected a nonempty string")
    return x


def _encode(x):
    """Canonical JSON, never pickle or deserialize executable objects."""

    def valid(a):
        if type(a) is dict:
            return all(type(k) is str and valid(v) for k, v in a.items())
        if type(a) is list:
            return all(valid(v) for v in a)
        return type(a) in (str, bool, int, float, type(None))

    if not valid(x):
        raise TypeError("Use JSON values with string keys")
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class Claim:
    source: str
    key: str
    payload: str
    kind: str = "fact"

    @classmethod
    def fact(cls, source, key, value):
        return cls(_text(source), _text(key), _encode(value))

    @classmethod
    def reply(cls, source, request, value):
        if not isinstance(request, Request):
            raise TypeError("Supply the recorded request")
        return cls(_text(source), request.key, _encode(value), "tool")

    @property
    def value(self):
        return json.loads(self.payload)


@dataclass(frozen=True)
class Entry:
    id: int
    claim: Claim

    @property
    def value(self):
        return self.claim.value


@dataclass(frozen=True)
class Request:
    name: str
    payload: str

    @classmethod
    def from_args(cls, name, args):
        return cls(_text(name), _encode(args))

    @property
    def key(self):
        return _encode([self.name, self.args])

    @property
    def args(self):
        return json.loads(self.payload)


@dataclass(frozen=True, eq=False, init=False)
class Snapshot:
    """One immutable active set. IDs are stable across all descendant revisions."""

    def __init__(self, revision, entries):
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "entries", MappingProxyType(dict(entries)))
        buckets = {}
        for entry in self.entries.values():
            c = entry.claim
            buckets.setdefault((c.kind, c.key), []).append(entry)
        object.__setattr__(
            self, "_index", MappingProxyType({k: tuple(v) for k, v in buckets.items()})
        )

    def rows(self, key):
        return self._index.get(("fact", _text(key)), ())

    def without(self, *sources, ids=()):
        """A read-only what-if. Remove all old entries from these sources."""
        skipped = set(ids)
        if (
            any(type(i) is not int for i in skipped)
            or not skipped <= self.entries.keys()
        ):
            raise KeyError("Unknown entry")
        return Snapshot(
            self.revision,
            (
                (i, e)
                for i, e in self.entries.items()
                if e.claim.source not in sources and i not in skipped
            ),
        )

    def _read(self, kind, key):
        if kind == "scan":
            return tuple(
                e
                for e in self.entries.values()
                if e.claim.kind == "fact" and e.claim.key.startswith(key)
            )
        if kind == "all":
            return self.rows(key)
        if kind == "last":
            return self.rows(key)[-1:]
        if kind == "tool":
            return self._index.get(("tool", key), ())[-1:]
        raise ValueError("Unknown read")


class _Excluding:
    """Filter just the requested rows for many cheap hypothetical queries."""

    def __init__(self, view, excluded):
        self._base = view
        self._excluded = excluded

    def _read(self, kind, key):
        if kind in ("last", "tool"):
            rows = self._base._index.get(
                ("fact" if kind == "last" else "tool", key), ()
            )
            for e in reversed(rows):
                if e.claim.source not in self._excluded:
                    return (e,)
            return ()
        return tuple(
            e
            for e in self._base._read(kind, key)
            if e.claim.source not in self._excluded
        )


class Journal:
    """Append-only revision tree. Every write names its parent, even across processes.

    The database contains plaintext and is trusted. A withdrawal is logical.
    To undo an edit, start again at its parent, preserving both descendants.
    """

    def __init__(self, path=":memory:"):
        self._db = sqlite3.connect(path, timeout=10)
        self._db.executescript("""
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS revisions(
          id INTEGER PRIMARY KEY, parent INTEGER REFERENCES revisions(id), note TEXT NOT NULL);
        INSERT OR IGNORE INTO revisions VALUES(0,NULL,'empty');
        CREATE TABLE IF NOT EXISTS claims(
          id INTEGER PRIMARY KEY, rev INTEGER NOT NULL REFERENCES revisions(id),
          source TEXT NOT NULL,key TEXT NOT NULL,payload TEXT NOT NULL,kind TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS claims_by_revision ON claims(rev);
        CREATE TABLE IF NOT EXISTS removals(
          rev INTEGER NOT NULL REFERENCES revisions(id), item INTEGER NOT NULL REFERENCES claims(id),
          PRIMARY KEY(rev,item));
        """)
        self._last = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self._db.close()

    def history(self, revision):
        if type(revision) is not int:
            raise TypeError("Expected a revision number")
        rows = self._db.execute(
            """WITH RECURSIVE chain(id,parent,note) AS (
          SELECT id,parent,note FROM revisions WHERE id=?
          UNION ALL SELECT r.id,r.parent,r.note FROM revisions r JOIN chain c ON r.id=c.parent)
          SELECT id,note FROM chain ORDER BY id""",
            (revision,),
        ).fetchall()
        if not rows:
            raise KeyError(revision)
        return tuple(rows)

    def snapshot(self, revision):
        if type(revision) is not int:
            raise TypeError("Expected a revision number")
        if self._last and self._last.revision == revision:
            return self._last
        if (
            self._db.execute(
                "SELECT 1 FROM revisions WHERE id=?", (revision,)
            ).fetchone()
            is None
        ):
            raise KeyError(revision)
        rows = self._db.execute(
            """WITH RECURSIVE chain(id) AS (
          SELECT ? UNION ALL SELECT r.parent FROM revisions r JOIN chain c ON r.id=c.id
          WHERE r.parent IS NOT NULL)
          SELECT i.id,i.source,i.key,i.payload,i.kind FROM claims i JOIN chain c ON c.id=i.rev
          WHERE i.id NOT IN (SELECT m.item FROM removals m JOIN chain t ON t.id=m.rev)
          ORDER BY i.id""",
            (revision,),
        )
        self._last = Snapshot(revision, ((i, Entry(i, Claim(*v))) for i, *v in rows))
        return self._last

    def commit(self, parent, claims=(), *, withdraw=(), remove=(), note=""):
        """Atomic correction. Remove old events before adding new observations."""
        original = self.snapshot(parent)
        if not isinstance(note, str):
            raise TypeError("Expected text note")
        if isinstance(withdraw, str):
            raise TypeError("Use a list of sources")
        sources = {_text(s) for s in withdraw}
        ids = set(remove)
        if any(type(i) is not int for i in ids) or not ids <= original.entries.keys():
            raise KeyError("Entry is not active on this branch")
        ids.update(i for i, e in original.entries.items() if e.claim.source in sources)
        claims = tuple(claims)
        for c in claims:
            if not isinstance(c, Claim) or c.kind not in ("fact", "tool"):
                raise TypeError("Use Claim.fact or Claim.reply")
            _text(c.key)
            _text(c.source)
            if _encode(c.value) != c.payload:
                raise ValueError("Noncanonical claim")
        if not claims and not ids:
            raise ValueError("Empty change")
        with self._db as db:
            rev = db.execute(
                "INSERT INTO revisions(parent,note) VALUES(?,?)", (parent, note)
            ).lastrowid
            db.executemany("INSERT INTO removals VALUES(?,?)", ((rev, i) for i in ids))
            db.executemany(
                "INSERT INTO claims(rev,source,key,payload,kind) VALUES(?,?,?,?,?)",
                ((rev, c.source, c.key, c.payload, c.kind) for c in claims),
            )
        self._last = None
        return rev


@dataclass(frozen=True)
class _Read:
    kind: str
    key: str
    answer: Any


@dataclass(frozen=True, eq=False)
class Result:
    """Identity comparisons propagate a changed provenance even for equal outputs."""

    payload: str | None
    request: Request | None
    reads: tuple[_Read, ...]

    @property
    def ready(self):
        return self.request is None

    @property
    def value(self):
        if not self.ready:
            raise LookupError("Unrecorded observation", self.request)
        return json.loads(self.payload)

    def evidence(self):
        """All entries actually read, including retrieval candidates and replies."""
        seen = set()
        todo = [self]
        rows = {}
        while todo:
            result = todo.pop()
            if result in seen:
                continue
            seen.add(result)
            for r in result.reads:
                if r.kind == "step":
                    todo.append(r.answer)
                else:
                    rows.update((e.id, e) for e in r.answer)
        return tuple(rows[i] for i in sorted(rows))

    def explain(self):
        """Show the read graph, including absences, without disclosing raw text."""
        out = {}

        def walk(name, result):
            if name in out:
                return
            out[name] = []
            for r in result.reads:
                if r.kind == "step":
                    out[name].append({"step": r.key})
                    walk(r.key, r.answer)
                else:
                    out[name].append(
                        {
                            "read": r.kind,
                            "query": r.key,
                            "entries": [[e.id, e.claim.source] for e in r.answer],
                        }
                    )

        walk(None, self)
        return out


class _Missing(BaseException):
    def __init__(self, request):
        self.request = request


class Context:
    def __init__(self, view, visit):
        self._view = view
        self._visit = visit
        self._reads = []

    def _get(self, kind, key):
        answer = self._visit(key) if kind == "step" else self._view._read(kind, key)
        self._reads.append(_Read(kind, key, answer))
        return answer

    def rows(self, key):
        return self._get("all", _text(key))

    def latest(self, key, default=None):
        entries = self._get("last", _text(key))
        return entries[-1].value if entries else default

    def scan(self, prefix=""):
        if not isinstance(prefix, str):
            raise TypeError("Use a string prefix")
        return self._get("scan", prefix)

    def use(self, name):
        result = self._get("step", _text(name))
        if not result.ready:
            raise _Missing(result.request)
        return result.value

    def tool(self, name, args):
        """Lookup only. Include model version, observation time and all inputs in args."""
        req = Request.from_args(name, args)
        rows = self._get("tool", req.key)
        if not rows:
            raise _Missing(req)
        return rows[-1].value


@dataclass(frozen=True)
class Run:
    results: dict
    evaluated: tuple
    reused: tuple

    def __getitem__(self, key):
        return self.results[key]

    def delta(self, other):
        """Return outcome changes, provenance-only changes and branch departures."""
        changes = {}
        for k in sorted(self.results.keys() | other.results.keys()):
            a, b = self.results.get(k), other.results.get(k)
            if a is None:
                changes[k] = "added"
            elif b is None:
                changes[k] = "retired"
            elif (a.payload, a.request) != (b.payload, b.request):
                changes[k] = "changed"
            elif a.explain() != b.explain():
                changes[k] = "provenance"
        return changes


class Agent:
    """Declare a graph of pure functions. A run requests only its target ancestors.

    Use a fresh Agent when step code, model weights or static configuration change.
    One instance is for one sequential caller. Do not put side effects in a step.
    """

    def __init__(self):
        self._steps = {}
        self._cache = {}

    def step(self, name):
        def register(fn: Callable):
            if _text(name) in self._steps:
                raise ValueError("Duplicate step")
            self._steps[name] = fn
            return fn

        return register

    def clear(self):
        self._cache.clear()

    def run(self, view, *targets, fresh=False):
        if not isinstance(view, (Snapshot, _Excluding)):
            raise TypeError("Expected Snapshot")
        pending = set()
        complete = {}
        evaluated = []
        reused = []

        def visit(key):
            if key in complete:
                return complete[key]
            if key in pending:
                raise ValueError("Dependency cycle at " + key)
            pending.add(key)
            old = None if fresh else self._cache.get(key)

            def valid(read):
                if read.kind == "step":
                    return visit(read.key) is read.answer
                return view._read(read.kind, read.key) == read.answer

            if old is not None and all(valid(r) for r in old.reads):
                answer = old
                reused.append(key)
            else:
                ctx = Context(view, visit)
                try:
                    output = _encode(self._steps[key](ctx))
                    need = None
                except _Missing as missing:
                    need = missing.request
                    output = None
                answer = Result(output, need, tuple(ctx._reads))
                evaluated.append(key)
            pending.remove(key)
            complete[key] = answer
            return answer

        for name in targets or self._steps:
            visit(name)
        if not fresh:
            self._cache.update(complete)
        return Run(complete, tuple(evaluated), tuple(reused))

    def audit(self, view, target, *, depth=2, editable=None, limit=10000):
        """All inclusion-minimal source sets through depth that change or block target.

        Each additional removal capable of changing a deterministic trace must
        intersect its current evidence. Re-evaluate on each branch to allow for
        earlier reports becoming visible. Never return an incomplete certificate.
        """
        if not isinstance(view, Snapshot):
            raise TypeError("Expected a base snapshot")
        if type(depth) is not int or depth < 0 or type(limit) is not int or limit < 1:
            raise ValueError("Use nonnegative depth and positive search limit")
        if isinstance(editable, str):
            raise TypeError("Use a collection of source names")
        allowed = None if editable is None else {_text(s) for s in editable}
        root = self.run(view, target)[target]
        if not root.ready:
            raise LookupError("Cannot audit a pending decision", root.request)
        seen = {frozenset()}
        todo = deque(seen)
        cuts = {}
        visits = 0
        while todo:
            gone = todo.popleft()
            if any(c <= gone for c in cuts):
                continue
            visits += 1
            if visits > limit:
                raise OverflowError("Source audit budget exceeded")
            result = self.run(_Excluding(view, gone), target)[target] if gone else root
            if not result.ready or result.payload != root.payload:
                cuts[gone] = result
                continue
            if len(gone) == depth:
                continue
            candidates = {e.claim.source for e in result.evidence()}
            if allowed is not None:
                candidates.intersection_update(allowed)
            for source in sorted(candidates):
                more = gone | {source}
                if more not in seen:
                    if len(seen) > limit * 4:
                        raise OverflowError("Source audit frontier exceeded")
                    seen.add(more)
                    todo.append(more)
        return Audit(root, cuts, visits)


@dataclass(frozen=True)
class Audit:
    original: Result
    cuts: dict
    examined: int
