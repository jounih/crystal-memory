# A notebook that can change its mind

Keep a journal of input facts. Compute conclusions with ordinary deterministic Python functions. When a fact changes, read the changed evidence again and re-evaluate the affected steps. An older fact can become current. A different branch can start asking questions. A missing observation blocks the answer until a result is supplied.

## Try it from a shell

Inside this package, run the commands below with Python 3.10 or later and NumPy. Each edit starts a new revision from an explicit parent. Revision zero is empty. The example uses a fresh database.

```sh
export PYTHONPATH="$PWD/src"
db="$(mktemp -d)/memory.db"
python3 -m crystal_memory.recall "$db" 0 put order destination 'Send the parcel to Paris'
python3 -m crystal_memory.recall "$db" 1 put forwarded destination 'Send the parcel to Berlin'
python3 -m crystal_memory.recall "$db" 2 ask 'Send the parcel' --why --audit 2
python3 -m crystal_memory.recall "$db" 2 ask 'Send the parcel' --without forwarded
python3 -m crystal_memory.recall "$db" 2 withdraw forwarded
python3 -m crystal_memory.recall "$db" 3 history
```

The second revision answers Berlin and the third answers Paris. The second is still available. The notebook keeps the most recent surviving note with each name and refits the local spectral hash reader over those notes. A result is a cited match. It is not a guarantee of semantic relevance. The threshold of 0.1 is an illustrative setting.

## Write your own agent

```python
from crystal_memory.reversible import Agent, Claim, Journal

agent = Agent()

@agent.step("eligible")
def eligible(c):
    return c.latest("approved", False) and not c.latest("suspended", False)

@agent.step("price")
def price(c):
    if not c.use("eligible"):
        return None
    return c.tool("catalogue", {"sku": c.latest("sku"), "revision": "winter"})

with Journal() as j:
    revision = j.commit(0, [
        Claim.fact("original", "approved", True),
        Claim.fact("review", "approved", True),
        Claim.fact("order", "sku", "lamp"),
    ])
    view = j.snapshot(revision)
    request = agent.run(view, "price")["price"].request
    assert request.args["sku"] == "lamp"
    observed = j.commit(revision, [Claim.reply("catalogue", request, 25)])
    assert agent.run(j.snapshot(observed), "price")["price"].value == 25
    audit = agent.audit(view, "eligible", depth=2)
    assert set(audit.cuts) == {frozenset({"original", "review"})}
```

* `Journal(path)` is a local SQLite file. Without a path it is in memory. A commit can supply observations, withdraw entire named sources and remove individual active entry IDs atomically. New entries in that commit count normally. Use a prior revision to create another branch. Keep the returned revision ID.
* `Snapshot.without(*sources, ids=())` makes a temporary filtered view. It cannot change the stored branch. A withdrawal affects old claims, including tool replies, from any listed source. It does not blacklist future reports.
* `Context.rows(key)` returns every matching entry in journal order. `latest` returns the newest surviving value. `scan(prefix)` returns matching fact entries across keys. An empty answer is tracked. `use(step)` records a dependency and returns its result. Cycles fail explicitly.
* `tool(name, args)` reads a recorded observation with an exact name and canonical JSON arguments. Include every relevant input, context, model revision, time and sampling choice. If a matching reply is absent, the pending request propagates to the caller. A separate observer can collect a new answer when appropriate. Never issue external actions from a step.
* `Result.evidence()` lists all input entries read on this computation, including candidates a ranking function rejected. `explain()` shows queries, absences, dependencies and sources. It can contain sensitive arguments. `Run.delta(newer)` reports changed results, changed evidence and branch transitions. `fresh=True` bypasses the in-memory computation cache.
* `audit(view, target, depth=d, editable=names)` finds all inclusion-minimal sets through size d that change a ready result or make it pending. Without an editable list all sources are eligible. A pending result means more evidence is needed. This is different from an opposing answer. Removing more sources can reverse a change. Supersets of a cut cannot themselves be minimal, so they are pruned. Exceeding the search or frontier limit raises instead of returning an incomplete certificate.

## Operational contract

Declare inputs as facts, observed tool replies or fixed program configuration. Use JSON-compatible values. Steps must terminate, have no side effects and depend only on declared reads. Put time, randomness, model state and mutable files behind recorded inputs. Use a new agent or clear the cache when the code or fixed settings change. A step can compute on arbitrary Python data internally. Return a JSON value. Preserve evidence ownership when building derived results by calling other steps, rather than re-entering their conclusions as independent facts.

The engine validates prior reads in order and reuses a result only when all still match. A changed child invalidates its consumer even when its returned value stayed equal. Reads of an entire collection can be expensive and cause broad invalidation. Cold restart loads a snapshot and reruns pure steps using saved observations. The SQLite file stores original inputs and removals, not executable functions or the in-memory cache. Preserve the matching application version for historical replay.

Use a trusted local database and a separate agent per sequential caller. The log is plaintext, grows with recorded evidence and deliberately keeps history. This is logical withdrawal. It cannot provide physical data erasure, edit trained weights, infer observations that never happened or reverse actions already taken. Effects belong in a separate ledger. When a revised proposal conflicts with a completed action, flag it for review.
