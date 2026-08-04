# Point-in-time correctness guardrail

A small, real prototype: catch training data built from **future** feature values —
the leak that makes offline metrics look great and models fail in production.

**Provenance.** Databricks feature-store docs, *Point-in-time feature joins* (2026-06-12):
*"...to prevent data leakage, which occurs when you use feature values for model training
that were not available at the time the label was recorded."* Independent prototype inspired
by that publicly-stated problem.

## The sting

The two signals people trust to catch data problems both **fail** on temporal leakage:

```
check                       leaky join    point-in-time
point-in-time guardrail       FLAGGED         passes     ← catches it
schema / type contract         passes         passes     ← misses it
offline AUC (5-fold)            0.999          0.771      ← REWARDS it
```

A schema contract passes the leak (same columns, same types). Offline accuracy doesn't just
miss it — it **rewards** it: the broken pipeline scores 0.999 versus 0.771 for the correct one,
so picking by accuracy picks the bug. The guardrail is the only thing that catches it — in ~0.1 ms.

## Run it (`$0`, laptop, no GPU, no network)

```bash
make setup && make test && make run
```

## How it works

- `leakage/generate.py` — a deterministic temporal dataset where the feature moves weakly with
  the label *before* it's recorded (honest signal) and strongly *after* (the future).
- `leakage/join.py` — `asof_join` (point-in-time correct: latest feature at-or-before the label)
  vs `leaky_join` (the classic mistake: the latest "current" value, which is after the label).
- `guardrail/pit_check.py` — flags any row whose `feature_ts > label_ts`.
- `control/schema_control.py` — the off-the-shelf schema contract; `scripts/run.py` also trains a
  model on each table so the AUC comparison is real.

See `EVIDENCE.md` for the claim/tier table and the honest gaps.
