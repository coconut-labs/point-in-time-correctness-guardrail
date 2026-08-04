# Evidence

Tier scheme: **0** claim · **1** dated source · **2** runnable · **3** single-condition
benchmark · **4** controlled A/B before/after · **5** independent re-run.

| # | Claim | Tier | Artifact |
|---|-------|------|----------|
| C1 | The guardrail flags **1200/1200** leaked rows (feature timestamped after the label) and passes the point-in-time-correct table. | 3 | `make run` → `results/pit.json` |
| C2 | A **type/presence schema contract passes** the leaked table — it can't see values came from the future. | 4 | same run, controlled A/B |
| C3 | **Offline AUC rewards the leak**: leaked **0.999** vs point-in-time-correct **0.771**. Accuracy alone picks the broken pipeline. | 4 | same run; a model trained on each table |
| C4 | Guardrail check latency ≈ **0.1 ms**. | 3 | `guardrail.latency_ms` in `results/pit.json` |

Reproduce: `make setup && make test && make run`. Deterministic (`seed=7`), no network.

## Honest gaps

- **Synthetic data.** Demonstrating temporal leakage needs controlled feature *timing*; the
  failure mode is real and cited, the numbers are on a designed dataset.
- Detects the **timestamp-level** leak (feature after label). It does not detect subtler leakage
  through engineered features that encode the future without an obvious timestamp.
- One feature, a linear model. A real feature store faces many features and joins at once.

## A bug the measurement caught

The first "correct" as-of join was itself leaky at the boundary: a feature timestamped exactly
at `label_ts` was generated as a *post*-outcome value, and the as-of join (`<=`) picked it up for
any label landing on a sample step. The result was an honest AUC *below* chance (0.40) — a tell
that the "clean" table wasn't clean. Fixing the boundary (feature at the label instant is
pre-outcome) restored an honest 0.77. A leak inside the anti-leak join; only reading the number
surfaced it.
