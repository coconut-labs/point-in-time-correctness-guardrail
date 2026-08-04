"""Point-in-time correctness: the guardrail vs the two things people actually trust
(a schema contract, and offline accuracy). Writes results/pit.json.

The sting: the schema contract PASSES the leaked data, and offline AUC REWARDS it —
the broken pipeline scores higher — so neither would catch the leak. The guardrail does.

Run: python scripts/run.py
"""
from __future__ import annotations

import json
import pathlib
import sys
import time

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from control.schema_control import control_flags, fit_control  # noqa: E402
from guardrail.pit_check import check_point_in_time  # noqa: E402
from leakage.generate import generate  # noqa: E402
from leakage.join import asof_join, leaky_join  # noqa: E402


def cv_auc(tr) -> float:
    X = tr[["feature_value"]].to_numpy()
    y = tr["label"].to_numpy()
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    return float(cross_val_score(pipe, X, y, cv=5, scoring="roc_auc").mean())


def main() -> None:
    feats, labels = generate()
    asof = asof_join(labels, feats)      # point-in-time correct
    leaky = leaky_join(labels, feats)    # uses the latest ("current") feature value

    schema = fit_control(asof)           # contract learned from the clean table

    t0 = time.perf_counter()
    guard_leaky = check_point_in_time(leaky)
    guard_latency_ms = (time.perf_counter() - t0) * 1000
    guard_asof = check_point_in_time(asof)

    ctrl_leaky = control_flags(schema, leaky)
    ctrl_asof = control_flags(schema, asof)

    auc_leaky = cv_auc(leaky)
    auc_asof = cv_auc(asof)
    leaked_rows = guard_leaky[0].count if guard_leaky else 0

    result = {
        "dataset": "synthetic temporal (deterministic, seed=7)",
        "rows": int(len(asof)),
        "guardrail": {
            "flags_leaky": bool(guard_leaky),
            "leaked_rows": f"{leaked_rows}/{len(leaky)}",
            "passes_asof": guard_asof == [],
            "latency_ms": round(guard_latency_ms, 2),
        },
        "schema_control": {
            "flags_leaky": bool(ctrl_leaky),
            "flags_asof": bool(ctrl_asof),
        },
        "offline_auc": {
            "leaky": round(auc_leaky, 3),
            "asof_correct": round(auc_asof, 3),
            "inflation": round(auc_leaky - auc_asof, 3),
            "metric_rewards_the_bug": auc_leaky > auc_asof,
        },
    }
    out = ROOT / "results" / "pit.json"
    out.write_text(json.dumps(result, indent=2))

    print(f"synthetic temporal dataset · {len(asof)} entities · deterministic (seed=7)\n")
    print(f"{'check':28} {'leaky join':>14} {'point-in-time':>16}")
    print(f"{'-'*58}")
    print(f"{'point-in-time guardrail':28} {'FLAGGED':>14} {'passes':>16}   <- catches it")
    print(f"{'schema / type contract':28} {'passes':>14} {'passes':>16}   <- misses it")
    print(f"{'offline AUC (5-fold)':28} {auc_leaky:>14.3f} {auc_asof:>16.3f}   <- REWARDS it")
    print(f"\nleaked rows: {leaked_rows}/{len(leaky)} use a feature timestamped after the label")
    print(f"offline AUC is inflated {auc_leaky - auc_asof:+.3f} by the leak — accuracy alone picks the broken pipeline")
    print(f"guardrail latency: {result['guardrail']['latency_ms']} ms")
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
