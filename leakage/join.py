"""Two ways to attach a feature to a label.

`asof_join` is point-in-time correct: it takes the most recent feature value at or
before the label time. `leaky_join` is the classic mistake: it takes the "current"
(latest) feature value, which for most labels is timestamped *after* the label — so
it leaks the future into training.
"""
from __future__ import annotations

import pandas as pd

COLS = ["entity_id", "label_ts", "label", "feature_ts", "feature_value"]


def asof_join(labels: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    by_entity = {e: g.sort_values("feature_ts") for e, g in features.groupby("entity_id")}
    for lab in labels.itertuples(index=False):
        g = by_entity[lab.entity_id]
        eligible = g[g["feature_ts"] <= lab.label_ts]
        f = eligible.iloc[-1]
        rows.append((lab.entity_id, lab.label_ts, lab.label, int(f.feature_ts), float(f.feature_value)))
    return pd.DataFrame(rows, columns=COLS)


def leaky_join(labels: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    latest = features.sort_values("feature_ts").groupby("entity_id").tail(1).set_index("entity_id")
    rows = []
    for lab in labels.itertuples(index=False):
        f = latest.loc[lab.entity_id]
        rows.append((lab.entity_id, lab.label_ts, lab.label, int(f.feature_ts), float(f.feature_value)))
    return pd.DataFrame(rows, columns=COLS)
