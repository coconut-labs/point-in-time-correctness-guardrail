"""A synthetic temporal dataset with a real leakage structure.

Synthetic by design: demonstrating point-in-time leakage needs controlled feature
*timing* relative to labels, which a found dataset rarely gives you cleanly. The
failure mode is real and cited (Databricks feature-store docs, 2026-06-12): using a
feature value that was not available when the label was recorded leaks the future.

Structure: each entity has a binary label observed at `label_ts`. Its feature is a
time series. BEFORE the label, the feature is only weakly related to the label (the
honest, learnable signal). AFTER the label, the feature moves strongly with the
outcome (the label's consequence shows up in later activity). So:

- the feature value *as of* the label time  → weak predictor  (honest)
- the latest ("current") feature value       → strong predictor (leaked from the future)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRE_EFFECT = 9.0    # modest, real dependence of a pre-label feature on the label
POST_EFFECT = 34.0  # strong dependence once the outcome has occurred
NOISE = 8.0


def generate(n_entities: int = 1200, n_days: int = 100, step: int = 5, seed: int = 7):
    rng = np.random.default_rng(seed)
    labels, feats = [], []
    for e in range(n_entities):
        y = int(rng.integers(0, 2))
        label_ts = int(rng.integers(30, 70))
        labels.append((e, label_ts, y))
        for t in range(0, n_days, step):
            if t <= label_ts:  # feature at the label instant is pre-outcome (matches as-of <= semantics)
                val = 50 + PRE_EFFECT * y + rng.normal(0, NOISE)
            else:
                val = 50 - POST_EFFECT * y + rng.normal(0, NOISE)
            feats.append((e, t, float(val)))
    features = pd.DataFrame(feats, columns=["entity_id", "feature_ts", "feature_value"])
    labels_df = pd.DataFrame(labels, columns=["entity_id", "label_ts", "label"])
    return features, labels_df
