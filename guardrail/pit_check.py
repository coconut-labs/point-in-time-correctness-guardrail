"""Point-in-time correctness guardrail.

Given a training table (entity_id, label_ts, label, feature_ts, feature_value),
flag any row whose feature was timestamped AFTER its label — a feature value that
did not exist when the label was recorded, i.e. leaked from the future.
"""
from __future__ import annotations
from dataclasses import dataclass

import pandas as pd


@dataclass
class Violation:
    kind: str
    count: int
    detail: str


def check_point_in_time(df: pd.DataFrame) -> list[Violation]:
    leaked = df[df["feature_ts"] > df["label_ts"]]
    if len(leaked):
        return [
            Violation(
                kind="future_feature",
                count=int(len(leaked)),
                detail=f"{len(leaked)}/{len(df)} rows use a feature timestamped after the label",
            )
        ]
    return []
