"""The off-the-shelf baseline: a pandera type/presence contract, fit on the clean
(as-of) training table. The leaky table has identical columns and dtypes, so the
contract passes it — it cannot see that the *values* came from the future."""
from __future__ import annotations

import pandas as pd

try:
    from pandera.pandas import Column, DataFrameSchema, infer_schema
except Exception:  # pragma: no cover
    from pandera import Column, DataFrameSchema, infer_schema


def fit_control(clean: pd.DataFrame):
    inferred = infer_schema(clean)
    cols = {name: Column(col.dtype, nullable=col.nullable) for name, col in inferred.columns.items()}
    return DataFrameSchema(cols, strict=False)


def control_flags(schema, df: pd.DataFrame) -> bool:
    try:
        schema.validate(df, lazy=True)
        return False
    except Exception:
        return True
