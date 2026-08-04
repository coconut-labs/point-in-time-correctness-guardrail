"""The claim as tests: the as-of join is point-in-time correct, the leaky join
isn't, and the guardrail tells them apart."""
from leakage.generate import generate
from leakage.join import asof_join, leaky_join
from guardrail.pit_check import check_point_in_time


def test_guardrail_flags_the_leaky_join():
    feats, labels = generate(seed=1)
    violations = check_point_in_time(leaky_join(labels, feats))
    assert any(v.kind == "future_feature" for v in violations)


def test_guardrail_passes_the_asof_join():
    feats, labels = generate(seed=1)
    assert check_point_in_time(asof_join(labels, feats)) == []


def test_asof_join_never_uses_a_future_feature():
    feats, labels = generate(seed=1)
    tr = asof_join(labels, feats)
    assert (tr["feature_ts"] <= tr["label_ts"]).all()


def test_leaky_join_uses_future_features():
    feats, labels = generate(seed=1)
    tr = leaky_join(labels, feats)
    assert (tr["feature_ts"] > tr["label_ts"]).any()
