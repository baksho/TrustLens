"""Code constants equal the frozen pre-registration file."""
from pathlib import Path

import yaml

from trustlens.evaluation import stage3_hypotheses as H
from trustlens.session import load_track_config

PRE = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "hypotheses_preregistered.yaml").read_text())


def test_thresholds_match_code():
    t = PRE["thresholds"]
    assert t["min_delta"] == H.H1_MIN_DELTA
    assert t["support_seed_fraction"] == H.SUPPORT_SEED_FRACTION
    assert t["refute_seed_fraction"] == H.REFUTE_SEED_FRACTION
    assert t["h3_alpha"] == H.H3_ALPHA


def test_track_configs_match():
    for name in ["synthetic_sequence", "civilcomments_gpt2"]:
        assert load_track_config(name, smoke=False).mechanistic.recovery_threshold == PRE["thresholds"]["m6_recovery_threshold"]
    assert load_track_config("synthetic_tabular", smoke=False).evaluation.temperature_bounds == [0.05, 20.0]


def test_decide_rule():
    assert H.decide([True] * 4 + [False], [False] * 5) == "support"
    assert H.decide([True] * 3 + [False] * 2, [False] * 2 + [True] * 3) == "refute"
    assert H.decide([True] * 3 + [False] * 2, [True] * 2 + [False] * 3) == "inconclusive"
