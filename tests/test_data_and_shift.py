"""Synthetic shifts are non-degenerate and the rho definition is respected."""
import numpy as np

from trustlens.session import load_track_config


def test_tabular_rho_alignment():
    from trustlens.data.synthetic_tabular import make_tabular_data
    cfg = load_track_config("synthetic_tabular", smoke=True)
    d = make_tabular_data(0, dict(cfg.data))
    for name, rho in [("rho_0.00", 0.0), ("rho_0.50", 0.5)]:
        s = d.get_shift(name)
        s = s.load() if hasattr(s, "load") else s
        aligned = s.meta["spurious_aligned"].mean()
        assert abs(aligned - (1 + rho) / 2) < 0.05, (name, aligned)
    assert abs(d.train.meta["spurious_aligned"].mean() - 0.975) < 0.02


def test_sequence_trigger_flip():
    from trustlens.data.synthetic_sequence import TRIG_0, TRIG_1, flip_trigger, make_sequence_data
    cfg = load_track_config("synthetic_sequence", smoke=True)
    d = make_sequence_data(0, dict(cfg.data))
    tok, pos = d.test.inputs["tokens"][:50], d.test.meta["trigger_pos"][:50]
    f = flip_trigger(tok, pos)
    r = np.arange(50)
    assert set(np.unique(tok[r, pos].numpy())) <= {TRIG_0, TRIG_1}
    assert (f[r, pos] != tok[r, pos]).all() and (f != tok).sum() == 50
