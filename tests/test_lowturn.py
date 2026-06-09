"""Tests for low-turnover weight transforms and the decay diagnostic."""

import numpy as np
import pandas as pd

from leadlag.lowturn import (target_weights, apply_inertia, apply_frequency,
                             evaluate, signal_decay)


def _toy_signals(n=200, m=17, seed=0):
    rng = np.random.default_rng(seed)
    cols = [f"s{i}" for i in range(m)]
    idx = pd.bdate_range("2019-01-01", periods=n)
    sig = pd.DataFrame(rng.standard_normal((n, m)), index=idx, columns=cols)
    # oc weakly aligned with the signal so the base strategy has positive edge.
    ocr = 0.002 * sig + 0.004 * pd.DataFrame(rng.standard_normal((n, m)), index=idx, columns=cols)
    return sig, ocr


def test_target_weights_are_long_short():
    sig, _ = _toy_signals()
    W = target_weights(sig, 0.3)
    assert np.allclose(W.sum(axis=1).to_numpy(), 0.0, atol=1e-12)
    assert np.allclose(W.abs().sum(axis=1).to_numpy(), 2.0, atol=1e-12)


def test_inertia_and_frequency_reduce_turnover():
    sig, ocr = _toy_signals()
    hs = pd.Series(5 / 1e4, index=sig.columns)
    base = evaluate(target_weights(sig, 0.3), ocr, hs)
    inert = evaluate(apply_inertia(target_weights(sig, 0.3), 0.1), ocr, hs)
    freq = evaluate(apply_frequency(target_weights(sig, 0.3), 5), ocr, hs)
    assert inert["turnover"] < base["turnover"]
    assert freq["turnover"] < base["turnover"]
    # eta=1 / k=1 are identity transforms.
    assert apply_inertia(target_weights(sig, 0.3), 1.0).equals(target_weights(sig, 0.3))
    assert apply_frequency(target_weights(sig, 0.3), 1).equals(target_weights(sig, 0.3))


def test_evaluate_keys_and_decay_shape():
    sig, ocr = _toy_signals()
    hs = pd.Series(5 / 1e4, index=sig.columns)
    res = evaluate(target_weights(sig, 0.3), ocr, hs)
    assert {"turnover", "gross_RR", "net_half_RR", "net_full_RR", "gross_AR"} <= res.keys()
    # net (after cost) never exceeds gross.
    assert res["net_full_RR"] <= res["gross_RR"] + 1e-9
    decay = signal_decay(sig, ocr, 0.3, horizons=range(0, 4))
    assert list(decay.index) == ["h=0", "h=1", "h=2", "h=3"]
