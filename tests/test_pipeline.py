import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import features as F
from decision import break_even_prob, compare_strategies, expected_profit, select_designs
from make_dummy_data import make_dummy


def test_feature_matrix_shapes():
    df = make_dummy()
    y = (df["Class"] == "NG").astype(int)
    X, curves = F.build_baseline_matrix(df, y)
    assert len(X) == len(df) and X.isna().sum().sum() == 0
    assert F.cross_curve_features(df).shape[0] == len(df)
    assert F.build_vibration_block(curves).shape[1] == 33
    assert set(F.aspect_normalized_scale(df).columns) == {
        "x_scale_aspect_resid", "x_scale_per_aspect", "y_scale_aspect_resid", "y_scale_per_aspect"}


def test_break_even_and_selection():
    assert abs(break_even_prob() - 100 / 2100) < 1e-12
    assert expected_profit([0.0])[0] == 100 and expected_profit([1.0])[0] == -2000
    sel = select_designs(range(5), [0.01, 0.02, 0.2, 0.5, 0.04], max_select=2)
    assert sel["selected"].sum() == 2
    assert set(sel.loc[sel.selected == 1, "id"]) == {0, 1}


def test_strategy_comparison_prefers_positive_ev():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 0.3, 466)
    y = (rng.random(466) < p).astype(int)
    res = compare_strategies(y, p)
    assert res.loc[1, "n_selected"] <= res.loc[0, "n_selected"]
