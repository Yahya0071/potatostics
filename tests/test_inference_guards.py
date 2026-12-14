"""Regression checks for unit changes and undefined OLS inference."""

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.diagnostic import het_breuschpagan

from engine.dataset import Dataset
from engine.diagnostics import compute_hettest
from engine.estimation import compute_regression
from engine.interpreter import Interpreter


def test_hettest_matches_classical_bp_across_units():
    x = np.arange(1, 201, dtype=float)
    y = x * np.where(x % 2, 2, 4)
    design = np.column_stack((np.ones_like(x), x))
    fit = design @ np.linalg.lstsq(design, y, rcond=None)[0]
    # Fitted values span the same auxiliary design as x and the intercept.
    lm, p, *_ = het_breuschpagan(y - fit, design, robust=False)
    for scale in (1, 1e-11, 1e11):
        df = pd.DataFrame({"x": x, "y": y * scale})
        result = compute_hettest(compute_regression(df, "y", ["x"]), df)
        assert result["df"] == 1
        np.testing.assert_allclose([result["chi2"], result["p_value"]], [lm, p],
                                   rtol=1e-12, atol=0)


@pytest.mark.parametrize("key", ["resid", "y_pred"])
def test_hettest_rejects_degenerate_inputs(key):
    model = {"y_pred": np.arange(5.), "resid": np.arange(5.) - 2}
    model[key] = np.zeros(5)
    with pytest.raises(ValueError, match="requires"):
        compute_hettest(model, None)


@pytest.mark.parametrize("value, option", [(0, ""), (0, ", noconstant"), (0.1, ", robust")])
def test_constant_response_rejected_before_reporting_inference(value, option):
    interp = Interpreter(Dataset())
    interp.dataset.load_dataframe(pd.DataFrame({"x": np.arange(200), "y": value}))
    result = interp.execute("regress y x" + option)
    assert not result.ok
    assert "constant" in result.output
    assert interp.estimates.last_model is None


def test_nonzero_constant_without_intercept_can_have_residual_variation():
    df = pd.DataFrame({"x": np.arange(10), "y": 3})
    assert compute_regression(df, "y", ["x"], has_const=False)["ss_r"] > 0
