"""Independent, unit-invariant binary MLE reference comparisons."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.discrete.discrete_model import Logit

from engine.estimation import compute_logit


@pytest.mark.parametrize("predictors", [["c"], ["x", "x2"], ["x", "x"]])
def test_unidentified_logit_rejected(predictors):
    x = np.arange(20)
    data = pd.DataFrame({"y": x % 2, "x": x, "x2": 2 * x, "c": 1})
    with pytest.raises(ValueError, match="collinear|duplicate"):
        compute_logit(data, "y", predictors)


@pytest.mark.parametrize("scale", [1.0, 1e-7, 1e7])
@pytest.mark.parametrize("cluster", [False, True])
def test_auto_logit_reference(scale, cluster):
    path = Path(__file__).resolve().parents[1] / "engine/assets/data/auto.dta"
    data = pd.read_stata(path, convert_categoricals=False)
    columns = ["mpg", "weight"]
    sample = data.dropna(subset=["foreign", *columns] + (["rep78"] if cluster else []))
    design = np.column_stack([sample[columns], np.ones(len(sample))])
    reference = Logit(sample.foreign.to_numpy(), design).fit(disp=False, tol=1e-12)
    assert reference.mle_retvals["converged"]
    cov = reference.cov_params()
    options = {}
    if cluster:
        from statsmodels.stats.sandwich_covariance import cov_cluster
        group = sample.rep78.to_numpy()
        groups = np.unique(group).size
        # Potatostics MLE uses G/(G-1) only, without the OLS residual correction.
        cov = cov_cluster(reference, group, use_correction=False) * groups / (groups - 1)
        options = dict(vce="cluster", cluster_var="rep78")
    data["weight"] = data.weight.astype(float) * scale
    result = compute_logit(data, "foreign", columns, **options)
    assert result["converged"], result["convergence_status"]
    np.testing.assert_array_equal(result["data_index"], sample.index)
    assert np.all(np.diff(result["ll_history"]) >= 0)
    units = np.array([1, scale, 1])
    np.testing.assert_allclose(result["beta"] * units, reference.params, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(result["vcov"] * np.outer(units, units), cov,
                               rtol=1e-8, atol=1e-13)
    np.testing.assert_allclose(result["p_pred"], reference.predict(), rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(result["ll"], reference.llf, rtol=1e-12)
    np.testing.assert_allclose(result["fitted_design"], design * units)


@pytest.mark.parametrize("separated", [False, True])
def test_logit_offset_and_separation(separated):
    rng = np.random.default_rng(42)
    x = rng.normal(size=100)
    if separated:
        y = (x > np.median(x)).astype(int)
        data = pd.DataFrame({"y": y, "x": 1 + x * 1e-10})
        fit = compute_logit(data, "y", ["x"])
        assert not fit["converged"]
        assert "separation" in fit["convergence_status"].lower()
        return
    y = rng.binomial(1, 1 / (1 + np.exp(-x)))
    offset = 100000
    data = pd.DataFrame({"y": y, "x": x + offset})
    fit = compute_logit(data, "y", ["x"])
    assert fit["converged"], fit["convergence_status"]
    ref = Logit(y, np.column_stack([data.x - offset, np.ones(len(x))])).fit(disp=False)
    transform = np.array([[1., 0], [-offset, 1.]])
    np.testing.assert_allclose(fit["beta"], transform @ ref.params, rtol=1e-8)
    np.testing.assert_allclose(fit["vcov"], transform @ ref.cov_params() @ transform.T, rtol=1e-8)
    np.testing.assert_allclose(fit["p_pred"], ref.predict(), rtol=1e-8)
