"""Regression checks for failed fits in multi-model esttab output."""
from pathlib import Path

import pandas as pd
import pytest

from engine.dataset import Dataset
from engine.estimation import compute_logit
from engine.interpreter import Interpreter


@pytest.fixture
def failed_fit():
    interp = Interpreter(Dataset())
    path = Path(__file__).resolve().parents[1] / "engine/assets/data/auto.dta"
    assert interp.execute(f'use "{path.as_posix()}", clear').ok
    # Force nonconvergence independently of solver tolerances and platform.
    fit = compute_logit(interp.dataset.df, "foreign", ["mpg", "weight"], max_iter=1)
    assert not fit["converged"]
    assert any(row["p"] < 0.1 for row in fit["coefs"])
    interp.estimates.store["failed"] = fit
    return interp


@pytest.mark.parametrize("ext", ["csv", "xlsx"])
def test_mixed_fit_export(failed_fit, tmp_path, ext):
    interp = failed_fit
    assert interp.execute("regress price mpg").ok
    good = interp.estimates.last_model
    bad = interp.estimates.store["failed"]
    interp.estimates.store["valid"] = good
    path = tmp_path / f"mixed.{ext}"
    result = interp.execute(f'esttab failed valid using "{path.as_posix()}"')
    assert result.ok, result
    table = pd.read_excel(path) if ext == "xlsx" else pd.read_csv(path)
    inference = table[table.Variable.isin(["Std. err.", "p-value"])]
    assert not inference.empty and inference.failed.isna().all()
    assert float(inference.valid.iloc[0]) == pytest.approx(good["coefs"][0]["se"])
    assert float(inference.valid.iloc[1]) == pytest.approx(good["coefs"][0]["p"])
    data = table.set_index("Variable")
    assert float(data.loc["mpg", "failed"]) == pytest.approx(bad["coefs"][0]["coef"])
    assert float(data.loc["Pseudo R-squared", "failed"]) == pytest.approx(bad["pseudo_r2"])
    assert pd.isna(data.loc["R-squared", "failed"])
    assert pd.isna(data.loc["Pseudo R-squared", "valid"])
    assert float(data.loc["R-squared", "valid"]) == pytest.approx(good["r2"])
    assert "invalid" in data.loc["Inference", "failed"]
    assert pd.isna(data.loc["Inference", "valid"])


@pytest.mark.parametrize("ext", ["txt", "tex", "html", "docx"])
def test_failed_fit_publication_table(failed_fit, tmp_path, ext):
    path = tmp_path / f"table.{ext}"
    result = failed_fit.execute("esttab failed" + ("" if ext == "txt" else f' using "{path.as_posix()}"'))
    assert result.ok, result
    if ext == "txt":
        content = result.output
    elif ext == "docx":
        from docx import Document
        content = " ".join(c.text for row in Document(path).tables[0].rows for c in row.cells)
    else:
        content = path.read_text(encoding="utf8")
    assert "Pseudo R-squared" in content
    assert "converge" in content and "invalid" in content
    assert "***" not in content
    assert "mpg" in content


def test_absorbed_model_labels_within_fit(failed_fit):
    interp = failed_fit
    assert interp.execute("reghdfe price mpg, absorb(foreign)").ok
    interp.estimates.store["absorbed"] = interp.estimates.last_model
    table = interp.execute("esttab absorbed")
    assert table.ok, table
    assert "Within R-squared" in table.output
    assert not any(line.startswith("R-squared") for line in table.output.splitlines())
