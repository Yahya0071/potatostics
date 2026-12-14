import pandas as pd
import pytest

from engine.dataset import Dataset
from engine.interpreter import Interpreter
from gui_qt.data_grid import VirtualPandasModel


@pytest.fixture
def appdata():
    interp = Interpreter(Dataset())
    interp.dataset.load_dataframe(pd.DataFrame(dict(
        x=[1, 2, 3, 4, 5], y=[1, 3, 4, 7, 8], target=[2**53+1, 20, 30, 40, 50])))
    interp.dataset.var_labels["x"] = "original"
    return interp


@pytest.mark.parametrize("cmd", [
    "keep typo", "keep x typo", "drop x typo", "keep x x", "drop x x",
    "rename x y", "rename x y z", "drop x if y > 1", "keep x, bogus",
    "regress y x, cluster(x)", "regress y x, level(90)", "regress y x, nocons",
    "regress y x, vce(typo)", "regress y x, robust(garbage)",
    "regress y x, vce(clusterbad x)", "regress y x, vce(cluster x) vce(ols)",
    "regress y x, vce(robust", "bigregress y x, vce(cluster x)",
    "bigregress y x, level(90)", "bigregress y x, chunksize(bad)",
])
def test_invalid_request_is_atomic(appdata, cmd):
    before = appdata.dataset.df.copy()
    assert not appdata.execute(cmd).ok
    pd.testing.assert_frame_equal(appdata.dataset.df, before)
    assert appdata.dataset.var_labels["x"] == "original"


def test_predict_filtered_precision(appdata):
    assert appdata.execute("regress y x").ok
    assert appdata.execute("predict target if x > 2, replace").ok
    values = appdata.dataset.df.target
    assert int(values.iloc[0]) == 2**53+1
    assert values.iloc[1] == 20
    assert values.iloc[2:].tolist() == pytest.approx([4.6, 6.4, 8.2])


def test_grid_labels_and_precision(appdata):
    appdata.dataset.df["x"] = [1e-8, 1.5, 1, -1e-9, 3]
    appdata.dataset.val_labels["x"] = {1: "yes"}
    model = VirtualPandasModel(appdata.dataset)
    assert model.data(model.index(1, 0)) == "1.5"
    assert model.data(model.index(2, 0)) == "yes"
    assert float(model.data(model.index(0, 0))) == 1e-8
    assert float(model.data(model.index(3, 0))) == -1e-9


@pytest.mark.parametrize("parquet", [True, False])
@pytest.mark.parametrize("decimal", [1.5, None])
def test_mixed_session(appdata, tmp_path, parquet, monkeypatch, decimal):
    if parquet:
        pytest.importorskip("pyarrow")
    monkeypatch.setattr("engine.session_manager.HAVE_PYARROW", parquet)
    path = (tmp_path / "mixed.potproj").as_posix()
    values = [2**53+1, 2**64-1, decimal, None, -2**63]
    appdata.dataset.df["target"] = pd.Series(values, dtype=object)
    assert appdata.execute(f'session save "{path}"').ok
    reopened = Interpreter(Dataset())
    assert reopened.execute(f'session load "{path}"').ok
    assert reopened.dataset.df.target.tolist() == values
