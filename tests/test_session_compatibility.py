"""Do not let readers without a numeric decoder mistake tags for observations."""
import json
from zipfile import ZipFile

import pandas as pd
import pytest

from engine import session_manager as sm
from engine.dataset import Dataset
from engine.interpreter import Interpreter


@pytest.fixture(params=["csv", "parquet"])
def backend(request, monkeypatch):
    if request.param == "parquet":
        pytest.importorskip("pyarrow")
    monkeypatch.setattr(sm, "HAVE_PYARROW", request.param == "parquet")
    return request.param


def test_new_numeric_payload_requires_capable_reader(backend, tmp_path):
    src = Interpreter(Dataset())
    values = [2**53+1, 1.5, None, pd.NA, -(2**63), 2**64-1]
    src.dataset.load_dataframe(pd.DataFrame({"amount": pd.Series(values, dtype=object)}))
    src.dataset.var_labels["amount"] = "قيمة"
    path = sm.save_session_bundle(tmp_path / "mixed.potproj", src)
    with ZipFile(path) as archive:
        # Older readers whitelist members before changing the active dataset.
        assert f"data.mixed-v3.{backend}" in archive.namelist()
        assert not {"data.parquet", "data.csv", "data.json"}.intersection(archive.namelist())
        assert json.loads(archive.read("manifest.json"))["version"] == 3
    dst = Interpreter(Dataset())
    sm.load_session_bundle(path, dst)
    pd.testing.assert_frame_equal(dst.dataset.df, src.dataset.df, check_exact=True)
    assert dst.dataset.var_labels == src.dataset.var_labels
    assert dst.dataset.df.amount.iloc[2] is None
    assert dst.dataset.df.amount.iloc[3] is pd.NA


def test_ordinary_datasets_keep_existing_format(backend, tmp_path):
    src = Interpreter(Dataset())
    src.dataset.load_dataframe(pd.DataFrame({"id": [1, 2], "text": ["i123", "none"]}))
    path = sm.save_session_bundle(tmp_path / "plain.potproj", src)
    with ZipFile(path) as archive:
        assert f"data.{backend}" in archive.namelist()
        assert json.loads(archive.read("manifest.json"))["version"] == 2
    dst = Interpreter(Dataset())
    sm.load_session_bundle(path, dst)
    pd.testing.assert_frame_equal(dst.dataset.df, src.dataset.df)


def test_existing_tagged_v2_sessions_still_load(tmp_path):
    path = tmp_path / "v2.potproj"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"version": 2, "mixed_numbers_v1": ["v"]}))
        archive.writestr("data.csv", "v\ni9007199254740993\nf0x1.8000000000000p+0\nnone\n")
    dst = Interpreter(Dataset())
    sm.load_session_bundle(path, dst)
    assert dst.dataset.df.v.tolist() == [2**53+1, 1.5, None]


@pytest.mark.parametrize("problem", ["missing", "future", "wrong_member", "ambiguous", "invalid"])
def test_unsupported_session_fails_before_dataset_mutation(tmp_path, problem):
    dst = Interpreter(Dataset())
    before = pd.DataFrame({"safe": [1, 2]})
    dst.dataset.load_dataframe(before.copy())
    dst.dataset.var_labels["safe"] = "untouched"
    path = tmp_path / "invalid.potproj"
    manifest = {"version": 3, "mixed_numbers_v1": ["v"]}
    if problem == "missing":
        del manifest["mixed_numbers_v1"]
    elif problem == "future":
        manifest["version"] = 4
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        if problem != "wrong_member":
            archive.writestr("data.mixed-v3.csv", "v\nbad\n" if problem == "invalid" else "v\ni12\n")
        if problem in ("wrong_member", "ambiguous"):
            archive.writestr("data.csv", "v\ni12\n")
    with pytest.raises(ValueError):
        sm.load_session_bundle(path, dst)
    pd.testing.assert_frame_equal(dst.dataset.df, before)
    assert dst.dataset.var_labels == {"safe": "untouched"}


@pytest.mark.parametrize("member", ["labels.json", "estimates.json", "registers.json",
                                    "macros.json", "history.json"])
def test_late_failure_preserves_workspace(tmp_path, member):
    interp = Interpreter(Dataset())
    before = pd.DataFrame({"original": [1, 2]})
    interp.dataset.load_dataframe(before.copy())
    interp.panelvar = "original"
    interp.macro_mgr.globals["old"] = "keep"
    interp.registers.set_e_scalar("N", 2)
    interp.estimates.last_model = {"n": 2}
    path = tmp_path / "broken.potproj"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"version": 3, "mixed_numbers_v1": ["v"]}))
        archive.writestr("data.mixed-v3.csv", "v\ni10\n")
        archive.writestr(member, "{")
    assert not interp.execute(f'session load "{path.as_posix()}"').ok
    pd.testing.assert_frame_equal(interp.dataset.df, before)
    assert interp.panelvar == "original"
    assert interp.macro_mgr.globals == {"old": "keep"}
    assert interp.registers.e_scalars["N"] == 2
    assert interp.estimates.last_model == {"n": 2}
