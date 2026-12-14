"""Public command regressions for merge and append data integrity."""
from copy import deepcopy

import pandas as pd
import pytest

from engine.dataset import Dataset
from engine.interpreter import Interpreter


@pytest.fixture
def master():
    ds = Dataset()
    ds.load_dataframe(pd.DataFrame({"k": [1, 2], "x": [1, 2]}, index=[4, 4]))
    ds.var_labels["x"] = "Answer"
    ds.val_labels["answers"] = {1: "no", 2: "yes"}
    ds.val_label_names["x"] = "answers"
    return ds


def assert_rejected(ds, command):
    frame = ds.df.copy()
    metadata = deepcopy((ds.var_labels, ds.val_labels, ds.val_label_names))
    result = Interpreter(ds).execute(command)
    assert not result.ok
    pd.testing.assert_frame_equal(ds.df, frame, check_exact=True)
    assert (ds.var_labels, ds.val_labels, ds.val_label_names) == metadata
    return result


@pytest.mark.parametrize("verb,option", [
    ("merge 1:1 k", "keep(typo)"), ("merge 1:1 k", "keep(match typo)"),
    ("merge 1:1 k", "keep(match"), ("append", "keep(x))"),
    ("merge 1:1 k", "keep(unmatched)"), ("merge 1:1 k", "keep(4)"),
    ("merge 1:1 k", "assert(1 2 3 typo)"), ("merge 1:1 k", "keep()"),
    ("append", "keep(typo)"), ("append", "keep(x typo)"),
    ("append", "keep(x x)"), ("append", "keep()"), ("append", "keep"),
])
def test_invalid_selection(master, tmp_path, verb, option):
    path = tmp_path / "using.csv"
    path.write_text("k,x\n2,1\n3,2\n")
    result = assert_rejected(master, f'{verb} using "{path}", {option}')
    assert result.return_code in (111, 198)


@pytest.mark.parametrize("verb", ["merge 1:1 k", "append"])
@pytest.mark.parametrize("conflict", ["value", "variable"])
def test_conflicting_labels(master, tmp_path, verb, conflict):
    path = tmp_path / "using.dta"
    pd.DataFrame({"k": [2, 3], "x": [1, 2]}).to_stata(
        path, write_index=False,
        variable_labels={"x": "Answer" if conflict == "value" else "Different"},
        value_labels={"x": {1: "yes", 2: "no"} if conflict == "value" else {1: "no", 2: "yes"}},
    )
    result = assert_rejected(master, f'{verb} using "{path}"')
    assert "label" in result.lower()


def test_append_only_selected_metadata(master, tmp_path):
    path = tmp_path / "using.dta"
    pd.DataFrame({"k": [2, 3], "x": [1, 2], "y": [5, 6]}).to_stata(
        path, write_index=False, variable_labels={"x": "Different", "y": "New"},
        value_labels={"x": {1: "yes"}, "y": {5: "five"}},
    )
    assert Interpreter(master).execute(f'append using "{path}", keep(y)').ok
    assert master.var_labels["x"] == "Answer"
    assert master.var_labels["y"] == "New"
    assert master.val_labels == {"answers": {1: "no", 2: "yes"}, "y": {5: "five"}}
    assert master.val_label_names["y"] == "y"


def test_merge_compatible_labels(master, tmp_path):
    path = tmp_path / "using.dta"
    pd.DataFrame({"k": [2, 3], "x": [1, 2]}).to_stata(
        path, write_index=False, value_labels={"x": {1: "no", 2: "yes"}},
    )
    result = Interpreter(master).execute(f'merge 1:1 k using "{path}", keep(master 3)')
    assert result.ok
    assert master.df.k.tolist() == [1, 2]
    assert master.var_labels["x"] == "Answer"
    assert master.val_label_names["x"] == "answers"
    assert "x" not in master.val_labels
