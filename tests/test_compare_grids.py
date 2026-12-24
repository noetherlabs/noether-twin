import json
import runpy
from pathlib import Path

import pytest

example = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/compare_grids.py"))


def test_paired_table_includes_fallbacks_and_excludes_mean_diagnostics():
    units = json.loads(example["SUMMARY"].read_text())["units"]
    for unit in units:
        if unit["kind"] == "expected_mean":
            del unit["scores"]
    rows = list(example["compare"](units))
    assert [row[3] for row in rows] == [9, 0, 9]
    assert [round(row[1] * 1e5, 5) for row in rows] == [-1.54444, -0.00073, -1.42795]
    assert [round(row[2] * 1e5, 5) for row in rows] == [1.27691, 2.42936, 1.17304]


def test_reject_repeated_units_and_unbalanced_groups():
    units = json.loads(example["SUMMARY"].read_text())["units"]
    with pytest.raises(ValueError, match="distinct"):
        list(example["compare"](units[:-1] + units[:1]))
    units[0]["kind"] = "unknown"
    with pytest.raises(ValueError, match="per offset"):
        list(example["compare"](units))
