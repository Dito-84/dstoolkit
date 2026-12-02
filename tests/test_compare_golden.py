"""compare() with default arguments on a fixed made-up frame, checked exactly.

The expected output was recorded on 0.17.0. It must not change unless a release says so under **Changed**
in the CHANGELOG: an alert on "major" drift is only useful if the same data gets the same answer after an upgrade.
The frames are built by arithmetic, not a random generator, so they're the same on every NumPy version.
"""
import uuid

import numpy as np
import pandas as pd

import dstoolkit as dst

NAN = float("nan")


def golden_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    n = 200
    i = np.arange(n)

    def uid(k: int) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"golden/{k}"))  # UUID-like text ids, as in FHIR exports

    ref = pd.DataFrame({
        "resource_id": [uid(k) for k in i],
        "patient_id": 1000 + i,
        "age": 20 + (i * 7) % 60,
        "visits": i % 4,
        "ward": np.where(i % 5 == 0, "B", "A"),
        "lab": np.where(i % 10 == 0, np.nan, 5.0 + (i % 13) / 10),
        "admitted": pd.Timestamp("2024-01-01") + pd.to_timedelta(i % 90, unit="D"),
        "old_flag": i % 2 == 0,
    })
    cur = pd.DataFrame({
        "resource_id": [uid(k) for k in i + 1000],                   # a new batch: every id is new
        "patient_id": 2000 + i,
        "age": 30 + (i * 7) % 60,                                    # shifted by 10 years
        "visits": i % 4,
        "ward": np.where(i % 5 == 0, "B", np.where(i % 8 == 0, "ICU", "A")),   # a new category
        "lab": np.where(i % 4 == 0, np.nan, 5.0 + (i % 13) / 10),    # 10% → 25% blank
        "admitted": pd.Timestamp("2025-01-01") + pd.to_timedelta(i % 90, unit="D"),
        "new_score": i % 3,
    })
    return ref, cur


EXPECTED = {
    "column": ["age", "ward", "lab", "old_flag", "new_score", "resource_id", "patient_id", "visits", "admitted"],
    "status": ["major", "major", "major", "removed", "added", "stable", "stable", "stable", "stable"],
    "kind": ["number", "category", "number", "category", "number", "identifier or free text",
             "identifier or free text", "number", "date"],
    "shift_psi": [0.6139818061196953, 0.3818023345410003, 0.000748776315223763, NAN, NAN, NAN, NAN, 0.0, NAN],
    "p_adjusted": [0.008609986760066314, 9.323640457174802e-05, 1.0, NAN, NAN, NAN, NAN, 1.0, NAN],
    "blanks_before": [0.0, 0.0, 0.1, NAN, NAN, 0.0, 0.0, 0.0, 0.0],
    "blanks_after": [0.0, 0.0, 0.25, NAN, NAN, 0.0, 0.0, 0.0, 0.0],
    "new_categories": [[], ["ICU"], [], [], [], [], [], [], []],
    "new_category_share": [0.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    "issues": ["distribution shifted (PSI 0.61)",
               "distribution shifted (PSI 0.38); 1 new value(s), 10.0% of new rows: ICU",
               "blanks 10.0% → 25.0%",
               "missing from the new data",
               "not in the reference data",
               "identifier or free text: distribution not compared",
               "identifier or free text: distribution not compared",
               "",
               "dates: expected to move, distribution not compared"],
    "rows_before": [200] * 9,
    "rows_after": [200] * 9,
}


def test_compare_defaults_give_the_recorded_output():
    ref, cur = golden_frames()
    result = dst.compare(ref, cur, verbose=False)
    assert list(result.columns) == list(EXPECTED)
    got = result.to_dict("list")
    for name, expected in EXPECTED.items():
        if name in ("shift_psi", "p_adjusted", "blanks_before", "blanks_after", "new_category_share"):
            np.testing.assert_allclose(np.array(got[name], dtype=float), np.array(expected, dtype=float),
                                       rtol=1e-9, atol=0, equal_nan=True, err_msg=name)
        else:
            assert got[name] == expected, name


def test_compare_golden_frames_are_unchanged():
    ref, cur = golden_frames()
    kept = ref.copy(), cur.copy()
    dst.compare(ref, cur, verbose=False)
    pd.testing.assert_frame_equal(ref, kept[0])
    pd.testing.assert_frame_equal(cur, kept[1])
