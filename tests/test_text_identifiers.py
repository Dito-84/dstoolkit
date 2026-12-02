"""compare() and text identifiers such as UUIDs and FHIR references (0.17.1, 0.18.0).

Each case is a small made-up frame whose right answer is known.
"""
import uuid

import numpy as np
import pandas as pd

import dstoolkit as dst


def uids(start: int, n: int) -> list[str]:
    return [str(uuid.uuid5(uuid.NAMESPACE_URL, f"ids/{k}")) for k in range(start, start + n)]


def row(result: pd.DataFrame, column: str) -> pd.Series:
    return result.set_index("column").loc[column]


def test_chosen_identifier_is_honoured_when_a_small_batch_looks_like_categories():
    # Bug in 0.17.0: 500 UUIDs in the reference read as an identifier, 30 in the new batch (<= max_categories)
    # read as categories, so the column was "major: type changed" even with identifiers=["id"].
    ref, cur = pd.DataFrame({"id": uids(0, 500)}), pd.DataFrame({"id": uids(1000, 30)})
    r = row(dst.compare(ref, cur, identifiers=["id"], verbose=False), "id")
    assert r["status"] == "stable"
    assert r["kind"] == "identifier or free text"
    assert "type changed" not in r["issues"]
    assert np.isnan(r["shift_psi"])


def test_chosen_identifier_is_honoured_when_the_reference_looks_like_categories():
    ref, cur = pd.DataFrame({"id": uids(0, 30)}), pd.DataFrame({"id": uids(1000, 500)})
    r = row(dst.compare(ref, cur, identifiers=["id"], verbose=False), "id")
    assert r["status"] == "stable" and r["kind"] == "identifier or free text"


def test_chosen_identifier_with_repeated_references_isnt_drift():
    # FHIR Observation.subject: "Patient/<uuid>", 10 observations per patient, so only 10% distinct
    ref = pd.DataFrame({"subject": ["Patient/" + p for p in uids(0, 100) for _ in range(10)]})
    cur = pd.DataFrame({"subject": ["Patient/" + p for p in uids(1000, 100) for _ in range(10)]})
    assert row(dst.compare(ref, cur, verbose=False), "subject")["status"] == "major"   # not found automatically
    r = row(dst.compare(ref, cur, identifiers=["subject"], verbose=False), "subject")
    assert r["status"] == "stable" and r["kind"] == "identifier or free text"


def test_chosen_identifier_still_reports_numbers_turning_into_text():
    ref = pd.DataFrame({"mrn": np.arange(1000, 1500)})
    cur = pd.DataFrame({"mrn": [f"M{k}" for k in range(2000, 2030)]})
    r = row(dst.compare(ref, cur, identifiers=["mrn"], verbose=False), "mrn")
    assert r["status"] == "major"
    assert "type changed: number → " in r["issues"]


def test_chosen_identifier_still_reports_blanks():
    ref = pd.DataFrame({"id": uids(0, 500)})
    cur = pd.DataFrame({"id": uids(1000, 20) + [None] * 10})            # a third blank
    r = row(dst.compare(ref, cur, identifiers=["id"], verbose=False), "id")
    assert r["status"] == "major" and "blanks 0.0% → 33.3%" in r["issues"]
    assert "type changed" not in r["issues"]



# ---------- 0.18.0: text identifiers are judged on the reference ----------

def test_small_batch_of_text_ids_isnt_a_type_change_by_default():
    # 0.17.x: "major: type changed: identifier or free text → category" on every small upload
    ref, cur = pd.DataFrame({"id": uids(0, 500)}), pd.DataFrame({"id": uids(1000, 30)})
    r = row(dst.compare(ref, cur, verbose=False), "id")
    assert r["status"] == "stable" and r["kind"] == "identifier or free text"
    assert "type changed" not in r["issues"]


def test_free_text_arriving_in_a_code_column_is_still_a_type_change():
    # The reference decides: 3 codes before, 500 distinct values after is a real change, not an identifier
    ref = pd.DataFrame({"code": ["A", "B", "C"] * 100})
    cur = pd.DataFrame({"code": uids(0, 500)})
    r = row(dst.compare(ref, cur, verbose=False), "code")
    assert r["status"] == "major"
    assert "type changed: category → identifier or free text" in r["issues"]


def test_text_ids_are_judged_on_the_reference_when_identifiers_lists_other_columns():
    # a list only chooses whole-number IDs; text IDs are still found from the reference
    ref = pd.DataFrame({"id": uids(0, 500), "n": np.arange(500)})
    cur = pd.DataFrame({"id": uids(1000, 30), "n": np.arange(30)})
    r = row(dst.compare(ref, cur, identifiers=["n"], verbose=False), "id")
    assert r["status"] == "stable" and r["kind"] == "identifier or free text"


def test_small_batch_of_ids_that_turned_into_numbers_is_still_a_type_change():
    ref, cur = pd.DataFrame({"id": uids(0, 500)}), pd.DataFrame({"id": np.arange(30)})
    r = row(dst.compare(ref, cur, verbose=False), "id")
    assert r["status"] == "major" and "type changed: identifier or free text → number" in r["issues"]
