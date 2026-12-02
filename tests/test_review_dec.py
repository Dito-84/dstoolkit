"""Fixes from the December 2026 bug review: dates, time zones and validate() on pandas 2 and 3 (0.18.0).

Each case is a small made-up frame whose right answer is known.
"""
import numpy as np
import pandas as pd
import pytest

import dstoolkit as dst

# A US export spanning the end of daylight saving (3 November 2024): -04:00 before, -05:00 after
STAYS = pd.DataFrame({
    "admitted": ["2024-11-02T19:00:00-04:00", "2024-11-02T23:30:00-04:00", "2024-11-05T09:00:00-05:00"],
    "discharged": ["2024-11-02T21:00:00-04:00", "2024-11-03T08:00:00-05:00", "2024-11-05T10:00:00-05:00"],
})


# ---------- local calendar days for timestamps with different offsets ----------

def test_days_between_count_each_timestamps_own_calendar_day():
    # Before 0.18.0 the column was read in UTC, so a same-evening stay (19:00 to 21:00, UTC-4) counted as
    # 1 day: 21:00 is 01:00 UTC the next day.
    days = dst.add_days_between(STAYS, "admitted", "discharged", "los", verbose=False)["los"]
    assert days.tolist() == [0, 1, 0]


def test_age_on_an_evening_timestamp_uses_the_local_date():
    df = pd.DataFrame({"dob": ["1980-11-03", "1990-01-01"],
                       "seen": ["2024-11-02T21:00:00-04:00", "2024-11-05T09:00:00-05:00"]})
    # 21:00 on 2 November local is 3 November in UTC, the birthday; locally it's the day before
    assert dst.add_age_column(df, "dob", as_of="seen", verbose=False)["age"].tolist() == [43, 34]


def test_profile_date_checks_count_local_days():
    # y is the stay in local calendar days. Counted on the local calendar the date check matches it exactly
    # (strength 1.0); read in UTC, evening admissions and discharges got other counts.
    rng = np.random.default_rng(0)
    n = 300
    admitted = pd.Timestamp("2024-10-20 12:00") + pd.to_timedelta(rng.integers(0, 30 * 24, n), unit="h")
    discharged = admitted + pd.to_timedelta(rng.integers(1, 360, n), unit="h")
    def text(ts: pd.Series) -> list[str]:
        local = ts.dt.tz_localize("America/New_York", ambiguous="NaT", nonexistent="shift_forward")
        return [t.isoformat() if pd.notna(t) else None for t in local]
    local_days = (pd.Series(discharged).dt.normalize() - pd.Series(admitted).dt.normalize()).dt.days
    df = pd.DataFrame({"admitted": text(pd.Series(admitted)), "discharged": text(pd.Series(discharged)),
                       "y": local_days.astype(float)})
    df = df.dropna().reset_index(drop=True)
    features = dst.profile(df, charts=False, related=False, target="y", task="regression").target.features
    names = features["column_2"].astype(str)
    check = features[names.str.contains("admitted") & names.str.contains("discharged")]
    assert len(check) == 1 and check["strength"].iloc[0] == pytest.approx(1.0)


def test_to_datetime_columns_says_how_to_get_local_dates(capsys):
    dst.to_datetime_columns(STAYS, ["admitted"])
    assert "tz_convert" in capsys.readouterr().out


# ---------- two-digit years ----------

def test_two_digit_birth_years_are_read_in_the_1900s_when_the_2000s_would_be_in_the_future(capsys):
    # pandas reads 01/02/68 as 2068; before 0.18.0 the age was left missing ("falls after the date")
    df = pd.DataFrame({"dob": ["01/02/68", "05/05/70", "03/03/05"]})
    out = dst.add_age_column(df, "dob", as_of="2024-01-01")
    assert out["age"].tolist() == [55, 53, 18]          # 2005 stays in the 2000s: it's before the as-of date
    assert "two-digit years" in capsys.readouterr().out


def test_to_datetime_columns_notes_two_digit_years(capsys):
    dst.to_datetime_columns(pd.DataFrame({"d": ["01/02/68", "12/31/99", "05/05/70"]}), ["d"])
    assert "two-digit years" in capsys.readouterr().out


# ---------- validate(): the same answer on pandas 2 and 3 ----------

def test_text_vs_number_check_is_a_rule_mistake_on_every_pandas_version():
    # pandas 3 reads text as str (checked as text); pandas 2 as object, which was checked value by value,
    # so the same CSV raised on one version and reported rows on the other
    df = pd.DataFrame({"a": pd.Series(["1", "2"], dtype=object), "b": [1, 2]})
    with pytest.raises(TypeError, match="can't be compared"):
        dst.validate(df, checks={"eq": ("a", "==", "b")}, verbose=False)


def test_truly_mixed_object_columns_are_still_checked_value_by_value():
    df = pd.DataFrame({"a": pd.Series([1, "x", 5], dtype=object), "b": [2, 2, 2]})
    report = dst.validate(df, checks={"a below b": ("a", "<", "b")}, verbose=False)
    assert report.failures()["row"].tolist() == [1, 2]


def test_equality_of_naive_and_time_zone_dates_is_a_rule_mistake():
    df = pd.DataFrame({"a": pd.to_datetime(["2024-01-01"]), "b": pd.to_datetime(["2024-01-01"]).tz_localize("UTC")})
    with pytest.raises(TypeError, match="time zone"):
        dst.validate(df, checks={"eq": ("a", "==", "b")}, verbose=False)
    mixed = pd.DataFrame({"a": pd.Series([pd.Timestamp("2024-01-01")], dtype=object),
                          "b": pd.Series([pd.Timestamp("2024-01-01", tz="UTC")], dtype=object)})
    out = dst.validate(mixed, checks={"eq": ("a", "==", "b")}, verbose=False).failures()
    assert out["reason"].tolist() == ["can't compare dates with and without a time zone"]


# ---------- DateFeatures ----------

def test_date_features_explain_time_zone_mismatches():
    pytest.importorskip("sklearn")
    df = pd.DataFrame({"dob": pd.to_datetime(["1980-05-05"]),
                       "adm": pd.to_datetime(["2024-05-05 10:00"]).tz_localize("America/New_York")})
    with pytest.raises(TypeError, match="with and without a time zone"):
        dst.DateFeatures(columns=[], ages={"age": ("dob", "adm")}).fit(df)


# ---------- small items ----------

@pytest.mark.parametrize("name, expected", [
    ("dob", True), ("DOB", True), ("date_of_birth", True), ("Date of Birth", True), ("PatientDOB", True),
    ("BirthDate", True), ("birthday", True), ("patient_dob", True),
    ("adobe_license", False), ("dobutamine_dose", False), ("doberman", False),   # "dob" inside a word
])
def test_birth_date_columns_are_found_by_whole_name_parts(name, expected):
    from dstoolkit.cleaning import _names_birth_date
    assert _names_birth_date(name) is expected


def test_add_age_column_skips_a_column_that_only_contains_dob():
    # Before 0.18.0 "adobe_license" was picked as the birth date, because it contains "dob"
    df = pd.DataFrame({"adobe_license": ["2020-01-01"], "date_of_birth": ["1980-05-05"]})
    out = dst.add_age_column(df, as_of="2024-01-01", verbose=False)
    assert out["age"].tolist() == [43]
    assert list(out.columns) == ["adobe_license", "date_of_birth", "age"]


def test_missing_values_are_never_outliers_in_nullable_columns():
    df = pd.DataFrame({"n": pd.array([1, 2, 3, None, 100], dtype="Int64")})
    flags = dst.find_outliers(df)
    assert flags["n"].dtype == bool
    assert flags["n"].tolist() == [False, False, False, False, True]


def test_compare_flags_a_column_with_no_reference_values():
    # Before 0.18.0 a reference with no rows gave "stable" and no issue, though nothing was compared
    ref = pd.DataFrame({"x": pd.Series([], dtype=float)})
    cur = pd.DataFrame({"x": np.arange(50.0)})
    row = dst.compare(ref, cur, verbose=False).set_index("column").loc["x"]
    assert row["status"] == "moderate"
    assert "no values in the reference data" in row["issues"]
    blank = pd.DataFrame({"x": pd.Series([np.nan] * 50, dtype=float)})      # all blank: the blanks rule says major
    row = dst.compare(blank, cur, verbose=False).set_index("column").loc["x"]
    assert row["status"] == "major" and "no values in the reference data" in row["issues"]
