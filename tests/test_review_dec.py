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


# ---------- second scan ----------

@pytest.mark.parametrize("chart", ["show_histogram", "show_distribution", "show_density", "show_distribution_profile"])
@pytest.mark.parametrize("values", [[np.nan] * 5, [], [1.0]])
def test_charts_explain_when_there_is_nothing_to_draw(chart, values):
    # Before 0.18.0: KeyError: 0, "zero-size array to reduction operation" or SciPy's "dataset input should have
    # multiple elements"
    pytest.importorskip("matplotlib")
    series = pd.Series(values, dtype=float, name="x")
    if values == [1.0] and chart in ("show_histogram", "show_distribution"):
        assert getattr(dst, chart)(series) is not None                 # one value is a histogram
        return
    with pytest.raises(ValueError, match="needs at least"):
        getattr(dst, chart)(series)


@pytest.mark.parametrize("chart", ["show_histogram", "show_distribution", "show_density", "show_distribution_profile",
                                   "show_eda_table"])
def test_charts_draw_true_false_as_1_and_0(chart):
    pytest.importorskip("matplotlib")
    assert getattr(dst, chart)(pd.Series([True, False, True, True] * 5, name="flag")) is not None


def test_charts_point_text_to_show_counts():
    pytest.importorskip("matplotlib")
    with pytest.raises(TypeError, match="show_counts"):
        dst.show_histogram(pd.Series(["a", "b", "a"], name="ward"))
    with pytest.raises(ValueError, match="no values to count"):
        dst.show_counts(pd.Series([], dtype=object, name="ward"))


def test_fit_line_needs_two_different_x_values_on_every_scipy_version():
    with pytest.raises(ValueError, match="two different x values"):
        dst.fit_line(pd.Series([1.0] * 10), pd.Series(np.arange(10.0)))


def test_category_encoder_groups_rare_values_of_a_category_column():
    # Before 0.18.0: "Cannot setitem on a Categorical with a new category (Other)", even on the training data,
    # so a pipeline() script failed on columns stored as category (e.g. after dst.to_category())
    pytest.importorskip("sklearn")
    r = np.random.default_rng(7)
    train = pd.DataFrame({"ward": pd.Categorical(r.choice(list("ABCDEFG"), 200, p=[.5, .2, .1, .1, .05, .03, .02]))})
    encoder = dst.CategoryEncoder({"ward": "label"}, min_frequency=0.05).fit(train)
    assert set(encoder.transform(train)["ward_label"].dropna()) <= set(range(len(encoder.categories_["ward"])))
    new = pd.DataFrame({"ward": pd.Categorical(["A", "Z", None])})
    out = dst.CategoryEncoder(["ward"], min_frequency=0.05).fit(train).transform(new)
    assert out["ward_Other"].tolist() == [0, 1, 0]          # the unseen "Z" joins "Other"; a blank is 0 everywhere


def test_notes_under_true_false_values_are_found():
    r = np.random.default_rng(8)
    n = 60
    df = pd.DataFrame({"flag": pd.Series([True, False] * (n // 2) + ["Totals"], dtype=object),
                       "x": [*r.random(n), np.nan], "z": [*r.random(n), np.nan]})
    assert any(s.action == "drop_rows" for s in dst.profile(df, charts=False, related=False).suggestions)


def test_compare_lists_a_repeated_column_once():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    assert dst.compare(df, df, columns=["a", "a"], verbose=False)["column"].tolist() == ["a"]


# ---------- third scan: the same answer on pandas 2 and 3 ----------

def test_tied_spellings_keep_the_one_seen_first():
    # pandas 2 and 3 order equal counts differently, so the "most common" spelling of a tie (and so the
    # cleaned values) depended on the pandas version
    df = pd.DataFrame({"sex": ["female", "FEMALE", "Male", "FEMALE", "female", "Male"]})
    report = dst.profile(df, charts=False, related=False)
    labels = next(s for s in report.suggestions if s.action == "standardize").options["labels"]
    assert list(labels) == ["Male", "female"]                   # "female" and "FEMALE" tie at 2; "female" is first
    from dstoolkit.cleaning import _standard_spellings
    other_order = pd.Series(["FEMALE", "female", "Male", "female", "FEMALE", "Male"])
    assert _standard_spellings(other_order)[0] == ["FEMALE", "Male"]          # here "FEMALE" comes first


def test_new_values_with_equal_counts_are_listed_in_value_order():
    ref = pd.DataFrame({"code": ["A"] * 40})
    cur = pd.DataFrame({"code": ["A"] * 20 + ["Q", "B", "M", "Q", "B", "M"] * 2})
    row = dst.compare(ref, cur, verbose=False).set_index("column").loc["code"]
    assert row["new_categories"] == ["B", "M", "Q"]


def test_filling_an_object_column_keeps_it_object():
    # pandas 2 turned this column into float64 while filling it; pandas 3 kept it object
    df = pd.DataFrame({"v": pd.Series([3.5, None, 3.5, 2, 3.5], dtype=object), "x": [1.0, 2, 3, 4, 5]})
    out = dst.fill_missing(df, verbose=False)
    assert out["v"].dtype == object and out["v"].tolist() == [3.5, 3.5, 3.5, 2, 3.5]
    pytest.importorskip("sklearn")
    filled = dst.MissingFiller().fit(df).transform(df)
    assert filled["v"].dtype == object
