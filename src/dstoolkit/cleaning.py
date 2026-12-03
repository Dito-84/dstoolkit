"""Data cleaning: duplicates, missing values, outliers, encoding and scaling.

Each function takes a DataFrame and returns a new one; the input is never
modified. Steps can be used on their own or chained with `clean()`:

    import dstoolkit as dst

    df = dst.remove_duplicates(df)
    df = dst.fill_missing(df, numeric="median")
    df = dst.handle_outliers(df, columns=["fare"], method="iqr", action="cap")
    df = dst.encode_categorical(df, {"sex": "label", "embarked": "onehot"})
    df = dst.normalize(df, {"age": "minmax", "fare": "zscore"})

    # or all at once
    df = dst.clean(df, missing={"numeric": "median"}, outliers={"columns": ["fare"], "action": "cap"})

Column names from exports often carry hidden spaces or line breaks; tidy them first:

    df = dst.clean_column_names(df)             # " Patient Age\n(years) " -> "patient_age_years"

Columns read in as text can be given proper types first:

    df = dst.convert_types(df)                  # yes/no -> True/False, date text -> dates
    df = dst.to_category(df, ["hospital"])      # repeated labels -> pandas category

Pass `verbose=False` to any function to silence its summary message, or use
dst.set_message_output() to send every summary to Python's logging instead.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import pandas as pd

from ._messages import say as _say

NumericFill = Literal["mean", "median", "knn", "zero"]
CategoricalFill = Literal["most_frequent", "missing"]
OutlierMethod = Literal["iqr", "zscore"]
OutlierAction = Literal["remove", "cap"]
UnmatchedLabels = Literal["keep", "missing", "raise"]
Encoding = Literal["onehot", "label"]
Scaling = Literal["minmax", "zscore"]
NameCase = Literal["snake", "pascal", "strip"]
StepOptions = bool | Mapping[str, Any] | None

__all__ = [
    "clean_column_names",
    "to_boolean",
    "to_datetime_columns",
    "to_category",
    "standardize_labels",
    "convert_types",
    "remove_duplicates",
    "fill_missing",
    "find_outliers",
    "handle_outliers",
    "winsorize",
    "log_transform",
    "encode_categorical",
    "normalize",
    "add_age_column",
    "add_days_between",
    "clean",
]

# Dates written as text: 2020-01-31, 2020/1/31, 01/31/2020, 31-1-20, optionally with a time
# (case-insensitive: the text is lower-cased before matching, so ISO 8601's "T" arrives as "t")
DATE_PATTERN = re.compile(r"^\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4})([ T]\d{1,2}:\d{2}.*)?\s*$",
                          re.IGNORECASE)
# A UTC offset or "Z" at the end of a timestamp: 10:00:00-05:00, 10:00+0530, 10:00:00Z
UTC_OFFSET = re.compile(r"\d:\d{2}(?::\d{2}(?:\.\d+)?)?\s*(z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)
OffsetKind = Literal["none", "one", "many", "mixed"]

# Words read as True / False. 1/0 and t/f only count when you name the column,
# because a text column of 0s and 1s is often a count or a code, not a yes/no answer.
TRUE_WORDS = frozenset({"yes", "y", "true"})
FALSE_WORDS = frozenset({"no", "n", "false"})
TRUE_EXPLICIT = TRUE_WORDS | {"1", "t"}
FALSE_EXPLICIT = FALSE_WORDS | {"0", "f"}
BLANK_WORDS = frozenset({"", "n/a", "na", "nan", "none", "null"})

# Dates whose first two parts are day and month in some order (01/02/2020, 31-1-20),
# and dates that start with a four-digit year (2020-01-31), which are always year-month-day
NUMERIC_DATE = re.compile(r"^\s*(\d{1,2})[-/](\d{1,2})[-/]\d{2,4}\b")
TWO_DIGIT_YEAR = re.compile(r"^\s*\d{1,2}[-/]\d{1,2}[-/]\d{2}(?!\d)")    # 01/02/68: pandas picks the century
OFFSET_TAIL = re.compile(r"\s*(z|[+-]\d{2}:?\d{2})$", re.IGNORECASE)
YEAR_FIRST = re.compile(r"^\s*\d{4}[-/]")
DateOrder = Literal["day_first", "month_first", "ambiguous", "conflict", "none"]

DOB_NAME_HINTS = ("dob", "date_of_birth", "dateofbirth", "birth_date", "birthdate", "birthday")

# Names of identifier columns stored as numbers: patient_id, MRN, "zip code", PatientID. Whole words only,
# so "paid" or "valid" don't count. Not "code" on its own: triage_code or admission_type_code are categories
# stored as numbers; a code column that is a numbering (1001, 1002, ...) is still found by its values.
NUMERIC_ID_NAME = re.compile(r"(^|[_\s])(id|zip|zipcode|postal|phone|ccn|npi|mrn|ssn|account)($|[_\s])",
                             re.IGNORECASE)
NUMERIC_ID_CAMEL = re.compile(r"[a-z0-9](Id|ID)$")
ID_MIN_DISTINCT = 50          # a column of whole numbers this distinct...
ID_DISTINCT_SHARE = 0.95      # ...in at least this share of its values...
ID_DENSE_RANGE = 2            # ...and spanning at most twice as many numbers as it has values is a numbering


def _check_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    columns = list(columns)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns not found: {missing}")
    repeated = [c for c in columns if (df.columns == c).sum() > 1]
    if repeated:
        raise ValueError(f"Column name(s) {repeated} appear more than once; rename duplicates first")


def _numeric_columns(df: pd.DataFrame, columns: Iterable[str] | None) -> list[str]:
    """Requested columns (default: every numeric column), checked to be numeric."""
    if columns is None:
        return list(df.select_dtypes(include="number").columns)
    columns = list(columns)
    _check_columns(df, columns)
    not_numeric = [c for c in columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not_numeric:
        raise TypeError(f"Columns must be numeric: {not_numeric}")
    return columns


def _position(df: pd.DataFrame, column: str) -> int:
    """Index of a column; new columns are inserted right after it."""
    loc = df.columns.get_loc(column)
    if not isinstance(loc, int):
        raise ValueError(f"Column name {column!r} appears more than once; rename duplicates first")
    return loc


def _names_birth_date(name: Any) -> bool:
    """dob, date_of_birth, "Birth Date", PatientDOB: a hint as a whole part of the name, so adobe_license or
    dobutamine_dose don't count."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name)).lower()     # PatientDOB -> patient_dob
    text = "_" + "_".join(re.findall(r"[a-z0-9]+", text)) + "_"
    return any(f"_{hint}_" in text for hint in DOB_NAME_HINTS)


def _is_numeric_identifier(series: pd.Series, name: Any = None) -> bool:
    """Whole numbers that label rows rather than measure something: patient or encounter IDs,
    record numbers, ZIP codes stored as numbers. Named like an identifier, or (with more than 50
    values) almost every value distinct and packed into a narrow range, as a numbering is. Their
    averages, outliers and shifts mean nothing."""
    if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    values = series.dropna()
    if values.empty:
        return False
    as_float = values.astype(float)
    if not bool(np.isfinite(as_float).all() and (as_float % 1 == 0).all()):
        return False
    label = str(series.name if name is None else name)
    if label.lower() == "id" or NUMERIC_ID_NAME.search(label) or NUMERIC_ID_CAMEL.search(label):
        return True
    # Unnamed: almost every value distinct AND packed into a narrow range, as numbering is (1001, 1002, ...).
    # Measurements in whole units (costs in dollars) are often distinct too, but spread over a wide range.
    distinct = values.nunique()
    dense = float(as_float.max() - as_float.min()) + 1 <= ID_DENSE_RANGE * distinct
    return bool(distinct > ID_MIN_DISTINCT and distinct >= ID_DISTINCT_SHARE * len(values) and dense)


# ---------- types ----------

def _is_text(series: pd.Series) -> bool:
    return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)


def _normalized(series: pd.Series) -> pd.Series:
    """Lower-case, trimmed text, with blank-like words (N/A, null, ...) turned into missing."""
    text = series.astype("string").str.strip().str.lower()
    return text.mask(text.isin(BLANK_WORDS))


def _columns_to_check(df: pd.DataFrame, columns: Sequence[str] | None) -> tuple[list[str], bool]:
    """(columns, explicit): the named columns, or every text column when none are named."""
    if columns is None:
        return [c for c in df.columns if _is_text(df[c])], False
    columns = list(columns)
    _check_columns(df, columns)
    return columns, True


def _is_yes_no(series: pd.Series) -> bool:
    """True when every non-blank value is a yes/no word (yes/no, y/n, true/false, any case)."""
    if not _is_text(series):
        return False
    present = _normalized(pd.Series(series.dropna().unique(), dtype=object)).dropna()   # each value once
    return bool(len(present) and present.isin(TRUE_WORDS | FALSE_WORDS).all())


def to_boolean(df: pd.DataFrame, columns: Sequence[str] | None = None, verbose: bool = True) -> pd.DataFrame:
    """Convert yes/no columns to True/False (pandas' nullable boolean type).

    Matching ignores case and spaces: yes/no, y/n and true/false. Blank cells and
    words like "N/A" or "null" become missing values.

    columns: the columns to convert. Default: every text column whose values are
             ALL yes/no words; any other column is left exactly as it was. When you
             name columns, 1/0 and t/f also count, and a column with any other value
             raises an error instead of being guessed at.
    """
    targets, explicit = _columns_to_check(df, columns)
    true_words, false_words = (TRUE_EXPLICIT, FALSE_EXPLICIT) if explicit else (TRUE_WORDS, FALSE_WORDS)

    result = df.copy()
    converted = []
    for col in targets:
        if pd.api.types.is_bool_dtype(result[col]):
            continue
        values = _normalized(result[col])
        present = values.dropna()
        if present.empty:
            continue
        unknown = sorted(set(present) - true_words - false_words)
        if unknown:
            if explicit:
                raise ValueError(f"{col!r} has values that aren't yes/no: {unknown[:5]}")
            continue
        result[col] = values.map(lambda v: v in true_words if isinstance(v, str) else pd.NA).astype("boolean")
        converted.append(col)
    _say(verbose, f"Converted to True/False: {', '.join(map(str, converted))}." if converted
         else "No yes/no columns to convert.")
    return result


def _date_order(text: pd.Series) -> tuple[DateOrder, list[str]]:
    """Which way round day and month are written in dates like 01/02/2020.

    A first part above 12 can only be a day (13/02/2020), a second part above 12
    only a day written month-first (02/13/2020). Returns the order and, for a
    column that has both, one example of each.
    """
    present = text.dropna().reset_index(drop=True)      # by position, so repeated row labels are fine
    parts = present.str.extract(NUMERIC_DATE).dropna()
    if parts.empty:
        return "none", []
    first, second = parts[0].astype(int), parts[1].astype(int)
    day_first, month_first = first > 12, second > 12
    if day_first.any() and month_first.any():
        first_example, second_example = day_first[day_first].index[0], month_first[month_first].index[0]
        return "conflict", [str(present.iloc[first_example]), str(present.iloc[second_example])]
    if day_first.any():
        return "day_first", []
    if month_first.any():
        return "month_first", []
    return "ambiguous", []


def _offset_kind(text: pd.Series) -> tuple[OffsetKind, list[str]]:
    """Whether date text carries UTC offsets: "none", "one" (a single offset), "many"
    (different offsets, such as -05:00 and -04:00 either side of a daylight-saving change),
    or "mixed" (some values have an offset and some don't). For "mixed", one example of each."""
    present = text.dropna()
    if present.empty:
        return "none", []
    found = present.str.extract(UTC_OFFSET)[0]
    has = found.notna()
    if not has.any():
        return "none", []
    if not has.all():
        return "mixed", [str(present[has.to_numpy()].iloc[0]), str(present[~has.to_numpy()].iloc[0])]
    offsets = found.str.lower().str.replace(":", "", regex=False).replace({"z": "+0000"})
    return ("one" if offsets.nunique() == 1 else "many"), []


def _parse_dates(text: pd.Series, dayfirst: bool, format: str | None = None,
                 offsets: OffsetKind | None = None) -> pd.Series:
    """Parse normalized date text into dates, never swapping day and month.

    Dates that start with a four-digit year are always read year-month-day
    (pandas would read 2020-01-02 as 1 February when dayfirst=True). Other dates
    are read in the given order, and a value that contradicts it (13/02/2020 read
    month-first) becomes missing instead of being quietly read the other way round.
    Timestamps with different UTC offsets are read as UTC (the same instants, one time
    zone); callers check _offset_kind() first (and may pass its answer as `offsets`)
    and never pass a "mixed" column.
    Works by position, so repeated row labels are fine; the result keeps the labels.
    """
    labels = text.index
    text = text.reset_index(drop=True)
    utc = (offsets if offsets is not None else _offset_kind(text)[0]) == "many"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        if format:
            parsed = pd.to_datetime(text, errors="coerce", format=format, utc=utc)
            return parsed.set_axis(labels)
        year_first = text.str.match(YEAR_FIRST).fillna(False).astype(bool)
        pieces = []
        if year_first.any():
            pieces.append(pd.to_datetime(text[year_first], errors="coerce", format="mixed", utc=utc))
        rest = text[~year_first]
        if len(rest):
            parsed = pd.to_datetime(rest, errors="coerce", format="mixed", dayfirst=dayfirst, utc=utc)
            parts = rest.str.extract(NUMERIC_DATE)
            must_be_day = pd.to_numeric(parts[1 if dayfirst else 0], errors="coerce") > 12
            pieces.append(parsed.mask(must_be_day.fillna(False).astype(bool)))
    if not pieces:
        return pd.to_datetime(text, errors="coerce", utc=utc).set_axis(labels)
    return pd.concat(pieces).sort_index().set_axis(labels)


def to_datetime_columns(df: pd.DataFrame, columns: Sequence[str] | None = None, min_share: float = 0.95,
                        dayfirst: bool | None = None, format: str | None = None,
                        verbose: bool = True) -> pd.DataFrame:
    """Convert columns of dates stored as text into real dates.

    columns: the columns to convert. Default: text columns where at least
             `min_share` of the values look like dates (2020-01-31, 01/31/2020,
             ...) and parse as dates. Number columns are never converted:
             turning 3 into a date gives 1970-01-01, which is never what you want.
    dayfirst: True reads 01/02/2020 as 1 February, False as 2 January. Default:
              worked out from the data (13/02/2020 can only be day-first), and
              month-first when every day is 12 or less; the summary says so.
              A column that mixes both orders is left alone (or raises, when you
              name it) rather than having some of its dates swapped. With
              dayfirst set, dates that contradict it become missing.
    format: an exact format such as "%Y%m%d", for dates the default reading misses

    Dates that start with the year (2020-01-31) are always read year-month-day.
    Timestamps with different UTC offsets (-05:00 and -04:00 either side of a
    daylight-saving change) are read in UTC; a column where some values have an
    offset and some don't is left alone (or raises, when you name it).
    Values that can't be read as dates become missing; the summary says how many.
    """
    if not 0 < min_share <= 1:
        raise ValueError("min_share must be between 0 and 1")
    targets, explicit = _columns_to_check(df, columns)

    result = df.copy()
    converted, notes, assumed, utc_read = [], [], [], []
    for col in targets:
        series = result[col]
        if pd.api.types.is_datetime64_any_dtype(series):
            continue
        if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            if explicit:
                raise TypeError(f"{col!r} holds numbers, not dates; converting would give 1970-01-01. "
                                f"If they are dates written as numbers (e.g. 20200131), convert the column to "
                                f"text first and pass format='%Y%m%d'.")
            continue
        text = _normalized(series)
        present = text.dropna()
        if present.empty:
            continue
        if not explicit and present.str.match(DATE_PATTERN).mean() < min_share:
            continue
        offsets, offset_examples = _offset_kind(text)
        if offsets == "mixed":
            problem = (f"mixes dates with and without a UTC offset (e.g. {offset_examples[0]!r} and "
                       f"{offset_examples[1]!r}), so the ones without can't be placed in time")
            if explicit:
                raise ValueError(f"{col!r} {problem}. Fix them at the source, or pass format= to read one style "
                                 f"and leave the rest missing.")
            notes.append(f"Left {col!r} as text: it {problem}")
            continue
        order, examples = _date_order(text) if not format else ("none", [])
        if order == "conflict" and dayfirst is None:
            problem = (f"mixes day-first and month-first dates (e.g. {examples[0]!r} and {examples[1]!r}), "
                       f"so some would be read the wrong way round")
            if explicit:
                raise ValueError(f"{col!r} {problem}. Fix them at the source, or pass dayfirst= "
                                 f"or format= to read one style and leave the rest missing.")
            notes.append(f"Left {col!r} as text: it {problem}")
            continue
        if dayfirst is None and order == "ambiguous":
            assumed.append(col)
        parsed = _parse_dates(text, order == "day_first" if dayfirst is None else dayfirst, format, offsets)
        failed = int(parsed[text.notna()].isna().sum())
        if not explicit and 1 - failed / len(present) < min_share:
            continue
        result[col] = parsed
        converted.append(col)
        if offsets == "many":
            utc_read.append(col)
        short = int(present.str.match(TWO_DIGIT_YEAR).sum())
        if short:
            notes.append(f"{short} value(s) in {col!r} have two-digit years, read as 20xx up to "
                         f"{(pd.Timestamp.today().year + 50) % 100:02d} and 19xx after (pandas' rule); "
                         f"check birth dates")
        if failed:
            notes.append(f"{failed} value(s) in {col!r} couldn't be read as dates and are now missing")
    message = (f"Converted to dates: {', '.join(map(str, converted))}." if converted
               else "No date columns to convert.")
    if assumed := [c for c in assumed if c in converted]:
        notes.append(f"Read {', '.join(map(repr, assumed))} as month/day/year because no day was above 12; "
                     f"pass dayfirst=True if they are day/month/year")
    if utc_read:
        notes.append(f"Read {', '.join(map(repr, utc_read))} in UTC: the timestamps carry different UTC offsets "
                     f"(e.g. either side of a daylight-saving change), so one time zone keeps them comparable; "
                     f"convert to local time (.dt.tz_convert('America/New_York'), say) before taking dates, "
                     f"weekdays or calendar days, which in UTC shift for evening times")
    _say(verbose, " ".join([message] + [n + "." for n in notes]))
    return result


def to_category(df: pd.DataFrame, columns: Sequence[str] | None = None, max_unique: int = 50,
                verbose: bool = True) -> pd.DataFrame:
    """Store repeated text labels (hospital, region, status) as pandas' category type.

    Categories use far less memory than text, sort in a fixed order and show up
    as groups in charts and summaries.

    columns: the columns to convert. Default: text columns with at most
             `max_unique` distinct values, where values repeat (fewer distinct
             values than half the rows).
    """
    targets, explicit = _columns_to_check(df, columns)
    result = df.copy()
    converted = []
    for col in targets:
        if isinstance(result[col].dtype, pd.CategoricalDtype):
            continue
        present = result[col].dropna()
        if not explicit and (present.empty or present.nunique() > max_unique
                             or present.nunique() > len(present) / 2):
            continue
        result[col] = result[col].astype("category")
        converted.append(col)
    _say(verbose, f"Converted to category: {', '.join(map(str, converted))}." if converted
         else "No columns to convert to category.")
    return result


def convert_types(df: pd.DataFrame, booleans: bool = True, dates: bool = True, categories: bool = False,
                  verbose: bool = True) -> pd.DataFrame:
    """Give text columns their proper types, using the safe defaults of each step.

    Order: yes/no -> True/False, then date text -> dates, then (optional)
    repeated labels -> category. Categories are off by default because later
    steps that add new values, like fill_missing(categorical="missing"), need
    the "Missing" label to exist as a category first; this function's output
    works with every other dstoolkit step either way.
    """
    result = df
    if booleans:
        result = to_boolean(result, verbose=verbose)
    if dates:
        result = to_datetime_columns(result, verbose=verbose)
    if categories:
        result = to_category(result, verbose=verbose)
    return result


# ---------- labels ----------

def _label_key(value: Any) -> str:
    """How labels are compared: case, surrounding spaces and repeated spaces don't matter."""
    return re.sub(r"\s+", " ", str(value).strip()).lower()


def _standard_spellings(values: pd.Series) -> tuple[list[str], int]:
    """(one spelling per label, how many labels are written more than one way).

    The spelling kept for each label is its most common one. Counts each value
    once, then compares only the distinct spellings, so a column with millions of
    rows but a few thousand distinct values stays fast.
    """
    text = values.dropna().astype(str)
    # most common first; a tie goes to the spelling seen first in the data, so the choice doesn't depend on
    # how a pandas version orders equal counts
    counts = text.value_counts().reindex(pd.unique(text)).sort_values(ascending=False, kind="stable")
    spellings: dict[str, Any] = {}
    seen: Counter[str] = Counter()
    for spelling in counts.index:
        key = _label_key(spelling)
        seen[key] += 1
        spellings.setdefault(key, spelling)
    variants = sum(n > 1 for n in seen.values())
    return sorted(spellings.values(), key=str), variants


def standardize_labels(df: pd.DataFrame, columns: str | Sequence[str],
                       mapping: Mapping[str, str | Sequence[str]] | Sequence[str],
                       unmatched: UnmatchedLabels = "keep", verbose: bool = True) -> pd.DataFrame:
    """Replace the different spellings of a label with one standard spelling.

        dst.standardize_labels(df, "sex", {"Female": ["f", "woman"], "Male": ["m", "man"]})
        dst.standardize_labels(df, "region", ["North", "South"])   # only case and spaces differ

    columns: the text or category column(s) to clean
    mapping: {standard label: the other spellings that mean it}, or a list of
             standard labels when the spellings only differ by case and spaces.
             Matching ignores case and extra spaces, and every standard label
             also matches itself, so "female " and "FEMALE" become "Female".
    unmatched: what to do with a value that matches nothing:
               "keep" (default) leaves it as it is, "missing" makes it missing,
               "raise" stops with an error. The summary always lists them, so
               a value is never changed or dropped without being reported.

    Missing values stay missing. Category columns stay category columns.
    """
    names = [columns] if isinstance(columns, str) else list(columns)
    _check_columns(df, names)
    if unmatched not in ("keep", "missing", "raise"):
        raise ValueError(f'unmatched must be "keep", "missing" or "raise", got {unmatched!r}')
    lookup = _label_lookup(mapping)

    result = df.copy()
    notes = []
    for col in names:
        labels = result.index
        series = result[col].reset_index(drop=True)    # by position, so repeated row labels are fine
        if not (_is_text(series) or isinstance(series.dtype, pd.CategoricalDtype)):
            raise TypeError(f"{col!r} holds {series.dtype} values, not text labels; for 1/0 or "
                            f"yes/no answers use to_boolean()")
        present = series.notna()
        keys = series[present].map(_label_key)
        new = keys.map(lookup)
        no_match = new.isna()
        unknown = series[present][no_match]
        if len(unknown) and unmatched == "raise":
            raise ValueError(f"{col!r} has values that match no label: {_counts(unknown)}")
        values = series.astype(object).copy()
        values[new[~no_match].index] = new[~no_match]
        if unmatched == "missing":
            values[unknown.index] = None
        relabeled = int((values[present].astype(str) != series[present].astype(str)).sum()) \
            - (len(unknown) if unmatched == "missing" else 0)
        if isinstance(series.dtype, pd.CategoricalDtype):
            values = values.astype("category")
        elif pd.api.types.is_string_dtype(series.dtype) and not pd.api.types.is_object_dtype(series.dtype):
            values = values.astype(series.dtype)
        result[col] = values.set_axis(labels)
        note = f"{col!r}: {relabeled} value(s) relabeled"
        if len(unknown):
            what = "made missing" if unmatched == "missing" else "left as they were"
            note += f"; {len(unknown)} matched no label and were {what}: {_counts(unknown)}"
        notes.append(note)
    _say(verbose, "Standardized labels. " + "; ".join(notes) + ".")
    return result


def _label_lookup(mapping: Mapping[str, str | Sequence[str]] | Sequence[str]) -> dict[str, Any]:
    """{normalized spelling: standard label}; mistakes in the mapping raise before any data is read."""
    if isinstance(mapping, str):
        raise TypeError("mapping must be a {standard label: spellings} dict or a list of labels, not one string")
    pairs = mapping.items() if isinstance(mapping, Mapping) else ((label, []) for label in mapping)
    lookup: dict[str, Any] = {}
    for label, spellings in pairs:
        if spellings is None or isinstance(spellings, str):
            spellings = [] if spellings is None else [spellings]
        for spelling in [label, *spellings]:
            key = _label_key(spelling)
            if lookup.get(key, label) != label:
                raise ValueError(f"{spelling!r} is listed for both {lookup[key]!r} and {label!r}")
            lookup[key] = label
    if not lookup:
        raise ValueError("mapping is empty")
    return lookup


def _counts(values: pd.Series, limit: int = 5) -> str:
    counts = values.astype(str).value_counts()
    shown = ", ".join(f"{k!r} ({v})" for k, v in counts.head(limit).items())
    return shown + (f" and {len(counts) - limit} more" if len(counts) > limit else "")


# ---------- duplicates ----------

def _clean_name(name: str, case: NameCase) -> str:
    words = " ".join(name.split())                     # line breaks, tabs, repeated and edge spaces
    if case == "strip":
        return words
    parts = re.findall(r"[0-9A-Za-z]+", words)
    if case == "snake":
        return "_".join(p.lower() for p in parts)
    return "".join(p[:1].upper() + p[1:].lower() for p in parts)


def clean_column_names(df: pd.DataFrame, case: NameCase = "snake", verbose: bool = True) -> pd.DataFrame:
    """Tidy column names: no hidden spaces or line breaks, one consistent style.

    case: "snake" (default) gives "patient_had_a_complication_yes_no";
          "pascal" gives "PatientHadAComplicationYesNo";
          "strip" only removes spaces and line breaks at the edges and collapses
          the ones inside, keeping the wording and punctuation.

    Names that would become empty are named column_1, column_2, ... by position,
    and names that would clash get _2, _3 (never a silent duplicate); a column
    whose name is already clean keeps it. Names that aren't text (e.g. numbers)
    are left alone. Every rename is reported.
    """
    if case not in ("snake", "pascal", "strip"):
        raise ValueError(f'case must be "snake", "pascal" or "strip", got {case!r}')
    new: list[Any] = []
    for i, name in enumerate(df.columns, start=1):
        if not isinstance(name, str):
            new.append(name)
            continue
        new.append(_clean_name(name, case) or f"column_{i}")
    # names that are already clean keep them; a clash renames the other column
    unchanged = [old == nw for old, nw in zip(df.columns, new, strict=True)]
    taken: set[Any] = set()
    final: list[Any] = list(new)
    for i, name in enumerate(new):
        if unchanged[i] and name not in taken:
            taken.add(name)
        else:
            unchanged[i] = False
    for i, name in enumerate(new):
        if unchanged[i]:
            continue
        candidate, n = name, 1
        while candidate in taken:
            n += 1
            candidate = f"{name}_{n}"
        taken.add(candidate)
        final[i] = candidate
    result = df.copy()
    result.columns = pd.Index(final)
    renamed = [(old, nw) for old, nw in zip(df.columns, final, strict=True) if old != nw]
    if renamed:
        shown = "; ".join(f"{old!r} -> {nw!r}" for old, nw in renamed[:5])
        more = f" (and {len(renamed) - 5} more)" if len(renamed) > 5 else ""
        _say(verbose, f"Renamed {len(renamed)} column(s): {shown}{more}.")
    else:
        _say(verbose, "Column names already clean.")
    return result


def remove_duplicates(df: pd.DataFrame, subset: Sequence[str] | None = None,
                      keep: Literal["first", "last"] = "first", verbose: bool = True) -> pd.DataFrame:
    """Drop duplicate rows.

    subset: columns that define a duplicate (default: all columns)
    keep: which copy to keep, 'first' or 'last'
    """
    if subset is not None:
        _check_columns(df, subset)
    result = df.drop_duplicates(subset=subset, keep=keep)   # kept rows keep their row labels
    removed = len(df) - len(result)
    _say(verbose, f"Removed {removed} duplicate row(s)." if removed else "No duplicates found.")
    return result


# ---------- missing values ----------

NUMERIC_FILL = ("mean", "median", "knn", "zero", None)
CATEGORICAL_FILL = ("most_frequent", "missing", None)


def _fill_numeric(series: pd.Series, values: Any) -> tuple[pd.Series, bool]:
    """series.fillna(values); an integer column that would need decimals becomes Float64 (returns True)."""
    if pd.api.types.is_integer_dtype(series.dtype):
        as_float = series.astype("Float64").fillna(values)
        if bool(((as_float % 1) == 0).fillna(True).all()):
            return as_float.astype(series.dtype), False
        return as_float, True
    return series.fillna(values), False


def _fill_keeping_type(series: pd.Series, value: Any) -> pd.Series:
    """series.fillna(value), keeping an object column object: pandas 2 quietly turned an object column of
    numbers into float64 when filling it, pandas 3 doesn't."""
    if not pd.api.types.is_object_dtype(series.dtype):
        return series.fillna(value)
    filled = series.copy()      # not fillna(): on pandas 2 it downcasts object columns (with a FutureWarning)
    filled[series.isna().to_numpy()] = value
    return filled


def _knn_fill(result: pd.DataFrame, targets: list[str], features: list[str],
              n_neighbors: int) -> tuple[pd.DataFrame, list[str]]:
    """Estimate gaps in `targets` from the most similar rows. Returns (estimates, columns left empty).

    Columns are put on the same scale first (centred, divided by their standard
    deviation), so a column with large numbers such as income doesn't decide on
    its own which rows count as similar. Entirely empty columns can't be estimated.
    """
    try:
        from sklearn.impute import KNNImputer
    except ImportError as err:
        raise ImportError("numeric='knn' needs scikit-learn, an optional extra: pip install scikit-learn, "
                          "or install dstoolkit as dstoolkit[sklearn]") from err
    used = [c for c in dict.fromkeys(features + targets) if result[c].notna().any()]
    empty = [c for c in targets if c not in used]
    values = result[used].astype(float)
    centre, spread = values.mean(), values.std(ddof=0).replace(0, 1).fillna(1)
    scaled = KNNImputer(n_neighbors=n_neighbors).fit_transform((values - centre) / spread)
    estimates = pd.DataFrame(scaled, columns=used, index=result.index) * spread + centre
    return estimates, empty


def fill_missing(df: pd.DataFrame, numeric: NumericFill | None = "mean",
                 categorical: CategoricalFill | None = "most_frequent",
                 columns: Sequence[str] | None = None, n_neighbors: int = 5,
                 knn_features: Sequence[str] | None = None,
                 drop_empty_rows: bool = True, verbose: bool = True) -> pd.DataFrame:
    """Fill missing values, with separate methods for numeric and text columns.

    columns: only fill these columns (default: all). Useful for leaving mostly
             empty columns alone rather than inventing values for them.

    numeric: 'mean', 'median', 'knn' (estimate from the n_neighbors most similar
             rows), 'zero', or None to leave numeric gaps alone. An integer
             column whose fill value has decimals is stored as decimals (Float64).
    knn_features: numeric columns used to judge which rows are similar (default:
                  every numeric column). Leave out IDs and the target you plan
                  to predict. The columns being filled are always included.
    categorical: 'most_frequent', 'missing' (fill with the word "Missing"),
                 or None to leave them alone. With 'missing', gaps in True/False
                 columns (from to_boolean) stay missing, since they can't hold text.
                 Gaps in date columns always stay missing: a made-up date (or the
                 word "Missing") would be worse than a blank.
    drop_empty_rows: first drop rows where every value is missing. The rows that
                     remain keep their row labels (the index).
    """
    if numeric not in NUMERIC_FILL:
        raise ValueError(f"numeric must be one of {NUMERIC_FILL}, got {numeric!r}")
    if categorical not in CATEGORICAL_FILL:
        raise ValueError(f"categorical must be one of {CATEGORICAL_FILL}, got {categorical!r}")
    if knn_features is not None:
        knn_features = _numeric_columns(df, knn_features)

    result = df.copy()
    if drop_empty_rows:
        before = len(result)
        result = result.dropna(how="all")
        if len(result) < before:
            _say(verbose, f"Dropped {before - len(result)} completely empty row(s).")

    if columns is not None:
        _check_columns(result, columns)
    targets = list(result.columns) if columns is None else list(columns)
    numeric_all = set(result.select_dtypes(include="number").columns)
    filled = result.isna().sum()
    num_cols = [c for c in targets if c in numeric_all and result[c].isna().any()]
    cat_cols = [c for c in targets if c not in numeric_all and result[c].isna().any()]

    as_decimals: list[str] = []
    left_empty: list[str] = []
    fills: dict[str, Any]
    if num_cols and numeric is not None:
        if numeric == "knn":
            features = (list(knn_features) if knn_features is not None else
                        list(result.select_dtypes(include="number", exclude="timedelta").columns))
            estimates, left_empty = _knn_fill(result, num_cols, features, n_neighbors)
            fills = {col: estimates[col] for col in num_cols if col not in left_empty}
        else:
            fills = {col: {"mean": result[col].mean(), "median": result[col].median(), "zero": 0}[numeric]
                     for col in num_cols}
        for col, value in fills.items():
            result[col], widened = _fill_numeric(result[col], value)
            if widened:
                as_decimals.append(col)

    kept_bool, kept_dates = [], []
    if cat_cols and categorical is not None:
        for col in cat_cols:
            if pd.api.types.is_datetime64_any_dtype(result[col]):
                kept_dates.append(col)
                continue
            if categorical == "missing" and isinstance(result[col].dtype, pd.BooleanDtype):
                kept_bool.append(col)  # True/False columns can't hold the word "Missing"; the gaps stay missing
                continue
            if categorical == "most_frequent":
                mode = result[col].mode(dropna=True)
                if mode.empty:
                    continue  # column is entirely empty; nothing to copy from
                result[col] = _fill_keeping_type(result[col], mode.iloc[0])
            else:
                if isinstance(result[col].dtype, pd.CategoricalDtype) and "Missing" not in result[col].cat.categories:
                    result[col] = result[col].cat.add_categories("Missing")
                result[col] = _fill_keeping_type(result[col], "Missing")

    done = {c: int(filled[c] - result[c].isna().sum()) for c in num_cols + cat_cols}
    done = {c: n for c, n in done.items() if n}
    _say(verbose, "Filled missing values: " + ", ".join(f"{c} ({n})" for c, n in done.items())
         if done else "No missing values filled.")
    if as_decimals:
        _say(verbose, f"Stored {', '.join(map(str, as_decimals))} as decimals (Float64) so the filled values fit.")
    if left_empty:
        _say(verbose, f"Left {', '.join(map(str, left_empty))} empty: there are no values to estimate from.")
    if kept_bool:
        _say(verbose, f"Left gaps in True/False column(s) {', '.join(map(str, kept_bool))} as missing; "
                      f"use categorical='most_frequent' to fill them instead.")
    if kept_dates:
        _say(verbose, f"Left gaps in date column(s) {', '.join(map(str, kept_dates))} as missing.")
    return result


# ---------- outliers ----------

def _bounds(series: pd.Series, method: OutlierMethod, threshold: float | None) -> tuple[float, float]:
    values = series.dropna()
    if method == "iqr":
        threshold = 1.5 if threshold is None else threshold
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        return q1 - threshold * spread, q3 + threshold * spread
    if method == "zscore":
        threshold = 3.0 if threshold is None else threshold
        mean, std = values.mean(), values.std(ddof=0)
        return mean - threshold * std, mean + threshold * std
    raise ValueError(f"method must be 'iqr' or 'zscore', got {method!r}")


def find_outliers(df: pd.DataFrame, columns: Sequence[str] | None = None, method: OutlierMethod = "iqr",
                  threshold: float | None = None) -> pd.DataFrame:
    """True/False table marking outlying values (missing values are never outliers).

    method: 'iqr' (outside threshold x interquartile range, default 1.5) or
            'zscore' (more than threshold standard deviations from the mean, default 3)
    """
    columns = _numeric_columns(df, columns)
    flags = pd.DataFrame(False, index=df.index, columns=columns)
    for col in columns:
        low, high = _bounds(df[col], method, threshold)
        flags[col] = ((df[col] < low) | (df[col] > high)).fillna(False).astype(bool)   # NA in nullable columns
    return flags


def handle_outliers(df: pd.DataFrame, columns: Sequence[str] | None = None, method: OutlierMethod = "iqr",
                    threshold: float | None = None, action: OutlierAction = "remove",
                    verbose: bool = True) -> pd.DataFrame:
    """Remove or cap outliers in numeric columns.

    action: 'remove' drops any row with an outlier in the chosen columns (the
            rows that remain keep their row labels); 'cap' pulls outlying values
            back to the nearest bound and keeps the row.
    See find_outliers() for method and threshold.
    """
    if action not in ("remove", "cap"):
        raise ValueError(f"action must be 'remove' or 'cap', got {action!r}")
    columns = _numeric_columns(df, columns)
    flags = find_outliers(df, columns, method, threshold)

    if action == "remove":
        keep = ~flags.any(axis=1)
        result = df.loc[keep].copy()
        _say(verbose, f"Removed {int((~keep).sum())} row(s) with outliers in {columns}.")
        return result

    result = df.copy()
    for col in columns:
        low, high = _bounds(df[col], method, threshold)
        result[col] = df[col].clip(lower=low, upper=high)
    counts = {c: int(flags[c].sum()) for c in columns if flags[c].any()}
    _say(verbose, "Capped outliers: " + ", ".join(f"{c} ({n})" for c, n in counts.items())
         if counts else "No outliers found.")
    return result


def winsorize(df: pd.DataFrame, columns: Sequence[str] | None = None, lower: float = 0.05,
              upper: float = 0.95, verbose: bool = True) -> pd.DataFrame:
    """Clip each column to its lower and upper percentiles (default 5th and 95th)."""
    if not 0 <= lower < upper <= 1:
        raise ValueError("Need 0 <= lower < upper <= 1")
    columns = _numeric_columns(df, columns)
    result = df.copy()
    for col in columns:
        low, high = df[col].quantile([lower, upper])
        result[col] = df[col].clip(lower=low, upper=high)
    _say(verbose, f"Winsorized {columns} at the {lower:.0%}/{upper:.0%} percentiles.")
    return result


def log_transform(df: pd.DataFrame, columns: Sequence[str], suffix: str = "",
                  verbose: bool = True) -> pd.DataFrame:
    """Apply log(1 + x) to shrink long right tails, such as income or price.

    Values must be greater than -1. With a suffix (e.g. '_log') the result goes
    in a new column and the original is kept.
    """
    columns = _numeric_columns(df, columns)
    result = df.copy()
    for col in columns:
        if (df[col].dropna() <= -1).any():
            raise ValueError(f"Column {col!r} has values <= -1; log(1 + x) is undefined there")
        result[col + suffix] = np.log1p(df[col])
    _say(verbose, f"Log-transformed {columns}.")
    return result


# ---------- encoding ----------

def encode_categorical(df: pd.DataFrame, columns: Mapping[str, Encoding] | Sequence[str],
                       onehot_limit: int = 10, drop_original: bool = False,
                       verbose: bool = True) -> pd.DataFrame:
    """Turn text categories into numbers.

    columns: {column: 'onehot' or 'label'}, or a list of columns to one-hot encode
      - 'onehot' adds one 0/1 column per category (e.g. sex_female, sex_male)
      - 'label' adds a column of integer codes (column_label), in numeric order
        when the categories are all numbers (1, 2, 10), otherwise alphabetical;
        missing values stay missing
    onehot_limit: warn when one-hot encoding would add more columns than this
    drop_original: remove the original text columns after encoding
    """
    if not isinstance(columns, Mapping):
        columns = {c: "onehot" for c in columns}
    _check_columns(df, columns)
    bad = {c: m for c, m in columns.items() if m not in ("onehot", "label")}
    if bad:
        raise ValueError(f"Encoding must be 'onehot' or 'label': {bad}")

    result = df.copy()
    for col, method in columns.items():
        if method == "onehot":
            dummies = pd.get_dummies(df[col], prefix=col, dtype=int)
            if dummies.shape[1] > onehot_limit:
                warnings.warn(f"One-hot encoding {col!r} adds {dummies.shape[1]} columns; "
                              f"consider grouping rare categories first ('label' codes suit tree-based "
                              f"models only, because they imply an order).", stacklevel=2)
            at = _position(result, col) + 1
            for offset, name in enumerate(dummies.columns):
                result.insert(at + offset, name, dummies[name])
        else:
            categories = _category_order(df[col].dropna().unique())
            codes = {cat: i for i, cat in enumerate(categories)}
            result.insert(_position(result, col) + 1, f"{col}_label", df[col].map(codes).astype("Int64"))
            _say(verbose, f"{col} labels: " + ", ".join(f"{k}={v}" for k, v in codes.items()))
    if drop_original:
        result = result.drop(columns=list(columns))
    _say(verbose, "Encoded " + ", ".join(f"{c} ({m})" for c, m in columns.items()) + ".")
    return result


def _category_order(categories: Iterable[Any]) -> list[Any]:
    """Numeric order when every category is a number (grades 1, 2, 10), otherwise alphabetical:
    sorting numbers as text would put 10 before 2."""
    values = list(categories)
    if values and all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
                      for v in values):
        return sorted(values, key=float)
    return sorted(values, key=str)


# ---------- normalization ----------

def normalize(df: pd.DataFrame, columns: Mapping[str, Scaling] | Sequence[str],
              verbose: bool = True) -> pd.DataFrame:
    """Rescale numeric columns.

    columns: {column: 'minmax' or 'zscore'}, or a list of columns to min-max scale
      - 'minmax' rescales to the 0–1 range
      - 'zscore' centres on 0 with a standard deviation of 1
    Missing values stay missing. A column with only one distinct value becomes 0.
    """
    if not isinstance(columns, Mapping):
        columns = {c: "minmax" for c in columns}
    _numeric_columns(df, list(columns))
    bad = {c: m for c, m in columns.items() if m not in ("minmax", "zscore")}
    if bad:
        raise ValueError(f"Normalization must be 'minmax' or 'zscore': {bad}")

    result = df.copy()
    for col, method in columns.items():
        values = df[col].astype(float)
        if method == "minmax":
            spread = values.max() - values.min()
            result[col] = (values - values.min()) / spread if spread else values * 0
        else:
            std = values.std(ddof=0)
            result[col] = (values - values.mean()) / std if std else values * 0
    _say(verbose, "Normalized " + ", ".join(f"{c} ({m})" for c, m in columns.items()) + ".")
    return result


# ---------- derived columns ----------

def add_age_column(df: pd.DataFrame, dob_column: str | None = None,
                   as_of: str | pd.Timestamp | None = None, name: str = "age",
                   verbose: bool = True) -> pd.DataFrame:
    """Add age in completed years, calculated from a date-of-birth column.

    dob_column: column holding birth dates; if omitted, the first column whose
                name looks like a birth date (dob, date_of_birth, birthday, ...)
    as_of: date to measure age at (default: today). Can also be the name of a
           date column, e.g. an admission date, to get age at that event.

    Dates written as text are read the same way as to_datetime_columns(): day
    and month are never swapped, and a column mixing both orders raises an error.
    Ages are left missing when a date can't be read or the birth date comes
    after the as_of date; the summary says how many.
    """
    if dob_column is None:
        candidates = [c for c in df.columns if _names_birth_date(c)]
        if not candidates:
            raise KeyError("No date-of-birth column found; pass dob_column=")
        dob_column = candidates[0]
    _check_columns(df, [dob_column])

    dob, dob_unread = _read_dates(df[dob_column], dob_column)
    if isinstance(as_of, str) and as_of in df.columns:
        ref, ref_unread = _read_dates(df[as_of], as_of)
    else:
        ref = pd.Series(pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.today().normalize(),
                        index=df.index)
        ref_unread = 0
    # 01/02/68 is read as 2068 (pandas picks the century); a birth date can't be after the date it's
    # measured on, so a two-digit year that would be is read a century earlier
    short_years = 0
    if not pd.api.types.is_datetime64_any_dtype(df[dob_column]):
        two_digit = df[dob_column].astype("string").str.match(TWO_DIGIT_YEAR).fillna(False).to_numpy(dtype=bool)
        later = two_digit & (_naive(dob) > _naive(ref)).fillna(False).to_numpy(dtype=bool)
        if later.any():
            dob = dob.mask(later, dob - pd.DateOffset(years=100))
            short_years = int(later.sum())

    before_birthday = (ref.dt.month < dob.dt.month) | ((ref.dt.month == dob.dt.month) & (ref.dt.day < dob.dt.day))
    age = (ref.dt.year - dob.dt.year - before_birthday.astype(int)).astype("Int64")
    born_later = int((age < 0).sum())
    age = age.mask(age < 0)

    result = df.copy()
    if name in result.columns:
        result[name] = age
        message = f"Updated {name!r} from {dob_column!r}."
    else:
        result.insert(_position(result, dob_column) + 1, name, age)
        message = f"Added {name!r} from {dob_column!r}."
    if short_years:
        message += (f" Read {short_years} birth date(s) with two-digit years in the 1900s, since the 2000s "
                    f"would be after the date age is measured at.")
    problems = [f"{n} {what}" for n, what in (
        (dob_unread, "birth date(s) couldn't be read"),
        (ref_unread, f"{as_of!r} date(s) couldn't be read"),
        (born_later, "birth date(s) fall after the date age is measured at"),
    ) if n]
    if problems:
        message += f" Ages left missing: {'; '.join(problems)}."
    _say(verbose, message)
    return result


def add_days_between(df: pd.DataFrame, start: str, end: str, name: str | None = None,
                     allow_negative: bool = False, verbose: bool = True) -> pd.DataFrame:
    """Add the number of days from one date column to another, e.g. length of stay.

    start, end: date columns (or date text); the result is end minus start in
                whole calendar days, so a same-day discharge is 0
    name: the new column (default: "days_<start>_to_<end>"); placed after end
    allow_negative: by default an end before its start (a discharge dated
                    before its admission) is a data error, so it's left missing
                    and counted. Pass True when negative gaps are meaningful.

    Dates with a time zone are counted on their local calendar, so a
    daylight-saving change never adds or loses a day. Dates written as text are
    read the same way as to_datetime_columns(): day and month are never swapped,
    and a column mixing both orders raises an error.
    Blank or unreadable dates give a missing result; the summary says how many
    couldn't be read. For a model, use DateFeatures(intervals=...,
    interval_unit="calendar_days"), which counts the same way inside a
    scikit-learn Pipeline (its default, "days", keeps fractions of a day).
    """
    _check_columns(df, [start, end])
    if start == end:
        raise ValueError("start and end must be different columns")
    name = name or f"days_{start}_to_{end}"

    first, first_unread = _read_dates(df[start], start)
    last, last_unread = _read_dates(df[end], end)
    days = _calendar_days(first, last)
    backwards = 0 if allow_negative else int((days < 0).sum())
    if backwards:
        days = days.mask(days < 0)

    result = df.copy()
    if name in result.columns:
        result[name] = days
        message = f"Updated {name!r}: days from {start!r} to {end!r}."
    else:
        result.insert(_position(result, end) + 1, name, days)
        message = f"Added {name!r}: days from {start!r} to {end!r}."
    problems = [f"{n} {what}" for n, what in (
        (first_unread, f"{start!r} date(s) couldn't be read"),
        (last_unread, f"{end!r} date(s) couldn't be read"),
        (backwards, f"{end!r} date(s) fall before {start!r}"),
    ) if n]
    if problems:
        message += f" Left missing: {'; '.join(problems)}."
    _say(verbose, message)
    return result


def _naive(dates: pd.Series) -> pd.Series:
    """Local wall-clock times without a time zone, so naive and time-zone-aware dates can be compared."""
    return dates.dt.tz_localize(None) if isinstance(dates.dtype, pd.DatetimeTZDtype) else dates


def _local_dates(dates: pd.Series) -> pd.Series:
    """Midnight of each date on its own calendar: dates with a time zone keep their local wall-clock
    date, so a daylight-saving change (a 23- or 25-hour day) can't shift a count of days."""
    if isinstance(dates.dtype, pd.DatetimeTZDtype):
        dates = dates.dt.tz_localize(None)
    return dates.dt.normalize()


def _calendar_days(start: pd.Series, end: pd.Series) -> pd.Series:
    """Whole calendar days from start to end (same day = 0), as nullable integers."""
    return (_local_dates(end) - _local_dates(start)).dt.days.astype("Int64")


def _read_dates(series: pd.Series, name: Any) -> tuple[pd.Series, int]:
    """(dates, how many non-blank values couldn't be read) for a date or date-text column, for calendar work.

    Timestamps with different UTC offsets keep their own local date and time (the offset is dropped):
    in UTC, an admission at 19:00 and a discharge at 21:00 on the same evening (UTC-4) fall on two
    different days."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series, 0
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        raise TypeError(f"{name!r} holds numbers, not dates; converting would give 1970-01-01")
    text = _normalized(series)
    offsets, offset_examples = _offset_kind(text)
    if offsets == "mixed":
        raise ValueError(f"{name!r} mixes dates with and without a UTC offset (e.g. {offset_examples[0]!r} and "
                         f"{offset_examples[1]!r}); fix them at the source first")
    order, examples = _date_order(text)
    if order == "conflict":
        raise ValueError(f"{name!r} mixes day-first and month-first dates (e.g. {examples[0]!r} and "
                         f"{examples[1]!r}); convert it with to_datetime_columns(dayfirst=...) first")
    if offsets == "many":
        text, offsets = text.str.replace(OFFSET_TAIL, "", regex=True), "none"
    dates = _parse_dates(text, dayfirst=order == "day_first", offsets=offsets)
    return dates, int((text.notna() & dates.isna()).sum())


# ---------- pipeline ----------

def clean(df: pd.DataFrame, types: StepOptions = None, duplicates: StepOptions = True, missing: StepOptions = None,
          outliers: StepOptions = None, encode: StepOptions = None, scale: StepOptions = None,
          verbose: bool = True) -> pd.DataFrame:
    """Run the cleaning steps in a sensible order and return a new DataFrame.

    Order: types -> duplicates -> missing values -> outliers -> encoding -> normalization.
    Only exact duplicate rows are removed by default; every other step runs
    only when you ask for it, because filling gaps or changing values should be
    a choice, not a side effect (filling an ID column with its mean, say).
    Each argument is True (use defaults), False/None (skip), or a dict of options
    passed to the matching function, for example:

        clean(df,
              missing={"numeric": "median"},
              outliers={"columns": ["fare"], "action": "cap"},
              encode={"columns": {"sex": "label"}},
              scale={"columns": {"age": "minmax"}})
    """
    def opts(value: StepOptions) -> dict[str, Any]:
        if value is True:
            return {}
        assert isinstance(value, Mapping)
        return dict(value)

    for step, value in (("encode", encode), ("scale", scale)):
        if value is True or (value and "columns" not in value):
            raise ValueError(f"{step} needs the columns to process, e.g. {step}={{'columns': {{...}}}}")

    result = df
    if types:
        result = convert_types(result, verbose=verbose, **opts(types))
    if duplicates:
        result = remove_duplicates(result, verbose=verbose, **opts(duplicates))
    if missing:
        result = fill_missing(result, verbose=verbose, **opts(missing))
    if outliers:
        result = handle_outliers(result, verbose=verbose, **opts(outliers))
    if encode:
        result = encode_categorical(result, verbose=verbose, **opts(encode))
    if scale:
        result = normalize(result, verbose=verbose, **opts(scale))
    return result
