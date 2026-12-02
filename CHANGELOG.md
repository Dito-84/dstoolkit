# Changelog

Every user-facing change, newest first. Dates (UTC) are when the GitHub release (and, from 0.15.2, the PyPI upload) was published; versions without a date were never released on their own.

**Versions and deprecations.** dstoolkit is before 1.0, so a minor version (0.17.0) may change behaviour, and each one says what changed under **Changed**; patch versions (0.16.1) only fix bugs or speed things up. A function that's going away first gives a `DeprecationWarning` for at least one minor version, with what to use instead, and is listed under **Deprecated**. The validation rule format stays experimental until 1.0.

## 0.18.0 (unreleased)

- **Fixed: column names can't become code in `pipeline()` scripts.** Names were written into the script's comments as they were, so a name with a line break (common in exports) ended the comment and the rest of the name became a line of Python: a script that fails, or, from a crafted file, code that runs when you run the starter script. Names with line breaks or other control characters are now written as Python literals in comments. `code()` (which the browser app runs) already quoted every name. `code()` and `pipeline()` also check that `df_name=` is a Python variable name.
- **Fixed: the generated notes-row drop removes only the notes.** `code()` and `pipeline()` wrote `df.drop(index=[...])`, which also dropped any data row sharing a notes row's label (after `pd.concat()` without `ignore_index=True`). They now write `df.iloc[:-n]`, by position, as `profile()` itself has done since 0.16.1.
- **Fixed: the browser app's downloadable script reads the file the way the app did.** The app reads CSVs with the delimiter it detects, `skipinitialspace=True` and a utf-8 / cp1252 / latin-1 fallback, but the script used plain `pd.read_csv(name)`: semicolon and tab files came out as one column and Windows-encoded files raised `UnicodeDecodeError`, so the script failed where the app had worked. It now passes the same `sep=`, `encoding=` and `skipinitialspace=`.
- **Fixed: calendar days for timestamps with different UTC offsets.** A column that spans a daylight-saving change (`-04:00` and `-05:00`) is read in UTC, so an admission at 19:00 and a discharge at 21:00 the same evening (UTC-4) fell on different UTC days: `add_days_between()` gave 1 day instead of 0, and `add_age_column()` and `profile(target=...)`'s date checks counted the same way. They now keep each timestamp's own local date. `to_datetime_columns()` still returns UTC (the same instants in one time zone), and its message now says to convert to local time before taking dates, weekdays or calendar days.
- **Fixed: two-digit birth years.** pandas reads `01/02/68` as 2068, so `add_age_column()` left those ages missing as "born after the date". A two-digit year that would put the birth after the date it's measured on is now read in the 1900s, and the summary says how many. `to_datetime_columns()` notes two-digit years (it doesn't change them).
- **Changed: `validate()` checks treat text the same on pandas 2 and 3.** pandas 3 reads text as `str` and pandas 2 as `object`, which checks looked at value by value, so a check comparing a text column with a number column raised a `TypeError` on pandas 3 but reported every row on pandas 2. An object column holding only text now counts as text on both, so it's a mistake in the check on both (as already documented); object columns that really mix types are still checked value by value.
- **Fixed: clearer errors for dates with and without a time zone.** An `==` / `!=` check between a naive and a time-zone date column reported every row as "is false"; it now raises the same "give both a time zone or neither" error as `<` and `>=`, and value-by-value checks give that reason. `DateFeatures(intervals=..., ages=...)` raises a clear error at `fit()` instead of pandas' "Invalid comparison".
- **Fixed: no pandas 2 `FutureWarning` in `profile(target=...)` when the only features are dates** (a concatenation with an empty table, whose result dtypes change in pandas 3).
- **Fixed: `add_age_column()` finds the birth date by whole name parts.** A hint such as `dob` matched inside other words, so `adobe_license` (or `dobutamine_dose`) could be picked as the birth date. `dob`, `date_of_birth`, `Date of Birth`, `PatientDOB` and `BirthDate` still are. `profile()` and `pipeline()` use the same rule for dates of birth.
- **Fixed: `find_outliers()` marks missing values `False` in nullable columns.** `Int64` and `Float64` columns gave `<NA>` for blanks, though missing values are never outliers; the result is now plain True/False.
- **Fixed: `compare()` flags a column with no reference values.** A column empty in the reference but filled in the new data was "stable" with no issue, though nothing could be compared. It's now at least "moderate", with the issue "no values in the reference data, so nothing to compare with".
- The browser app's deploy workflow gives write access to GitHub Pages only to the job that publishes, not to the job that builds the app.
- **Fixed: `CategoryEncoder(min_frequency=...)` works on category columns.** Grouping rare values into "Other" raised "Cannot setitem on a Categorical with a new category" on any pandas `category` column, even on the training data, so a `pipeline()` script failed on columns stored as category (for example after `to_category()`).
- **Fixed: clear errors from the chart functions.** `show_histogram()`, `show_distribution()`, `show_density()` and `show_distribution_profile()` failed with `KeyError: 0`, "zero-size array to reduction operation" or SciPy's "dataset input should have multiple elements" on an empty, all-blank or (for densities) one-value Series; they now say how many values they need. True/False series are drawn as 1/0, text points to `show_counts()`, and `show_counts()` on an empty Series says there's nothing to count.
- **Fixed: `fit_line()` with every x the same raises the same error on every SciPy version** (some returned NaN slopes silently, others raised).
- Notes rows under a True/False column are found, and `compare(columns=[...])` lists a repeated column once.
- **Fixed: the same cleaning on pandas 2 and 3 when counts tie.** `standardize_labels()` suggestions in `profile()` keep each label's most common spelling, but pandas 2 and 3 order equal counts differently, so a tie ("female" ×2, "FEMALE" ×2) picked a different spelling, and different cleaned values, depending on the pandas version. A tie now goes to the spelling seen first in the data. New values in `compare()` with equal counts are listed in value order.
- **Fixed: `fill_missing()` and `MissingFiller` keep object columns object.** On pandas 2, filling an object column that holds numbers quietly turned it into `float64` (with a pandas `FutureWarning`); pandas 3 kept it object. Both now keep it.
- **Changed: whole-number columns named `*_code` are no longer identifiers by name.** `triage_code`, `admission_type_code` and similar columns are categories stored as numbers, but the word "code" made them identifiers: `compare()` skipped their distribution (a completely flipped triage mix was "stable"), `profile()` gave them no advice, and `pipeline()` left them out of the features, even as the strongest predictor. They're now compared and modelled like other numbers. ZIP and postal codes are still identifiers by name (`zip`, `zipcode`, `postal`), and a code column that is a numbering (1001, 1002, ...) is still found by its values.
- **Changed: sparse rows at the end of a file are only notes if they read like notes.** Rows were called notes when they were nearly empty, so the newest records of a file sorted by date, still incomplete (an ID and a date, results pending), got a "high" suggestion to drop them, which the browser app ticks by default. A trailing row now also needs text that doesn't look like its column's data: words under numbers or dates ("Totals", "Source: ..."), or a sentence among short labels. A single word in a column of names isn't treated as a note.
- **Changed: `compare()` judges text identifiers on the reference data.** A text column with more than `max_categories` distinct values (at least 20% distinct) was judged on each side separately, so a reference of 500 UUIDs and a new batch of 30 gave "major: type changed: identifier or free text → category" on every small upload. If the reference reads it as an identifier, the new batch's IDs now are too, the same way whole-number IDs already worked. The other way round is still a type change: a code column with 3 values in the reference that receives 500 distinct values is "major". Large batches and columns whose kind matches on both sides give the same output as before (the recorded-output test is unchanged).

## 0.17.1 (unreleased)

- **Fixed: `compare(identifiers=[...])` is honoured for text IDs in a small batch.** A text column is read as an identifier when it has more than `max_categories` distinct values, so 500 UUIDs in the reference were an identifier but 30 in a new batch were categories, and the column was "major: type changed" even when you named it in `identifiers=`. A text column you name is now an identifier on both sides; numbers turning into text in an identifier column are still a type change. With default arguments nothing changes, which a new test checks against output recorded on 0.17.0, including a UUID column.
- **Docs:** [docs/design-decisions.md](docs/design-decisions.md) covers 0.16 and 0.17: time zones and daylight saving (new entry 4), row labels that repeat, whole-number identifiers and PSI smoothing in the drift entry, matplotlib staying out of the import, the deprecation policy, and how releases reach PyPI (new entry 16). The README's summary adds a line on releases.

## 0.17.0 (2026-11-10)

Changes in behaviour, from the November architecture review. Upgrade notes are marked **Changed**.

- **Changed: `compare()` no longer reports a new batch of IDs as drift.** Whole numbers that label rows (named like an ID, such as `patient_id`, `mrn` or `PatientID`, or almost every value distinct and numbered in a narrow range, such as 1001, 1002, ...) now get only the type and blank checks, like text identifiers. Before, every new batch of patient numbers was "major" (PSI 8.3 in the tests), so an alert on major drift fired on every upload. New `identifiers=[...]` names them yourself and turns the automatic check off (`[]` compares every number column).
- **Changed: `profile()` gives numeric IDs no fill, outlier or log advice.** A `patient_id` stored as numbers with a few blanks used to get "fill with the mean", the very guess dstoolkit is meant never to make. It now gets a note to leave it out of models (or pass it as `group=`), and `pipeline()` leaves it out under "identifiers or free text". `ColumnProfile.identifier` says which columns these are. Costs or other measurements in whole units aren't affected: they're spread over a wide range.
- **Changed: label codes follow numeric order for numbers.** `encode_categorical(..., "label")` and `CategoryEncoder` gave grades 1, 2, 10 the codes 0, 2, 1, because they sorted the numbers as text; now 0, 1, 2. Text categories stay alphabetical.
- **Changed: PSI for brand-new or vanished values is set by the data.** `compare()` used to stand in 0.0001 for an empty bin, so a new category's PSI (9.48 for "ER" in the hospital demo) mostly reflected that constant. Half a row is now added to every bin (Jeffreys smoothing), so the number depends on how many rows there are: 8.49 for "ER", 6.60 for the HbA1c unit change. No status in the demo or the tests changed.
- **New: `DateFeatures(..., interval_unit="calendar_days")`** counts intervals in whole calendar days, the same as `add_days_between()` (dates with a time zone on their local calendar). The default, `"days"`, still gives elapsed days with fractions: 23:00 to 01:00 the next day is 0.083, not 1. `add_days_between()`'s docstring said `DateFeatures(intervals=...)` "does the same", which it didn't.
- `compare(columns=...)` accepts any column labels, not only text (the type hint said `str`).
- **Deprecated: `drop_nulls()` and `add_passed()`.** They're one line of pandas (`data.dropna()`, `df.assign(Passed=df["Grade"] >= 60)`) left from the earliest coursework version, and now give a `DeprecationWarning` saying so. They'll be removed in 0.18.0 or later. `show_eda()` stays. The `Toolkit_on_Titanic_Data` notebook uses pandas instead.
- **README:** a first screen that says what dstoolkit catches, with evidence from the demos, badges for the PyPI version, Python versions and license, a link to try the browser app, and a diagram of where it fits in a cloud pipeline. This CHANGELOG now has release dates and a short versioning and deprecation policy.

## 0.16.1 (2026-11-09)

Fixes from the November architecture review: dates as they arrive in real exports, a faster `profile()`, and tidier packaging.

- **Timestamps with different UTC offsets are read in UTC.** A US export that spans a daylight-saving change has `-05:00` and `-04:00` in one column. On pandas 3 that made `to_datetime_columns()`, `convert_types()`, `clean(types=True)` and `profile()` stop with "Mixed timezones detected"; on pandas 2 the column was left as Python objects that don't sort or subtract reliably. The summary says the column was read in UTC. A column where some timestamps have an offset and some don't is left as text (or raises when you name it), because the ones without can't be placed in time; `profile()` flags it.
- **`add_days_between()` no longer loses a day across a daylight-saving change.** Dates with a time zone are counted on their local calendar: noon on 9 March to noon on 11 March 2024 in New York is 2 days, not 1 (the clocks went forward, so only 47 hours pass). The date checks in `profile(target=...)` count days the same way.
- **ISO 8601 timestamps such as `2024-01-31T10:00:00` are recognised as dates** by `to_datetime_columns()`, `convert_types()` and `profile()`. The text is lower-cased before matching, so the `T` arrived as `t` and the column was left as text.
- **Repeated row labels no longer break cleaning.** After `pd.concat()` without `ignore_index=True`, two rows can share a label. `to_datetime_columns()`, `add_days_between()`, `add_age_column()`, `standardize_labels()`, `associations()` and `profile()` now work by position, and keep the labels. `profile()` drops notes rows at the end of an export by position too, so a data row that shares the notes row's label is no longer dropped with it.
- **`profile()` is about twice as fast on large data.** Checking whether labels are written more than one way compared every row; it now counts the values once and compares only the distinct spellings, and the checks for numbers stored as text and for ID-like digit strings do the same. 1M rows × 16 columns with charts and a target: 40 s → 21 s on the same machine. The answers are unchanged, which the tests check.
- **Type checkers see the transformers.** `dst.Scaler`, `dst.CategoryEncoder`, `dst.MissingFiller`, `dst.OutlierCapper` and `dst.DateFeatures` are still imported on first use (so `import dstoolkit` never needs scikit-learn), but mypy and editors used to see them as `object` and report `"object" not callable`. They now see the real classes, and `dir(dst)` and tab completion list them. A new `tests/typing_usage.py`, checked by mypy in CI, keeps it that way.
- **Clearer `profile()` errors.** Without matplotlib, `profile()` (which draws charts by default) says to install it or pass `charts=False`, instead of a bare `ModuleNotFoundError`. A DataFrame with no rows gets one note saying so, instead of "every value is missing; drop this column" for each column. Column names that look the same in the report and the generated code (`0` and `"0"`) raise an error naming them.
- **Adjusted p-values:** in `associations()` and `compare()`, one missing p-value no longer turns every adjusted p-value into a blank; it stays blank, and the others are adjusted for the tests that gave one.
- **Packaging:** a clearer package description on PyPI. The two tests that read files only in the repository (`.github/`) skip themselves when run from the source distribution. Two tests that relied on `caplog` (which depends on the pytest version when messages print) now read the printed output.

## 0.16.0 (2026-11-07)

- **New: `add_days_between(df, start, end, name)`** adds the whole calendar days from one date column to another, such as length of stay from admission and discharge dates. A time of day doesn't count, so a same-day discharge is 0. An end dated before its start is a data error, so it's left missing and counted in the summary; pass `allow_negative=True` when negative gaps are meaningful (days paid early, say). Text dates are read like `to_datetime_columns()`, never swapping day and month. It's the cleaning-stage partner of `add_age_column`; for a model, `DateFeatures(intervals=...)` does the same inside a pipeline.
- Found by reviewing the last of the earlier drafts (issue #10). The other draft functions were already covered: yes/no to True/False (`to_boolean`), date columns (`to_datetime_columns`), column names (`clean_column_names`), age at admission (`add_age_column(as_of=...)`), notes rows at the end of an export (`profile()`), categories (`to_category`) and counts (`show_counts`).

## 0.15.2 (2026-11-07)

- **Published on PyPI as `pandas-dstoolkit`:** `pip install pandas-dstoolkit`, still imported as `dstoolkit`. PyPI ignores hyphens and dots when comparing names, so `dstoolkit` counted as a copy of an unrelated `ds-toolkit`. A GitHub release now uploads that version automatically through PyPI's trusted publishing (OpenID Connect), so no upload token is stored anywhere. Running the workflow by hand uploads to TestPyPI first, to check a release before making it. The build checks that the release tag matches the version, that the wheel installs and imports on its own (without loading matplotlib), and points the README's links at the release, so the PyPI page shows its images. No code changes.

## 0.15.1 (2026-11-07)

- **`import dstoolkit` no longer loads matplotlib.** The plotting functions and the charts in `profile()` reports import it the first time they draw, so nothing changes in a notebook. `compare()`, `profile(charts=False)`, `validate()` and the cleaning functions now run where matplotlib isn't installed, such as an AWS Lambda zip package, which has a 250 MB limit that pandas, NumPy, SciPy and matplotlib together exceed. Importing is also faster. matplotlib is still a required dependency; a test checks that it stays unloaded until something is drawn.
- **Docs:** a Design decisions section in the README and [docs/design-decisions.md](docs/design-decisions.md), with the reasons, alternatives and costs behind the main choices. The README now links the live browser app.

## 0.15.0 (2026-11-07)

Two problems from real hospital exports, found by reviewing the earlier 2023 drafts.

- **New: `clean_column_names(df, case="snake")`.** It removes hidden spaces and line breaks from column names, then gives every name one style: `"snake"` (`patient_age_years`), `"pascal"` (`PatientAgeYears`) or `"strip"` (spaces only, wording kept). Export headers such as `"Number of THAs Performed \n(0, 1, or 2) "` break `df["..."]` lookups when typed without their hidden characters. Names that would clash get `_2`, `_3` and are never duplicated silently; a column whose name is already clean keeps it; names that would become empty get `column_<position>`; every rename is reported.
- **`profile()` flags messy column names** (spaces at either end, line breaks, double spaces) and suggests `clean_column_names()`. `code()` runs it last, so the steps before it can still use the original names.
- **`profile()` finds notes rows at the end of an export:** trailing rows with at most a fifth of the columns filled, when the rest of the file has almost none like that (at most 50 rows, and 10% of the file; files of 20 rows or more).
  - The column analysis leaves them out, because a "Source: ..." line in an age column makes the column text and adds fake blanks.
  - The first suggestion drops them by row label, and both `code()` and `pipeline()` do that before anything else.
  - Row and missing-cell counts in the overview still describe the file as loaded.

## 0.14.0 (2026-11-03)

- **New: `dst.compare(reference, current)`** checks whether new data still looks like the data a model was built on, one row per column, biggest changes first:
  - **type changes**, such as numbers arriving as text
  - **distribution shift**, as the population stability index (PSI) over the reference's deciles for numbers and over the categories for the rest. Categories under 1% of the reference share one bin, so a long tail of rare codes doesn't look like drift. Moderate from 0.1, major from 0.25.
  - **more or fewer blanks**: moderate from 2 percentage points, major from 10
  - **new values**, such as a new code or a relabelled category: moderate from 2% of new rows, major from 5%. Rarer new values are listed without raising the status.
  - **added and removed columns**

  A Kolmogorov-Smirnov or chi-square p-value, adjusted for testing many columns, is reported but doesn't set the status, because with thousands of rows tiny harmless shifts are "significant". Dates aren't compared, since they're expected to move forward. Identifiers (many values, mostly distinct) only get the type and blank checks. Nothing is changed in either DataFrame.
- **`Hospital_Readmissions`, section 8:** the 2024 admissions against the 2023 ones (all stable), then a batch with a lab unit change, "ER" instead of "Emergency", a new diagnosis code and missing prior-admission counts. All four are flagged as major.

## 0.13.1 (2026-11-03)

- **`pipeline()`'s model no longer overfits.** The generated script now uses gradient boosting with small, slowly learning trees (`learning_rate=0.03, max_iter=200, max_depth=3, min_samples_leaf=40`) instead of scikit-learn's defaults. With the defaults, the hospital demo's risks were overconfident: the riskiest tenth of admissions were predicted 63% and 48% were readmitted, and the safest tenth 1% against 5%. With the new settings each band is within about 2 points, the Brier score falls from 0.145 to 0.135, and ROC AUC rises from 0.71 to 0.75. On the Titanic, ROC AUC is 0.859 (was 0.856).
- **`Hospital_Readmissions` checks whether the risks can be trusted:** out-of-fold risks by band against the actual readmission rate, the Brier score against always guessing the overall rate, what calling the riskiest 10% would catch (53% of them readmitted, 27% of all readmissions), and the default settings for comparison.

## 0.13.0

Dates, done safely: the remaining date limits of 0.12.0.

- **Dates are checked for leaks.** With `profile(target=...)`, each readable date column (as a date) and the days between each pair of dates are tested against the target, and shown in the Target section as date checks. A strength of 0.9 or more flags the date, or for an interval the later of the two dates, as a possible leak, and `pipeline()` leaves it out. Predicting length of stay, `discharged` minus `admitted` is the answer itself; until now the report couldn't see that, because dates weren't tested.
- **Dates of birth become ages.** `DateFeatures(ages={"age_at_admission": ("date_of_birth", "admitted")})` gives the age in completed years on another date; a birth date after that date gives a missing age, not a negative one. `pipeline()` uses it for a column named like a date of birth, measured on `time_column` or the first other date, instead of splitting the birth date into a birth month and weekday. With no other date, the birth date is left out with a comment showing how to add an age before the split.
- **New: `pipeline(time_column="admitted")`** sorts the rows by that date and uses `TimeSeriesSplit`, so each fold trains on earlier rows and tests on later ones: the honest estimate for a model that will predict future cases. With a group column, a returning patient can then appear in both, as happens in practice, and the script says so.
- **No year feature by default in `pipeline()`.** The generated `DateFeatures` step uses month and day of week only: a model that learns from the year is judged on years it has seen, and new data will come from years it hasn't. (`DateFeatures` itself still defaults to year, month and day of week.)
- **Mixed day/month dates: clearer, still not guessed.** The suggestion now counts how many values can only be day-first, how many only month-first, and how many could be either, and suggests resolving them at the source (for example, by which site or system wrote each row). No rule can read the ambiguous ones safely, so dstoolkit still doesn't try.
- The `Hospital_Readmissions` notebook compares grouped folds with a time split.

## 0.12.0 (2026-11-03)

Preparing real-world data for a model: repeated patients, dates, rare codes, informative blanks and leaks you have to declare. Every feature appears in a new demo on made-up hospital data.

- **New notebook: `Hospital_Readmissions`**, on `data/synthetic_admissions.csv`: 4,090 admissions for 1,500 patients, all generated by `data/make_admissions.py` from a fixed seed (no real patients). It predicts 30-day readmission and shows each feature below on the problem it solves: grouped folds for repeated patients, a leak found automatically (`readmission_cost`, blank unless readmitted), a leak declared with `after_outcome=` (a follow-up call 30 days later), a flag for lab tests that weren't ordered, rare diagnosis codes grouped into "Other", the length of stay from two dates, and saving and reloading the fitted model.
- **New: `profile(..., target=..., after_outcome=[...])`** marks columns you know were recorded after the outcome, such as a discharge disposition or a follow-up code. They're treated as leaks even when the statistics miss them, and `pipeline()` leaves them out under their own comment. On the Titanic, `body` only exists for people who died, but its blanks show only V = 0.25.
- **New: "was missing" flags.** `MissingFiller(add_indicator=True)` or `add_indicator=[columns]` adds a 0/1 `<column>_missing` column before filling, so a blank that carries signal isn't lost. `report.pipeline(missing_flags=[...])` adds the flags you choose. They're never added by default, and flagging a possible leak raises an error.
- **New: repeated identifiers.** An ID column whose values repeat gets a warning: with several rows per patient or customer, a random split puts the same one in training and test data, and scores look better than they'll be on new people. The column must be named like an ID or be mostly unique text, and columns suggested for dropping are skipped. **`profile(..., group="patient_id")`** makes `pipeline()` split by that column (`StratifiedGroupKFold` for classes, `GroupKFold` otherwise) and leave it out of the features. In the tests, patients told apart only by a meaningless score reach ROC AUC above 0.7 with random folds, and fall below 0.6 with grouped folds.
- **New: rare-category grouping.** `CategoryEncoder(min_frequency=...)` takes a number of training rows, or a share such as 0.01, and groups categories rarer than that into one "Other" category (`other_label=`). Categories that weren't in the training data join it too. Diagnosis codes, providers and ZIP codes often have hundreds of mostly rare values, and one column for each adds little but noise. For text columns with more than 10 categories, `pipeline()` encodes them with `min_frequency=0.01`; in the tests, a column with 128 codes becomes fewer than 20 columns instead of 128.
- **New: `DateFeatures` transformer.** Splits date columns into year, month and day of week (also day, day of year, quarter or hour if asked). `intervals={"stay_days": ("admitted", "discharged")}` adds the days between two dates, and the date columns are dropped by default. It learns nothing from the data, and missing dates give missing features. **`pipeline()` no longer drops date columns:** text dates are converted before the split, and `DateFeatures` turns them into features. With two or more dates, the script comments that a duration often matters more. Only columns that mix day-first and month-first order are still left out. In the tests, adding the length of stay raises ROC AUC by more than 0.1 when the stay drives the outcome.
- **New: `profile(df, sample=20_000)`** profiles a fixed random subset of a large dataset, so reruns match. The overview's row, duplicate and missing counts and the validation still use every row, and the report says what was sampled. The README has timings: about 50 seconds for a million rows with 16 columns, or about 5 seconds with `sample=20_000`.
- A test saves a fitted `pipeline()` model with `joblib`, loads it back and checks that the predictions match.

## 0.11.1 (2026-11-03)

- **`report.pipeline()` scores a no-skill baseline** on the same folds (`DummyClassifier` or `DummyRegressor`), and prints it under the model's score. A score means little without it: on the Titanic, 79% accuracy sounds good until you know that always predicting "died" gets 62%.
- **Clearer advice on swapping the model.** The script's comment said "swap in any scikit-learn model", but a model that can't handle blanks, such as logistic regression, would fail on the first blank. It now says to fill every column and add `dst.Scaler` first.

## 0.11.0

Preparing a dataset for a model: the report now knows what the model will predict.

- **New: `profile(df, target="column")`** adds a Target section:
  - **Task and class balance.** The task is classification for text, True/False, or whole-number targets with at most 10 values, and regression otherwise; `task=` overrides it. An imbalance warning appears when the smallest class is under 10% of rows.
  - **Each feature's relation to the target**, from `associations()`, tested on the rows where both are present.
  - **Possible leaks:** features almost perfectly related to the target (strength 0.9 or more), by value or by whether they're blank. On the Titanic this flags `boat`. Leaks are reported, never dropped by the cleaning code.
  - **Blanks related to the target** (strength 0.1 or more), with the line of code that keeps them as a flag column if they were known before the outcome.
  - The target itself gets no fill, encoding or outlier advice. Rows without a target get a suggestion to drop them, and `code()` writes `df.dropna(subset=[target])`.
  - `report.target` holds it all as a `TargetProfile`.
- **New: `report.pipeline()`** writes a leak-free modelling starter. Steps that learn nothing from the data (duplicates, type fixes, log transforms) run before the split. Steps that learn from it (`MissingFiller`, `OutlierCapper`, `CategoryEncoder`) go inside a scikit-learn `Pipeline`, cross-validated with shuffled folds (stratified for classes) and a suitable metric. Possible leaks, identifiers, dates and dropped columns are left out of the features, with a comment saying why. Flags for informative blanks are written as comments, because only you know whether a blank was known before the outcome.
- **New: `associations(df, target=...)`** tests only the pairs that include that column, with the p-value correction over just those pairs.
- **Fixed: bad encoding advice.** For text columns with more than 10 categories, `profile()` suggested label codes. Numbering unordered categories invents an order that linear and distance-based models take literally. It now suggests one-hot encoding, grouping rare categories first, and says label codes suit tree-based models only. The `encode_categorical()` warning for many one-hot columns says the same.
- The `Profile_Titanic` notebook has a "Prepare for a model" section, including a leak the statistics can't catch (`body`). The example report in `docs/` includes the Target section.

## 0.10.0 (2026-10-31)

- **New: a "Related columns" section in `profile()`.** It lists the pairs of columns of any type that are related, from `associations()` with its defaults: Pearson or Spearman for two number columns, chi-square with Cramér's V for two category columns, and ANOVA with eta for one of each. Until now the report only showed Pearson correlations between number columns, so a relation between, say, sex and survival didn't appear.
  - The pairs are also available as `report.associations`.
  - The HTML lists the strongest 20 pairs, with each pair's notes (small expected counts, small groups).
  - `related=False` leaves the section out. Above 30 columns it's skipped, because the number of pairs grows with the square of the columns; the report says so and shows the `associations()` call to run instead.
  - The existing correlation heatmap and the "almost perfectly correlated" suggestion are unchanged.
  - The browser app leaves the section out (`related=False`): it needs SciPy, which the page doesn't load.
- The `Profile_Titanic` notebook reads the new section, including why `boat` looks only moderately related to survival when it's tested on the rows where both values are present.
- **New notebook: `Modelling_Titanic`** (added after 0.9.0). Explores which columns are related to survival with `associations()`, which also flags a column recorded after the sinking that would leak the answer; checks the model's inputs with `validate()`; then cross-validates a scikit-learn pipeline of dstoolkit transformers (shuffled 5-fold) against a no-skill baseline: about 79% accuracy against 62%, and 98% if the leaked column is added. Documentation only; no code changes.

## 0.9.0 (2026-10-31)

Three features rebuilt from earlier 2023 drafts, rewritten from scratch to fix their flaws and follow dstoolkit's safe-by-default rules.

- **New: `dst.associations(df)`** shows which columns are related: one row per pair, with the test, the strength, the p-value, the adjusted p-value and the number of rows used.
  - Two number columns: Pearson or Spearman. `method="auto"` uses Pearson only when both columns look normally distributed.
  - Two category columns: chi-square, with bias-corrected Cramér's V.
  - A number and a category column: ANOVA, with the correlation ratio eta.
  - Each pair is tested once, on the rows where both values are present, and p-values are corrected for testing many pairs (Benjamini-Hochberg).
  - Notes flag chi-square tests with small expected counts and eta inflated by small groups.
  - IDs, free text, dates and constant columns are left out, and the summary names them.
  - This replaces earlier drafts that dropped missing values from each column separately, which paired values from different rows: r = 0.978 instead of 1.0 in the regression test.
- **New: `dst.standardize_labels(df, columns, mapping)`** gives each label one spelling.
  - The mapping is `{"Female": ["f", "woman"], "Male": ["m", "man"]}`, or a list of labels when spellings only differ by case and spaces.
  - Matching ignores case and extra spaces. Missing values stay missing, and category columns stay category columns.
  - Values that match nothing are kept by default (`unmatched="missing"` or `"raise"` if you prefer), and the summary always lists them. The 2023 draft this replaces silently blanked any value it didn't recognise.
- **New `format` rule in `validate()`:** `"us_zip"`, `"us_phone"` or `"email"`. It reports problems and never changes the data, and each failure says what's wrong:
  - a 9-digit ZIP without its hyphen
  - a ZIP stored as a number that lost its leading zero (2134 → 02134)
  - a phone number with 7 digits, or an area code starting with 0 or 1
  - an email with no @

  It replaces the earlier ZIP and phone validator drafts, several of which replaced anything they didn't recognise with blanks.
- **`profile()`** suggests `standardize_labels` when a category column has labels that differ only by case or spaces, and runs it before encoding in `report.code()`. Its encoding suggestion now counts categories after standardizing.

## 0.8.0

The cleaning steps can now be learned on training data and applied to new data, so they fit into machine-learning pipelines without leaking test data. Also: optional scikit-learn, summaries through `logging`, a hardened browser app, and stricter CI.

- **New: scikit-learn transformers** in `dstoolkit.transformers`, also available as `dst.MissingFiller`, `dst.OutlierCapper`, `dst.CategoryEncoder` and `dst.Scaler`:
  - `fit()` learns the fill values, outlier bounds, categories or ranges from the training data, and `transform()` applies those same values to any data.
  - They work in a scikit-learn `Pipeline`, so cross-validation refits them on each training fold.
  - On the data they were fitted on, they give the same results as `fill_missing`, `handle_outliers(action="cap")`, `encode_categorical` and `normalize`.
  - `CategoryEncoder` handles categories not seen in training, either ignoring them or raising, with `handle_unknown=`.
  - They take and return DataFrames, never change the input, and never add or remove rows.
  - They need the `sklearn` extra. `import dstoolkit` still works without it.
- **Browser app:** the browser now enforces "your file never leaves this page" instead of relying on trust. See `app/README.md`:
  - a Content-Security-Policy limits scripts and requests to the site itself and one pinned Pyodide release, with no inline scripts and no `eval`
  - `pyodide.js` loads with an integrity hash
  - Excel support is served from the site at pinned versions. Before, it was fetched from PyPI on each Excel upload: harmless, since only the package was downloaded, but it was a server the page didn't mention.
  - The browser tests fail on any policy violation.
- **Notebooks:** `learning/Data_Cleaning_Pipeline` now explains each step, from one-off charts to the packaged functions. The code is unchanged.
- **Summaries can go to Python's `logging`.** Every one-line summary ("Filled missing values: age (263)") is now sent through the standard `logging` module, on the `"dstoolkit"` logger at INFO level. New `dst.set_message_output()`:
  - `"print"` (default) prints them exactly as before.
  - `"logging"` hands them to your application's logging setup, with its timestamps and format, wherever its logs go (a file, CloudWatch).
  - `"off"` silences them everywhere.
  `verbose=False` still silences a single call. `show_eda()` still prints, because printing the summary is what it's for. Reloading the package (`importlib.reload`, Jupyter's `%autoreload`) never makes messages print twice.
- **scikit-learn is now optional.** It's needed only for the transformers and `fill_missing(numeric="knn")`, so a plain install no longer pulls it in. Install `dstoolkit[sklearn]`, or scikit-learn itself. Without it, those raise an error that says what to install; everything else works as before.
- **Development:** a new CI job runs the tests with the oldest supported versions (pandas 2.0, NumPy 1.24, matplotlib 3.10, SciPy 1.10, scikit-learn 1.3), so the minimums in `pyproject.toml` are tested rather than assumed.
- **Development:** CI now lints with Ruff (style, import order, likely bugs, modern syntax) and measures test coverage, failing below 95% (currently about 97%). `pip install -e ".[dev]"` installs both. No change to how the package behaves.

## 0.7.0

Fixes for problems found in a full review: several functions could change data in ways you wouldn't notice. Some defaults change, so this is a minor release rather than a patch.

**Changed defaults (check your code):**

- **`clean()` fills nothing unless asked.** `missing` now defaults to off (it was on), so `clean(df)` only removes exact duplicate rows. Before, it filled every numeric column, IDs included, with its mean, and every text column with its most common value. Pass `missing=True` or `missing={...}` to fill gaps.
- **Rows keep their labels.** `remove_duplicates`, `handle_outliers(action="remove")` and `fill_missing`'s removal of empty rows no longer renumber the index, so rows can be traced back to the raw data and match `validate().failing_index`. Call `.reset_index(drop=True)` if you want 0, 1, 2, ... again.
- **`to_datetime_columns(dayfirst=None)`** is the new default: the day/month order is worked out from the data (see below). `dayfirst=True` and `dayfirst=False` work as before, except that contradicting values are no longer swapped.

**Bug fixes:**

- **Day and month could be swapped within one column.** `to_datetime_columns` read each value on its own, so in one column "01/02/2020" became 2 January while "13/02/2020" became 13 February. The order is now decided once per column: a day above 12 shows which way round the dates are written, and when every day is 12 or less the summary says month/day was assumed. A column that mixes both orders is left as text with a note (or raises, when you name it), and with `dayfirst` set, values that contradict it become missing instead of being read the other way round.
- **Year-first dates were misread with `dayfirst=True`.** pandas reads "2020-01-02" as 1 February in that mode; dates that start with the year are now always read year-month-day.
- **`fill_missing` changed date columns.** `categorical="missing"` wrote the text "Missing" into date columns, turning them into text (pandas warns this will become an error), and `"most_frequent"` filled missing dates with the most common date. Gaps in date columns now stay missing, with a note.
- **`fill_missing(numeric="knn")`**:
  - crashed when a numeric column was entirely empty; such columns are now left empty, with a note
  - measured similarity on unscaled values, so a column with large numbers (income) decided on its own which rows were neighbours; columns are now put on the same scale first
  - new `knn_features=` chooses which columns judge similarity, so IDs and prediction targets can be left out
- **Mean or median fills crashed on nullable integer columns** (`Int64`) when the value had decimals. The column is now stored as decimals (`Float64`), with a note; whole-number fills keep the integer type.
- **`add_age_column`** returned negative ages for birth dates after the reference date, and silently left unreadable dates blank. Both now give a missing age and are counted in the summary. Text dates are read with the same day/month rules as `to_datetime_columns`.
- **`profile()`** flags date columns that mix day-first and month-first order (and no longer suggests a conversion or an age column for them), and its earliest/latest dates use the same reading.
- `show_eda_table`, `show_histogram`, `show_distribution`, `show_density` and `show_distribution_profile` now return their figure, like the other chart functions, so they can be saved.

**Docs:** the README has a new "What it's for, and what it isn't" section: dstoolkit is for exploring and cleaning a dataset once, not a modelling pipeline, because its functions learn from the data they're given and have no separate fit and transform step.

**Other:** the repository is now `Dito-84/dstoolkit` (was `Dito-84/Data_Science_Toolkit`), matching the package name. Old links and `git+https://` installs redirect, but the README, package metadata and the browser app now use the new address.

## 0.6.0

- **`dst.validate(df, rules, checks)`**: checks data against rules you write and reports every problem, without changing the data. Rules per column: `type`, `required`, `min`/`max`, `allowed`, `unique` and `pattern`. `checks` compare two columns in each row, e.g. `("discharge_date", ">=", "admission_date")`. Returns a `ValidationReport` with `.ok`, `.summary()`, `.failures()`, `.failing_index` and `.raise_if_failed()`.
  - Nothing is guessed or converted: the text "12" is not a number, 1 is not True (also in `allowed`, `unique` and `==` checks), and date text is not read as a date.
  - Missing values are skipped by every rule except `required`, which also flags empty text (but not "N/A").
  - A column that doesn't exist is reported as a failure with the closest name. Mistakes in the rules (a misspelled rule name, a bad regular expression, `allowed` given as text, `min` above `max`) raise before any data is read. `ColumnRule` is a `TypedDict`, so type checkers catch misspelled rule names too.
  - `pattern` always uses Python's `re`, so a pattern means the same thing on pandas 2 and 3.
  - The rule format is experimental until 1.0.
- **`profile(rules=..., checks=...)`** adds a Validation section, a "Rules failed" tile and notes on each column's card. Without them the report is unchanged. Validation results are not turned into cleaning suggestions.
- `clean()` is unchanged; to validate its output, use `dst.validate(dst.clean(df), rules)`.
- The `Profile_Titanic` notebook validates the raw and cleaned data, and the example report in `docs/` includes the Validation section.

## 0.5.0

New functions, rewritten from earlier sandbox versions so they can't silently damage data:

- **Type conversion:** `to_boolean`, `to_datetime_columns`, `to_category`, and `convert_types` to run them together. Also available as an optional first step in `clean(types=True)`.
  - Yes/No conversion ignores case and only converts columns where every value is a yes/no word; anything else is left alone (or raises, when you name the column).
  - Date conversion only touches text that looks like dates. Number columns are never converted (the old version turned a "days" column of 3s and 5s into 1970 dates), and plain numbers in text such as "12" aren't read as dates.
- **Charts:** `show_counts` (sorted bars with counts and shares; replaces pie and doughnut charts), `show_grouped_box` (a number across groups, sorted by median, with group sizes) and `show_scatter` (optional bubble sizes and trend line). Each returns the figure so it can be saved.
- **`profile()`** now suggests converting yes/no text to True/False and date text to dates, and puts those steps first in `report.code()`. Yes/no text is no longer suggested for label-encoding.
- `fill_missing(categorical="missing")` now adds "Missing" to category columns, and leaves gaps in True/False columns as missing rather than failing.

## 0.4.1

Fixes found while connecting dstoolkit to the other portfolio projects:

- **`profile(missing_ok=[...])`**: name columns where a blank means something (e.g. "no complication", "not readmitted"). They're still reported, marked "(expected)", but get no advice to fill or drop them. Without it, a column like `complication` that's 97% blank was suggested for dropping, even though it holds the outcome being measured.
- True/False columns no longer get "label-encode" suggestions (they're already 0/1).
- ID-like digit columns (names such as `provider_id`, `zip`, `code`, or values with leading zeros) are no longer suggested for conversion to numbers, which would strip leading zeros.
- **Bug fix:** the suggested code for "numbers stored as text" now removes thousands separators before converting. Previously `"1,234.50"` became blank.

## 0.4.0

- **`dst.profile(df)`**: a one-call dataset report covering the overview (rows, duplicates, missing cells, memory), every column (type, missing values, statistics, outliers, chart) and correlations. It also suggests cleaning steps, ranked by severity, with ready-to-run `dstoolkit` code from `report.code()`. The report shows inline in Jupyter or saves as one self-contained HTML file.
- Suggestions avoid common bad advice: small count columns don't get outlier warnings; long right tails get a log transform instead of capping; columns to be dropped get no other steps; and steps already applied (an existing `_log` or encoded column) aren't suggested again.
- `Profile_Titanic` notebook and an example report in `docs/`.
- Tutorial notebooks moved to `notebooks/learning/`, so the worked examples lead.
- MIT license.

## 0.3.0

Restructured into an installable, typed package.

- The code now lives in `src/dstoolkit/`, with two modules: `cleaning` (was `preprocessing.py`) and `exploration` (was `toolkit.py`).
- Every function is available from the top level: `import dstoolkit as dst`, then `dst.clean(...)` or `dst.show_eda(...)`.
- The install name is now `dstoolkit` (`data-science-toolkit` is taken on PyPI by an unrelated project).
- Type hints on every public function, with a `py.typed` marker so editors and type checkers can use them. CI runs `mypy`.
- Cleaning functions now raise a clear error when a column name appears more than once, instead of failing inside pandas.
- Data files moved to `data/` and notebooks to `notebooks/`.
- CI tests on Python 3.10 and 3.13.

**Upgrading from 0.2:** replace `import preprocessing as pp` and `import toolkit` with `import dstoolkit as dst`. Function names and arguments are unchanged.

## 0.2.0

- Added the cleaning module (`preprocessing.py`): `remove_duplicates`, `fill_missing`, `find_outliers`, `handle_outliers`, `winsorize`, `log_transform`, `encode_categorical`, `normalize`, `add_age_column` and the `clean` pipeline.
- Added the `Preprocessing_Titanic` demo notebook.

## 0.1.0

- First packaged release of the exploration helpers (`toolkit.py`): summary statistics, distribution plots and `fit_line`.
- Tests, CI and the `Toolkit_on_Titanic_Data` demo notebook.
