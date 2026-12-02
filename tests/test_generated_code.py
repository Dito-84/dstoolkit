"""The Python that profile().code() and .pipeline() write: hostile column names and repeated row labels (0.18.0).

Each case is a small made-up frame whose right answer is known.
"""
import io
import tokenize

import numpy as np
import pandas as pd
import pytest

import dstoolkit as dst

HOSTILE = ["notes\nprint('INJECTED')", "x\rprint('INJECTED')", "a print('INJECTED')",
           "q'\"#print('INJECTED')"]


def only_in_comments_or_strings(code: str, word: str) -> bool:
    """True when `word` appears only inside comments and string literals, never as code."""
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if word in tok.string and tok.type not in (tokenize.COMMENT, tokenize.STRING):
            return False
    return True


@pytest.mark.parametrize("name", HOSTILE)
def test_column_names_cant_become_code_in_pipeline(name):
    # Before 0.18.0, names went into comments as they were: a line break ended the comment and the rest of
    # the name became a line of the script.
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame({"age": rng.normal(60, 10, n), "y": rng.integers(0, 2, n),
                       name: [f"free text {i}" for i in range(n)]})
    df.loc[:20, "age"] = np.nan
    report = dst.profile(df, charts=False, related=False, target="y")
    for code in (report.pipeline(), report.code()):
        compile(code, "generated", "exec")
        assert only_in_comments_or_strings(code, "INJECTED")


def test_group_and_time_column_names_cant_become_code():
    rng = np.random.default_rng(1)
    n = 300
    group, when = "pid\nINJECTED = 1", "seen\nINJECTED = 2"
    df = pd.DataFrame({group: rng.integers(0, 60, n), "x": rng.normal(size=n), "y": rng.integers(0, 2, n),
                       when: pd.date_range("2024-01-01", periods=n)})
    report = dst.profile(df, charts=False, related=False, target="y", group=group)
    for code in (report.pipeline(), report.pipeline(time_column=when)):
        compile(code, "generated", "exec")
        assert not [line for line in code.splitlines() if line.startswith("INJECTED")]
        assert only_in_comments_or_strings(code, "INJECTED")


def test_df_name_must_be_a_python_name():
    report = dst.profile(pd.DataFrame({"a": [1, 2, 3], "y": [0, 1, 0]}), charts=False, related=False, target="y")
    for bad in ("my df", "df; import os", "1df", ""):
        with pytest.raises(ValueError, match="df_name"):
            report.code(df_name=bad)
        with pytest.raises(ValueError, match="df_name"):
            report.pipeline(df_name=bad)
    assert "X = train[" in report.pipeline(df_name="train")


@pytest.mark.filterwarnings("ignore:One-hot encoding")   # the made-up text column has 40 values
def test_notes_rows_are_dropped_by_position_when_labels_repeat():
    # Before 0.18.0 the generated code was df.drop(index=[5]), which also dropped the data row labelled 5
    rng = np.random.default_rng(2)
    n = 40
    data = pd.DataFrame({"a": np.arange(n), "b": [f"x{i}" for i in range(n)], "c": rng.random(n)})
    df = pd.DataFrame({"a": [*data["a"], None], "b": [*data["b"], "Source: made-up export"],
                       "c": [*data["c"], None]}, index=[*range(n), 5])          # as pd.concat() without ignore_index
    report = dst.profile(df, charts=False, related=False)
    code = report.code()
    assert "df = df.iloc[:-1]   # the last 1 row(s): notes at the end of the file" in code
    scope = {"df": df.copy()}
    exec(code, scope)
    assert len(scope["df"]) == n
    assert scope["df"]["b"].tolist() == data["b"].tolist()
