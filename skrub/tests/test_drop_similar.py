import builtins
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer

from skrub import _dataframe as sbd
from skrub._drop_similar import DropSimilar, _filter_associations
from skrub.conftest import skip_polars_installed_without_pyarrow

_THRESHOLD_ERROR = "Threshold must be a number between 0 and 1"
_TYPE_ERROR = "Threshold must be a number"


@pytest.fixture
def table_with_associations(df_module):
    return df_module.make_dataframe(
        {
            "letters": [
                "a",
                "b",
                "c",
                "a",
                "b",
                "c",
                "a",
                "b",
                "c",
                "a",
            ],
            "ranks": [
                "first",
                "second",
                "third",
                "fourth",
                "second",
                "third",
                "fourth",
                "first",
                "second",
                "first",
            ],
            "words": [
                "None",
                "None",
                "None",
                "Other",
                "None",
                "None",
                "None",
                "None",
                "None",
                "None",
            ],
            "more_words": [
                "None",
                "None",
                "None",
                "Other",
                "None",
                "None",
                "None",
                "None",
                "None",
                "None",
            ],
        }
    )


@skip_polars_installed_without_pyarrow
@pytest.mark.parametrize(
    "threshold, result",
    [
        (1.0, ["letters", "ranks", "words"]),
        (0.8, ["letters", "ranks", "words"]),
        (0.5, ["letters"]),
        (0, ["letters"]),
    ],
)
def test_drop_similar(table_with_associations, threshold, result):
    ds = DropSimilar(threshold=threshold)
    res = ds.fit_transform(table_with_associations)
    resulting_columns = list(res.columns)
    kept_cols = list(ds.get_feature_names_out())
    assert kept_cols == resulting_columns
    assert resulting_columns == result


@skip_polars_installed_without_pyarrow
def test_fit_transform(table_with_associations):
    ds = DropSimilar()
    res_fit_transform = ds.fit_transform(table_with_associations)
    ds.fit(table_with_associations)
    res_transform = ds.transform(table_with_associations)
    fit_transform_columns = sbd.column_names(res_fit_transform)
    transform_columns = sbd.column_names(res_transform)
    assert fit_transform_columns == transform_columns


def test_filter_associations():
    with pytest.raises(TypeError):
        _ = _filter_associations(None)


@skip_polars_installed_without_pyarrow
@pytest.mark.parametrize(
    "threshold, error",
    [
        (-0.5, _THRESHOLD_ERROR),
        (3, _THRESHOLD_ERROR),
        (False, _TYPE_ERROR),
        ("lower", _TYPE_ERROR),
    ],
)
def test_wrong_threshold(df_module, threshold, error):
    ds = DropSimilar(threshold=threshold)
    with pytest.raises(ValueError, match=error):
        ds.fit_transform(df_module.make_dataframe({}))


def test_without_pyarrow(monkeypatch):
    """DropSimilar works with Polars without importing PyArrow."""
    pl = pytest.importorskip("polars")
    example_dataframe = pl.DataFrame({"original": [1, 2, 3], "duplicate": [1, 2, 3]})
    monkeypatch.delitem(sys.modules, "pyarrow", raising=False)
    builtin_import = builtins.__import__

    def _import(name, *args, **kwargs):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ImportError(name)
        return builtin_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _import)

    result = DropSimilar().fit_transform(example_dataframe)

    assert result.columns == ["original"]


def test_non_string_column_names():
    X = pd.DataFrame(np.eye(3))
    ds = DropSimilar()

    out = ds.fit_transform(X)
    assert out.shape == (3, 3)
    assert list(out.columns) == ["0", "1", "2"]

    out = ds.transform(X)
    assert out.shape == (3, 3)
    assert list(out.columns) == ["0", "1", "2"]


def test_get_feature_names_out_in_pipeline():
    # Pipeline passes the input feature names to get_feature_names_out
    df = pd.DataFrame({"a": list("xyxy"), "b": list("xyxy"), "c": list("pqqp")})
    ds = DropSimilar().fit(df)
    assert list(ds.get_feature_names_out(["a", "b", "c"])) == ["a", "c"]

    pipe = make_pipeline(
        FunctionTransformer(feature_names_out="one-to-one"), DropSimilar()
    ).fit(df)
    assert list(pipe.get_feature_names_out()) == ["a", "c"]
