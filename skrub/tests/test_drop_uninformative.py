import numpy as np
import pytest

from skrub import _dataframe as sbd
from skrub._drop_uninformative import DropUninformative


@pytest.fixture
def drop_null_table(df_module):
    return df_module.make_dataframe(
        {
            "idx": [
                1,
                2,
                3,
            ],
            "value_nan": [
                np.nan,
                np.nan,
                np.nan,
            ],
            "value_null": [
                None,
                None,
                None,
            ],
            "value_almost_nan": [
                2.5,
                np.nan,
                np.nan,
            ],
            "value_almost_null": [
                "almost",
                None,
                None,
            ],
            "value_mostly_not_nan": [
                2.5,
                2.5,
                np.nan,
            ],
            "value_mostly_not_null": [
                "almost",
                "almost",
                None,
            ],
        }
    )


@pytest.mark.parametrize(
    "params, column, result",
    [
        (dict(), "idx", [1, 2, 3]),
        (dict(), "value_nan", []),
        (dict(), "value_null", []),
        (dict(), "value_almost_nan", [2.5, np.nan, np.nan]),
        (dict(), "value_almost_null", ["almost", None, None]),
        (dict(), "value_mostly_not_nan", [2.5, 2.5, np.nan]),
        (dict(), "value_mostly_not_null", ["almost", "almost", None]),
        (dict(drop_null_fraction=0.5), "idx", [1, 2, 3]),
        (dict(drop_null_fraction=0.5), "value_nan", []),
        (dict(drop_null_fraction=0.5), "value_null", []),
        (dict(drop_null_fraction=0.5), "value_almost_nan", []),
        (dict(drop_null_fraction=0.5), "value_almost_null", []),
        (dict(drop_null_fraction=0.5), "value_mostly_not_nan", [2.5, 2.5, np.nan]),
        (
            dict(drop_null_fraction=0.5),
            "value_mostly_not_null",
            ["almost", "almost", None],
        ),
    ],
)
def test_drop_nulls(df_module, drop_null_table, params, column, result):
    enc = DropUninformative(**params)
    res = enc.fit_transform(drop_null_table[column])
    if result == []:
        assert res == result
    else:
        df_module.assert_column_equal(res, df_module.make_column(column, result))


def test_do_not_drop_nulls(df_module, drop_null_table):
    enc = DropUninformative(drop_null_fraction=None)
    for col in drop_null_table.columns:
        res = enc.fit_transform(drop_null_table[col])
        df_module.assert_column_equal(res, drop_null_table[col])


def test_error_checking(drop_null_table):
    dn = DropUninformative(drop_null_fraction=-1)
    with pytest.raises(ValueError):
        dn.fit_transform(sbd.col(drop_null_table, "value_nan"))
    dn = DropUninformative(drop_if_constant="wrong")
    with pytest.raises(TypeError, match="drop_if_constant"):
        dn.fit_transform(sbd.col(drop_null_table, "value_nan"))
    dn = DropUninformative(drop_null_fraction="wrong")
    with pytest.raises(ValueError, match="Threshold"):
        dn.fit_transform(sbd.col(drop_null_table, "value_nan"))
    dn = DropUninformative(variance_threshold=-1)
    with pytest.raises(ValueError, match="variance_threshold"):
        dn.fit_transform(sbd.col(drop_null_table, "value_nan"))
    dn = DropUninformative(variance_threshold="wrong")
    with pytest.raises(TypeError, match="variance_threshold"):
        dn.fit_transform(sbd.col(drop_null_table, "value_nan"))
    dn = DropUninformative(variance_threshold=True)
    with pytest.raises(TypeError, match="variance_threshold"):
        dn.fit_transform(sbd.col(drop_null_table, "value_nan"))


@pytest.fixture
def drop_if_constant_table(df_module):
    return df_module.make_dataframe(
        {
            "idx": [
                1,
                2,
                3,
            ],
            "constant_float": [2.5, 2.5, 2.5],
            "constant_float_with_nulls": [
                2.5,
                2.5,
                np.nan,
            ],
            "constant_str": [
                "const",
                "const",
                "const",
            ],
            "constant_str_with_nulls": [
                "const",
                "const",
                None,
            ],
        }
    )


@pytest.mark.parametrize(
    "params, column, result",
    [  # drop_if_constant is False by default
        (dict(drop_if_constant=True), "idx", [1, 2, 3]),
        (dict(drop_if_constant=True), "constant_float", []),
        (dict(drop_if_constant=True), "constant_float_with_nulls", [2.5, 2.5, np.nan]),
        (dict(drop_if_constant=True), "constant_str", []),
        (
            dict(drop_if_constant=True),
            "constant_str_with_nulls",
            ["const", "const", None],
        ),
        (dict(), "idx", [1, 2, 3]),
        (dict(), "constant_float", [2.5] * 3),
        (dict(), "constant_float_with_nulls", [2.5, 2.5, np.nan]),
        (dict(), "constant_str", ["const"] * 3),
        (
            dict(),
            "constant_str_with_nulls",
            ["const", "const", None],
        ),
    ],
)
def test_drop_if_constants(df_module, drop_if_constant_table, params, column, result):
    enc = DropUninformative(**params)
    res = enc.fit_transform(drop_if_constant_table[column])
    if result == []:
        assert res == result
    else:
        df_module.assert_column_equal(res, df_module.make_column(column, result))


@pytest.fixture
def variance_threshold_table(df_module):
    return df_module.make_dataframe(
        {
            "varying": [1.0, 2.0, 3.0],
            "varying_with_nulls": [1.0, 2.0, np.nan],
            "constant_float": [2.5, 2.5, 2.5],
            "constant_str": ["const", "const", "const"],
            "constant_with_nulls": [1.0, 1.0, np.nan],
            "all_null": [np.nan, np.nan, np.nan],
        }
    )


@pytest.mark.parametrize(
    "params, column, result",
    [
        # population variance of [1, 2, 3] is about 0.67
        (dict(variance_threshold=1.0), "varying", []),
        (dict(variance_threshold=0.5), "varying", [1.0, 2.0, 3.0]),
        # the threshold itself is included (variance <= threshold is dropped)
        (dict(variance_threshold=2 / 3), "varying", []),
        # threshold 0 drops numeric columns whose non-null values are all equal
        (dict(variance_threshold=0), "varying", [1.0, 2.0, 3.0]),
        (dict(variance_threshold=0), "constant_float", []),
        # the variance is computed on the non-null values only:
        # population variance of [1, 2] is 0.25
        (dict(variance_threshold=0.3), "varying_with_nulls", []),
        (
            dict(variance_threshold=0.2),
            "varying_with_nulls",
            [1.0, 2.0, np.nan],
        ),
        # a column that is constant apart from nulls is dropped by the variance
        # check, but kept by drop_if_constant
        (dict(variance_threshold=0), "constant_with_nulls", []),
        (
            dict(drop_if_constant=True),
            "constant_with_nulls",
            [1.0, 1.0, np.nan],
        ),
        # the variance check ignores non-numeric columns
        (dict(variance_threshold=10.0), "constant_str", ["const"] * 3),
        # but drop_if_constant still drops them
        (
            dict(drop_if_constant=True, variance_threshold=0.5),
            "constant_str",
            [],
        ),
        # the variance check does not depend on drop_if_constant
        (
            dict(drop_if_constant=False, variance_threshold=1.0),
            "varying",
            [],
        ),
        # by default the variance is not checked
        (dict(), "constant_with_nulls", [1.0, 1.0, np.nan]),
        # all-null columns are left to drop_null_fraction
        (
            dict(drop_null_fraction=None, variance_threshold=10.0),
            "all_null",
            [np.nan] * 3,
        ),
    ],
)
def test_variance_threshold(
    df_module, variance_threshold_table, params, column, result
):
    enc = DropUninformative(**params)
    res = enc.fit_transform(variance_threshold_table[column])
    if result == []:
        assert res == result
    else:
        df_module.assert_column_equal(res, df_module.make_column(column, result))


@pytest.fixture
def drop_id_column(df_module):
    return df_module.make_dataframe(
        {
            "idx": [
                1,
                2,
                3,
            ],
            "idx_with_nulls": [
                1,
                2,
                np.nan,
            ],
            "str": [
                "i1",
                "i2",
                "i3",
            ],
            "str_with_nulls": [
                "i1",
                "i2",
                None,
            ],
            "variable": ["A", "B", "B"],
        }
    )


def test_drop_id(df_module, drop_id_column):
    # Columns with all unique values (e.g. IDs) are not dropped
    enc = DropUninformative()
    for column in drop_id_column.columns:
        res = enc.fit_transform(drop_id_column[column])
        df_module.assert_column_equal(res, df_module.make_column(column, res))
