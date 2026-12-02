from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.fixes import parse_version

from skrub import ApplyToCols, DatetimeEncoder
from skrub import _dataframe as sbd
from skrub import selectors as s
from skrub._datetime_encoder import (
    _TIME_LEVELS,
    _CircularEncoder,
    _get_dt_feature,
    _is_date,
    _SplineEncoder,
)
from skrub._to_float import ToFloat

needs_pandas_2_1 = pytest.mark.skipif(
    parse_version(pd.__version__) < parse_version("2.1"),
    reason="pandas < 2.1 lacks .dt methods for pyarrow timestamps and dates",
)


def date(df_module):
    return sbd.to_datetime(
        df_module.make_column(
            "when",
            ["2020-01-01", None, "2022-01-01", "2018-11-04", "2026-11-11"],
        ),
        "%Y-%m-%d",
    )


def datetime(df_module):
    return sbd.to_datetime(
        df_module.make_column(
            "when",
            [
                "2020-01-01 10:12:01",
                None,
                "2022-01-01 23:23:43",
                "2018-11-04 12:00:00",
                "2026-11-11 20:00:00",
            ],
        ),
        "%Y-%m-%d %H:%M:%S",
    )


def tz_datetime(df_module):
    # The equivalent dtype is "datetime64[ns, Asia/Kolkata]"
    col = sbd.to_datetime(
        df_module.make_column(
            "when",
            [
                "2020-01-01 10:12:01",
                None,
                "2022-01-01 23:23:43",
                "2018-11-04 12:00:00",
                "2026-11-11 20:00:00",
            ],
        ),
        "%Y-%m-%d %H:%M:%S",
    )
    if df_module.name == "pandas":
        return col.dt.tz_localize("America/Sao_Paulo")
    else:
        assert df_module.name == "polars"
        return col.dt.replace_time_zone("America/Sao_Paulo")


def nanoseconds(df_module):
    return sbd.to_datetime(
        df_module.make_column(
            "when",
            [
                "2020-01-01 10:12:01.123456789",
                None,
                "2022-01-01 23:23:43.123987654",
                "2018-11-04 12:00:00.123456789",
                "2026-11-11 20:00:00.123456788",
            ],
        ),
        (
            "%Y-%m-%d %H:%M:%S%.f"
            if df_module.name == "polars"
            else "%Y-%m-%d %H:%M:%S.%f"
        ),
    )


_DATETIME_COLUMN_GENERATORS = {
    k: globals()[k] for k in ["date", "datetime", "tz_datetime", "nanoseconds"]
}


@pytest.fixture
def datetime_cols(df_module):
    return SimpleNamespace(
        **{k: v(df_module) for k, v in _DATETIME_COLUMN_GENERATORS.items()}
    )


@pytest.fixture(params=list(_DATETIME_COLUMN_GENERATORS.keys()))
def a_datetime_col(request, df_module):
    return _DATETIME_COLUMN_GENERATORS[request.param](df_module)


@pytest.fixture
def expected_features(df_module):
    values = {
        "when_year": [2020.0, None, 2022.0, 2018.0, 2026.0],
        "when_month": [1.0, None, 1.0, 11.0, 11.0],
        "when_day": [1.0, None, 1.0, 4.0, 11.0],
        "when_hour": [10.0, None, 23.0, 12.0, 20.0],
        "when_minute": [12.0, None, 23.0, 0, 0],
        "when_second": [1.0, None, 43.0, 0, 0],
        "when_microsecond": [123456.0, None, 123987.0, 123456.0, 123456.0],
        "when_nanosecond": [789.0, None, 654.0, 789.0, 788.0],
        "when_total_seconds": [
            1577873536.0,
            None,
            1641079424.0,
            1541340032.0,
            1794427264.0,
        ],
        "when_weekday": [3.0, None, 6.0, 3.0, 3.0],
        "when_holidays_FR": [1.0, None, 1.0, 0.0, 1.0],
        "when_holidays_CA": [1.0, None, 1.0, 0.0, 0.0],
    }

    res = df_module.make_dataframe(values)
    return ApplyToCols(ToFloat()).fit_transform(res)


def test_fit_transform(a_datetime_col, expected_features, df_module, use_fit_transform):
    import inspect

    enc = DatetimeEncoder()
    if use_fit_transform:
        res = enc.fit_transform(a_datetime_col)
    else:
        res = enc.fit(a_datetime_col).transform(a_datetime_col)
    expected_features = s.select(
        expected_features,
        [f"{f}" for f in enc.all_outputs_],
    )
    sig = inspect.signature(df_module.assert_frame_equal)
    if "rel_tol" in sig.parameters:
        df_module.assert_frame_equal(res, expected_features, rel_tol=1e-4)
    else:
        df_module.assert_frame_equal(res, expected_features, rtol=1e-4)


@pytest.mark.parametrize(
    "params, extracted_features",
    [
        (dict(), ["year", "month", "day", "hour", "total_seconds"]),
        (dict(resolution="month"), ["year", "month", "total_seconds"]),
        (
            dict(resolution="nanosecond"),
            [
                "year",
                "month",
                "day",
                "hour",
                "minute",
                "second",
                "microsecond",
                "nanosecond",
                "total_seconds",
            ],
        ),
        (dict(resolution=None), ["total_seconds"]),
        (dict(add_total_seconds=False), ["year", "month", "day", "hour"]),
        (
            dict(add_weekday=True, add_total_seconds=False),
            ["year", "month", "day", "hour", "weekday"],
        ),
        (
            dict(add_day_of_year=True, add_total_seconds=False),
            ["year", "month", "day", "hour", "day_of_year"],
        ),
        (
            dict(add_day_of_year=True, add_total_seconds=False, add_weekday=True),
            ["year", "month", "day", "hour", "weekday", "day_of_year"],
        ),
        (
            dict(
                add_day_of_year=True,
                add_weekday=True,
                add_total_seconds=False,
                periodic_encoding="circular",
            ),
            ["year", "month", "day", "hour", "weekday", "day_of_year"],
        ),
        (
            dict(
                add_day_of_year=False,
                add_total_seconds=False,
                periodic_encoding="circular",
            ),
            [
                "year",
                "month",
                "day",
                "hour",
            ],
        ),
        (
            dict(
                add_day_of_year=False,
                add_total_seconds=False,
                periodic_encoding="circular",
                resolution="day",
            ),
            [
                "year",
                "month",
                "day",
            ],
        ),
        (
            dict(
                add_day_of_year=True,
                add_total_seconds=False,
                periodic_encoding="circular",
                resolution="day",
            ),
            ["year", "month", "day", "day_of_year"],
        ),
        (
            dict(add_holidays="FR"),
            ["year", "month", "day", "hour", "total_seconds", "holidays_FR"],
        ),
        (
            dict(add_holidays=["FR", "CA"]),
            [
                "year",
                "month",
                "day",
                "hour",
                "total_seconds",
                "holidays_FR",
                "holidays_CA",
            ],
        ),
    ],
)
def test_extracted_features_choice(datetime_cols, params, extracted_features):
    if "add_holidays" in params:
        pytest.importorskip("holidays")
    enc = DatetimeEncoder(**params)
    res = enc.fit_transform(datetime_cols.datetime)
    assert enc.extracted_features_ == [f"{f}" for f in extracted_features]
    assert sbd.column_names(res) == [f"{f}" for f in enc.all_outputs_]


@pytest.mark.parametrize(
    "params, all_outputs",
    [
        (dict(), ["year", "month", "day", "hour", "total_seconds"]),
        (
            dict(
                add_day_of_year=False,
                add_total_seconds=False,
                periodic_encoding="circular",
            ),
            [
                "year",
                "month_circular_0",
                "month_circular_1",
                "day_circular_0",
                "day_circular_1",
                "hour_circular_0",
                "hour_circular_1",
            ],
        ),
        (
            dict(
                add_day_of_year=False,
                add_total_seconds=False,
                periodic_encoding="circular",
                resolution="day",
            ),
            [
                "year",
                "month_circular_0",
                "month_circular_1",
                "day_circular_0",
                "day_circular_1",
            ],
        ),
        (
            dict(
                add_day_of_year=True,
                add_total_seconds=False,
                periodic_encoding="circular",
                resolution="day",
            ),
            [
                "year",
                "day_of_year",
                "month_circular_0",
                "month_circular_1",
                "day_circular_0",
                "day_circular_1",
            ],
        ),
        (
            dict(
                add_day_of_year=True,
                add_weekday=True,
                add_total_seconds=False,
                periodic_encoding="circular",
                resolution="day",
            ),
            [
                "year",
                "day_of_year",
                "month_circular_0",
                "month_circular_1",
                "day_circular_0",
                "day_circular_1",
                "weekday_circular_0",
                "weekday_circular_1",
            ],
        ),
        (
            dict(
                resolution=None,
                periodic_encoding="circular",
            ),
            ["total_seconds"],
        ),
        (
            dict(
                resolution=None,
                add_weekday=True,
                add_total_seconds=False,
                periodic_encoding="circular",
            ),
            ["weekday_circular_0", "weekday_circular_1"],
        ),
        (
            dict(add_holidays="FR"),
            ["year", "month", "day", "hour", "total_seconds", "holidays_FR"],
        ),
        (
            dict(add_holidays=["FR", "CA"]),
            [
                "year",
                "month",
                "day",
                "hour",
                "total_seconds",
                "holidays_FR",
                "holidays_CA",
            ],
        ),
    ],
)
def test_all_outputs_choice(datetime_cols, params, all_outputs):
    if "add_holidays" in params:
        pytest.importorskip("holidays")
    enc = DatetimeEncoder(**params)
    res = enc.fit_transform(datetime_cols.datetime)
    assert enc.all_outputs_ == [f"when_{f}" for f in all_outputs]
    assert enc.get_feature_names_out() == [f"when_{f}" for f in all_outputs]
    assert sbd.column_names(res) == [f"{f}" for f in enc.all_outputs_]


@pytest.mark.parametrize("periodic_encoding", ["circular", "spline"])
@pytest.mark.parametrize("resolution", [*_TIME_LEVELS, None])
def test_periodic_encoders_match_extracted_features(
    datetime_cols, resolution, periodic_encoding
):
    # A periodic encoder is only ever applied to a feature that was extracted, so we
    # check that no unnecessary features are encoded. The levels to encode are
    # therefore taken from ``extracted_features_``. When ``resolution`` is ``None``,
    # the only periodic feature that should be encoded is ``weekday`` if the flag is
    # set.
    for column in (datetime_cols.datetime, datetime_cols.date):
        for add_weekday in (False, True):
            enc = DatetimeEncoder(
                resolution=resolution,
                periodic_encoding=periodic_encoding,
                add_weekday=add_weekday,
            )
            enc.fit(column)
            assert set(enc._periodic_encoders) <= set(enc.extracted_features_)


def test_time_not_extracted_from_date_col(datetime_cols):
    enc = DatetimeEncoder(resolution="nanosecond")
    enc.fit(datetime_cols.date)
    assert enc.extracted_features_ == [
        "year",
        "month",
        "day",
        "total_seconds",
    ]


def test_polars_date_dtype():
    # Non-regression test: the polars Date dtype has no time_zone attribute,
    # which used to raise an AttributeError.
    pl = pytest.importorskip("polars")
    col = pl.Series("when", ["2020-01-01", None, "2022-12-31"]).str.to_date()
    assert col.dtype == pl.Date
    enc = DatetimeEncoder(resolution="nanosecond")
    out = enc.fit_transform(col)
    assert enc.extracted_features_ == ["year", "month", "day", "total_seconds"]
    assert sbd.to_list(sbd.col(out, "when_year")) == [2020.0, None, 2022.0]
    assert sbd.to_list(sbd.col(out, "when_day")) == [1.0, None, 31.0]


@needs_pandas_2_1
@pytest.mark.parametrize("time_zone", [None, "UTC", "Europe/Paris"])
def test_pandas_arrow_timestamp(time_zone):
    # Non-regression test: pandas columns backed by a pyarrow timestamp were
    # rejected before pandas 3, and failed in to_float32 with pandas 3.
    pa = pytest.importorskip("pyarrow")

    def make_values():
        values = pd.to_datetime(["2020-01-01 10:11:12", None, "2022-12-31 23:59:59"])
        return values if time_zone is None else values.tz_localize(time_zone)

    # fresh objects: casting a numpy-backed series to an ArrowDtype can modify it
    # in place (NaT replaced by the epoch) with some pandas 3 versions
    expected_col = pd.Series(make_values(), name="when")
    col = pd.Series(make_values(), name="when").astype(
        pd.ArrowDtype(pa.timestamp("us", tz=time_zone))
    )
    kwargs = dict(add_total_seconds=True, periodic_encoding="circular")
    out = DatetimeEncoder(**kwargs).fit_transform(col)
    expected = DatetimeEncoder(**kwargs).fit_transform(expected_col)
    assert sbd.column_names(out) == sbd.column_names(expected)
    np.testing.assert_allclose(
        out.to_numpy(dtype="float64", na_value=np.nan),
        expected.to_numpy(dtype="float64", na_value=np.nan),
    )


@needs_pandas_2_1
@pytest.mark.parametrize("pa_type", ["date32", "date64"])
def test_pandas_arrow_date(pa_type):
    # Same as above for the pyarrow date types, for which pandas also does not
    # implement the ``.dt.tz`` accessor.
    pa = pytest.importorskip("pyarrow")

    def make_values():
        return pd.to_datetime(["2020-01-01", None, "2022-12-31"])

    expected_col = pd.Series(make_values(), name="when")
    col = pd.Series(make_values().date, name="when").astype(
        pd.ArrowDtype(getattr(pa, pa_type)())
    )
    out = DatetimeEncoder().fit_transform(col)
    expected = DatetimeEncoder().fit_transform(expected_col)
    assert sbd.column_names(out) == sbd.column_names(expected)
    np.testing.assert_allclose(
        out.to_numpy(dtype="float64", na_value=np.nan),
        expected.to_numpy(dtype="float64", na_value=np.nan),
    )


def test_invalid_resolution(datetime_cols):
    with pytest.raises(ValueError, match=r".*'resolution' options are"):
        DatetimeEncoder(resolution="hello").fit(datetime_cols.datetime)


def test_reject_non_datetime(df_module):
    with pytest.raises(ValueError, match=".*does not have Date or Datetime dtype."):
        DatetimeEncoder().fit_transform(df_module.example_column)


def test_invalid_holidays_country(datetime_cols):
    pytest.importorskip("holidays")
    with pytest.raises(ValueError, match="Unknown country: ZZ for holidays.*"):
        DatetimeEncoder(add_holidays="ZZ").fit(datetime_cols.datetime)


def test_invalid_holidays_param(datetime_cols):
    pytest.importorskip("holidays")
    with pytest.raises(TypeError, match=r"add_holidays must be a .*"):
        DatetimeEncoder(add_holidays=["FR", 42]).fit(datetime_cols.datetime)


# Checking parameters for CircularEncoder and SplineEncoder
@pytest.mark.parametrize(
    "params, transformers",
    [
        (
            dict(
                periodic_encoding="circular",
            ),
            [_CircularEncoder, _CircularEncoder, _CircularEncoder, _CircularEncoder],
        ),
        (
            dict(
                periodic_encoding="spline",
            ),
            [_SplineEncoder, _SplineEncoder, _SplineEncoder, _SplineEncoder],
        ),
    ],
)
def test_correct_parameters(a_datetime_col, params, transformers):
    enc = DatetimeEncoder(**params)

    enc.fit_transform(a_datetime_col)

    assert all(
        isinstance(t, required_t)
        for t, required_t in zip(enc._periodic_encoders.values(), transformers)
    )

    with pytest.raises(ValueError, match="Unsupported value wrongvalue .*"):
        DatetimeEncoder(periodic_encoding="wrongvalue").fit_transform(a_datetime_col)


def test_error_checking_periodic_encoder(a_datetime_col):
    enc = DatetimeEncoder(periodic_encoding="notaparameter")

    with pytest.raises(ValueError, match=r"Unsupported value (\S+) for (\S+)"):
        enc.fit_transform(a_datetime_col)


@pytest.mark.parametrize("func", (_is_date, partial(_get_dt_feature, feature=None)))
def test_error_dispatch(func):
    with pytest.raises(TypeError, match="Expecting a Pandas or Polars Series"):
        func(np.array([1]))


def test_n_splines_default_value(df_module):
    """Check that when `n_splines is None`, it defaults to the `period` value."""
    period = 15
    enc = _SplineEncoder(period=period)
    result = enc.fit_transform(df_module.make_column("when", [20, 20, 20]))
    assert sbd.column_names(result) == [f"when_spline_{i:02d}" for i in range(period)]
