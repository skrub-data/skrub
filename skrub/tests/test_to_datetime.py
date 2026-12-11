from datetime import UTC, date
from functools import partial

import numpy as np
import pandas as pd
import pytest
from sklearn.utils.fixes import parse_version

from skrub import ApplyToCols
from skrub import _dataframe as sbd
from skrub._dispatch import dispatch
from skrub._single_column_transformer import RejectColumn
from skrub._to_datetime import (
    ToDatetime,
    _cast_date_objects,
    _convert_time_zone,
    _epoch_seconds_to_datetime,
    _get_time_zone,
    to_datetime,
)
from skrub.conftest import skip_polars_installed_without_pyarrow

ISO = "%Y-%m-%dT%H:%M:%S"


@dispatch
def strftime(col, format):
    raise NotImplementedError()


@strftime.specialize("pandas")
def _(col, format):
    return col.dt.strftime(format)


@strftime.specialize("polars")
def _(col, format):
    return col.dt.strftime(format)


def to_iso(dt_col):
    return sbd.to_list(strftime(dt_col, ISO))


@pytest.fixture
def datetime_col(df_module):
    return sbd.col(df_module.example_dataframe, "datetime-col")


@skip_polars_installed_without_pyarrow
@pytest.mark.xfail(strict=False)
@pytest.mark.parametrize(
    "format",
    [
        "%Y%m%dT%H%M%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y%m%d",
        "%m/%d/%Y",
        "%d/%m/%Y",
        "%G-W%V-%u",
    ],
)
@pytest.mark.parametrize("provide_format", [False, True])
def test_string_to_datetime(df_module, datetime_col, format, provide_format):
    if not provide_format and (
        format == "%G-W%V-%u"
        or (
            parse_version(pd.__version__) < parse_version("2.0.0")
            and format in ["%Y%m%dT%H%M%S", "%Y-%m-%dT%H:%M:%S.%f"]
        )
    ):
        pytest.xfail(
            "TODO improve datetime parsing, pandas does not find some ISO formats.",
            strict=False,
        )
    as_str = strftime(datetime_col, format)
    if provide_format:
        encoder = ToDatetime(format=format)
    else:
        encoder = ToDatetime()
    as_dt = encoder.fit_transform(as_str)
    assert encoder.format_ == format
    df_module.assert_column_equal(strftime(as_dt, format), as_str)


def test_datetime_to_datetime(datetime_col):
    encoder = ToDatetime(format="xyz")
    assert encoder.fit_transform(datetime_col) is datetime_col
    assert encoder.format_ is None


@skip_polars_installed_without_pyarrow
def test_rejected_columns(df_module):
    with pytest.raises(ValueError, match=".*does not contain strings"):
        ToDatetime().fit_transform(sbd.col(df_module.example_dataframe, "float-col"))
    with pytest.raises(ValueError, match="Could not find a datetime format"):
        ToDatetime().fit_transform(sbd.col(df_module.example_dataframe, "str-col"))
    with pytest.raises(ValueError, match="Failed .* using the format '%d/%m/%Y'"):
        ToDatetime(format="%d/%m/%Y").fit_transform(
            strftime(sbd.col(df_module.example_dataframe, "datetime-col"), "%Y-%m-%d")
        )


@skip_polars_installed_without_pyarrow
def test_transform_failures(datetime_col, df_module):
    encoder = ToDatetime().fit(strftime(datetime_col, ISO))
    test_col = df_module.make_column(
        "", ["2020-01-02T00:20:23", "01/02/2020", "xyz", None]
    )
    transformed = encoder.transform(test_col)
    expected = ["2020-01-02T00:20:23", "????", "????", "????"]
    assert sbd.to_list(sbd.fill_nulls(strftime(transformed, ISO), "????")) == expected


@skip_polars_installed_without_pyarrow
def test_mixed_offsets(df_module):
    s = df_module.make_column(
        "when", ["2020-01-02T08:00:01+02:00", "2020-01-02T08:00:01+04:00"]
    )
    encoder = ToDatetime()
    transformed = encoder.fit_transform(s)
    assert encoder.output_time_zone_ == "UTC"
    assert to_iso(transformed) == [
        "2020-01-02T06:00:01",
        "2020-01-02T04:00:01",
    ]


@skip_polars_installed_without_pyarrow
@pytest.mark.parametrize(
    "values",
    [
        ["2020-01-02T08:00:01Z", "2020-01-03T08:00:01Z"],
        ["2020-01-02T08:00:01Z", "2020-01-03T10:00:01+02:00"],
        ["2020-01-02T08:00:01Z", None],
    ],
)
def test_utc_suffix(df_module, values):
    """The "Z" (Zulu) suffix is parsed with both pandas and polars."""
    s = df_module.make_column("when", values)
    encoder = ToDatetime()
    transformed = encoder.fit_transform(s)
    assert encoder.output_time_zone_ == "UTC"
    expected = [
        "2020-01-02T08:00:01",
        "????" if values[1] is None else "2020-01-03T08:00:01",
    ]
    for out in transformed, encoder.transform(s):
        assert sbd.to_list(sbd.fill_nulls(strftime(out, ISO), "????")) == expected


@skip_polars_installed_without_pyarrow
def test_fit_offset_transform_utc_suffix(df_module):
    fit = df_module.make_column("when", ["2020-01-02T08:00:01+0200"])
    test = df_module.make_column("when", ["2020-01-02T06:00:01Z"])
    encoder = ToDatetime().fit(fit)
    assert to_iso(encoder.transform(test)) == ["2020-01-02T06:00:01"]


def localize(df_module, dt_col, time_zone):
    if df_module.name == "pandas":
        return dt_col.dt.tz_localize(time_zone)
    assert df_module.name == "polars"
    return dt_col.dt.replace_time_zone(time_zone)


def convert(df_module, dt_col, time_zone):
    if df_module.name == "pandas":
        return dt_col.dt.tz_convert(time_zone)
    assert df_module.name == "polars"
    return dt_col.dt.convert_time_zone(time_zone)


def test_fit_aware_transform_naive(df_module, datetime_col):
    aware = localize(df_module, datetime_col, "Europe/Paris")
    encoder = ToDatetime()
    encoder.fit(aware)
    assert encoder.output_time_zone_ == "Europe/Paris"
    assert to_iso(encoder.transform(datetime_col)) == to_iso(
        convert(df_module, localize(df_module, datetime_col, "UTC"), "Europe/Paris")
    )


def test_fit_naive_transform_aware(df_module, datetime_col):
    aware = localize(df_module, datetime_col, "Europe/Paris")
    encoder = ToDatetime()
    encoder.fit(datetime_col)
    assert encoder.output_time_zone_ is None
    assert to_iso(encoder.transform(aware)) == to_iso(convert(df_module, aware, "UTC"))


@pytest.mark.parametrize("source", ["Europe/Paris", "America/Sao_Paulo", "UTC", UTC])
@pytest.mark.parametrize("dest", ["Europe/Paris", "America/Sao_Paulo", "UTC", UTC])
def test_transform_from_a_different_timezone(df_module, datetime_col, source, dest):
    if UTC in (source, dest) and df_module.name == "polars":
        # polars only receives strings as time zones.
        # for pandas we also test with timezone.utc because it results in
        # series where .dt.tz is a standard library timezone rather than a
        # pandas timezone, so it does not have the 'zone' attribute and we must
        # use its '.tzname' method instead.
        return
    fit_col = localize(df_module, datetime_col, source)
    encoder = ToDatetime().fit(fit_col)
    transform_col = convert(df_module, fit_col, dest)
    assert to_iso(encoder.transform(transform_col)) == to_iso(fit_col)


def test_fit_object_column():
    col = pd.Series(["2020-02-01T00:01:02", True])
    with pytest.raises(RejectColumn, match="Could not find a datetime format"):
        ToDatetime().fit(col)


@pytest.mark.parametrize("time_zone", [None, "UTC", "America/Toronto", "Asia/Istanbul"])
def test_polars_date_columns(pl_module, time_zone):
    pl = pl_module.module
    datetime = (
        pl.Series(["2020-02-01T12:01:02"])
        .str.to_datetime()
        .dt.replace_time_zone(time_zone)
    )
    date = datetime.cast(pl.Date)
    encoder = ToDatetime().fit(date)
    assert_equal = pl_module.assert_column_equal
    assert_equal(encoder.transform(datetime), date)
    encoder = ToDatetime().fit(datetime)
    out = encoder.transform(date)
    if time_zone is None:
        assert_equal(out, datetime.dt.truncate("1d"))
    else:
        assert_equal(
            out,
            datetime.dt.truncate("1d")
            .dt.replace_time_zone("UTC")
            .dt.convert_time_zone(time_zone),
        )


def test_to_datetime_func(df_module, datetime_col):
    with pytest.raises(TypeError, match=".*must be .* Series or DataFrame"):
        to_datetime("2020-02-01T00:01:02")
    df_module.assert_column_equal(
        to_datetime(datetime_col), ToDatetime().fit_transform(datetime_col)
    )
    cols = ("datetime-col", "date-col")
    df_module.assert_frame_equal(
        to_datetime(df_module.example_dataframe),
        ApplyToCols(ToDatetime(), cols=cols).fit_transform(df_module.example_dataframe),
    )
    float_col = df_module.example_column
    assert sbd.is_float(float_col)
    assert to_datetime(float_col) is float_col


@pytest.mark.parametrize(
    "func",
    [
        partial(_convert_time_zone, time_zone=None),
        _get_time_zone,
        _epoch_seconds_to_datetime,
    ],
)
def test_error_dispatch(func):
    # Make codecov happy
    with pytest.raises(TypeError, match="Expecting a Pandas or Polars Series"):
        func(np.array([1]))


def test_specific_time_encoding():
    """Test another specific time zone encoding case.
    Not using df_module fixture because it's not intended to test polars.
    """
    from zoneinfo import ZoneInfo

    col = [
        pd.Timestamp(1584226800, unit="s", tz=ZoneInfo("Europe/Paris")),
        pd.Timestamp(1584226801, unit="s", tz=ZoneInfo("Europe/Paris")),
    ]
    assert _get_time_zone(pd.Series(name="dt", data=col)) == "Europe/Paris"


def test_pandas_date_objects():
    """A pandas object column of datetime.date is parsed, not rejected.

    Non-regression test for
    https://github.com/skrub-data/skrub/issues/2084
    """
    col = pd.Series([date(2002, 1, 1), None, date(2003, 2, 2)], name="when")
    assert sbd.is_object(col)

    to_dt = ToDatetime()
    out = to_dt.fit_transform(col)
    assert sbd.is_any_date(out)
    assert out[0] == pd.Timestamp("2002-01-01")
    assert pd.isna(out[1])

    transformed = to_dt.transform(pd.Series([date(2005, 5, 5)], name="when"))
    assert transformed[0] == pd.Timestamp("2005-05-05")


def test_cast_date_objects_converts_date_objects(df_module):
    """A column of datetime.date objects is treated as a date column."""
    col = df_module.make_column("when", [date(2002, 1, 1), None, date(2003, 2, 2)])
    out = _cast_date_objects(col)
    assert sbd.is_any_date(out)


def test_cast_date_objects_empty_column_unchanged(df_module):
    """An all-null column has nothing to sample: returned unchanged."""
    col = df_module.make_column("when", [None, None])
    assert _cast_date_objects(col) is col


def test_cast_date_objects_non_date_column_unchanged(df_module):
    """Columns that are not all dates are returned unchanged."""
    col = df_module.make_column("when", ["hello", "world"])
    assert _cast_date_objects(col) is col


def test_cast_date_objects_conversion_failure_unchanged(monkeypatch):
    """If pd.to_datetime raises, the column is returned unchanged."""
    col = pd.Series([date(2002, 1, 1), date(2003, 2, 2)], name="when")

    def fail(*args, **kwargs):
        raise ValueError("could not convert")

    monkeypatch.setattr("skrub._to_datetime.pd.to_datetime", fail)
    assert _cast_date_objects(col) is col


def test_object_column_that_is_not_dates_is_still_rejected():
    with pytest.raises(RejectColumn, match="Could not find a datetime format"):
        ToDatetime().fit_transform(pd.Series(["hello", "world"], name="when"))

    with pytest.raises(RejectColumn):
        ToDatetime().fit_transform(pd.Series([date(2002, 1, 1), "hello"], name="when"))


@pytest.mark.parametrize("values", [[1640995200, None], [1640995200.0, None]])
def test_epoch_seconds(df_module, values):
    col = df_module.make_column("ts", values)
    encoder = ToDatetime(epoch_seconds=True)
    out = encoder.fit_transform(col)
    assert sbd.is_any_date(out)
    assert encoder.format_ is None
    assert encoder.output_time_zone_ is None
    assert sbd.to_list(sbd.fill_nulls(strftime(out, ISO), "????")) == [
        "2022-01-01T00:00:00",
        "????",
    ]
    transformed = encoder.transform(df_module.make_column("ts", [0, 86400]))
    assert sbd.dtype(transformed) == encoder.output_dtype_
    assert to_iso(transformed) == ["1970-01-01T00:00:00", "1970-01-02T00:00:00"]


def test_epoch_seconds_fractional(df_module):
    col = df_module.make_column("ts", [1640995200.5])
    out = ToDatetime(epoch_seconds=True).fit_transform(col)
    assert sbd.to_list(strftime(out, "%Y-%m-%dT%H:%M:%S.%f"))[0].startswith(
        "2022-01-01T00:00:00.5"
    )


@skip_polars_installed_without_pyarrow
def test_epoch_seconds_polars_nan():
    pl = pytest.importorskip("polars")

    col = pl.Series("ts", [1640995200.0, float("nan")])
    out = ToDatetime(epoch_seconds=True).fit_transform(col)
    assert to_iso(out) == ["2022-01-01T00:00:00", None]


@pytest.mark.parametrize("bad_value", [1e20, -1e20, float("inf"), float("-inf")])
def test_epoch_seconds_fit_transform_rejects_out_of_range_values(df_module, bad_value):
    col = df_module.make_column("ts", [1640995200, bad_value])
    with pytest.raises(RejectColumn, match="seconds since epoch"):
        ToDatetime(epoch_seconds=True).fit_transform(col)


@pytest.mark.parametrize("bad_value", [1e20, -1e20, float("inf"), float("-inf")])
def test_epoch_seconds_transform_coerces_bad_values(df_module, bad_value):
    encoder = ToDatetime(epoch_seconds=True)
    encoder.fit_transform(df_module.make_column("ts", [1640995200]))

    out = encoder.transform(df_module.make_column("ts", [1640995200, bad_value]))
    values = sbd.to_list(out)
    assert not pd.isna(values[0])
    assert pd.isna(values[1])


def test_epoch_seconds_pandas_checks_bounds_before_conversion(monkeypatch):
    to_datetime = pd.to_datetime

    def old_pandas_to_datetime(values, unit, errors):
        if isinstance(values, pd.Series) and (values == 1e20).any():
            return pd.Series(
                [pd.Timestamp("1970-01-01")] * len(values),
                index=values.index,
                name=values.name,
            )
        return to_datetime(values, unit=unit, errors=errors)

    monkeypatch.setattr("skrub._to_datetime.pd.to_datetime", old_pandas_to_datetime)

    col = pd.Series([1640995200, 1e20], name="ts")
    out = _epoch_seconds_to_datetime(col, strict=False)
    assert not pd.isna(out.iloc[0])
    assert pd.isna(out.iloc[1])

    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        _epoch_seconds_to_datetime(col, strict=True)


def test_epoch_seconds_pandas_falls_back_when_conversion_raises(monkeypatch):
    to_datetime = pd.to_datetime

    def old_pandas_to_datetime(values, unit, errors):
        if isinstance(values, pd.Series):
            raise OverflowError("batch conversion overflow")
        if values == 0:
            raise pd.errors.OutOfBoundsDatetime("out of bounds")
        return to_datetime(values, unit=unit, errors=errors)

    monkeypatch.setattr("skrub._to_datetime.pd.to_datetime", old_pandas_to_datetime)
    col = pd.Series([1640995200, 0], name="ts")

    out = _epoch_seconds_to_datetime(col, strict=False)
    assert not pd.isna(out.iloc[0])
    assert pd.isna(out.iloc[1])

    with pytest.raises(OverflowError, match="batch conversion"):
        _epoch_seconds_to_datetime(col, strict=True)


def test_epoch_seconds_pandas_coerces_non_real_values():
    col = pd.Series([1 + 2j], name="ts")

    out = _epoch_seconds_to_datetime(col, strict=False)
    assert pd.isna(out.iloc[0])

    with pytest.raises(pd.errors.OutOfBoundsDatetime):
        _epoch_seconds_to_datetime(col, strict=True)


def test_epoch_seconds_cannot_be_combined_with_format():
    with pytest.raises(ValueError, match="format cannot be set"):
        ToDatetime(format="%Y", epoch_seconds=True).fit_transform(pd.Series([0]))


def test_epoch_seconds_transform_rejects_format_set_after_fit():
    encoder = ToDatetime().fit(pd.Series(["2022-01-01"], name="ts"))
    encoder.epoch_seconds = True
    encoder.format = "%Y"

    with pytest.raises(ValueError, match="format cannot be set"):
        encoder.transform(pd.Series([0], name="ts"))


def test_epoch_seconds_default_rejects_numbers(df_module):
    col = df_module.make_column("ts", [1640995200])
    with pytest.raises(RejectColumn, match="does not contain strings"):
        ToDatetime().fit_transform(col)


def test_epoch_seconds_rejects_bool(df_module):
    col = df_module.make_column("ts", [True, False])
    with pytest.raises(RejectColumn, match="does not contain strings"):
        ToDatetime(epoch_seconds=True).fit_transform(col)


def test_epoch_seconds_conversion_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("could not convert")

    monkeypatch.setattr("skrub._to_datetime._epoch_seconds_to_datetime", fail)
    col = pd.Series([1640995200], name="ts")
    with pytest.raises(RejectColumn, match="seconds since epoch"):
        ToDatetime(epoch_seconds=True).fit_transform(col)


@skip_polars_installed_without_pyarrow
def test_epoch_seconds_still_parses_strings(df_module):
    col = df_module.make_column("ts", ["2022-01-01T00:00:00"])
    encoder = ToDatetime(epoch_seconds=True)
    assert to_iso(encoder.fit_transform(col)) == ["2022-01-01T00:00:00"]
    assert encoder.format_ == ISO
