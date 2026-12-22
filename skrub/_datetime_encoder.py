"""
This module provides the implementation of the DatetimeEncoder.
"""

from collections.abc import Collection
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer
from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
from ._dispatch import dispatch
from ._single_column_transformer import RejectColumn, SingleColumnTransformer
from ._sklearn_compat import TransformerTags
from ._utils import import_optional_dependency

__all__ = ["DatetimeEncoder"]

_TIME_LEVELS = [
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "microsecond",
    "nanosecond",
]

_DEFAULT_ENCODING_PERIODS = {
    "month": 12,
    "day": 30,
    "hour": 24,
    "weekday": 7,
}
_DEFAULT_ENCODING_SPLINES = {
    "month": 12,
    "day": 4,
    "hour": 12,
    "weekday": 7,
}


@dispatch
def _is_date(col):
    # Avoid circular import
    from ._dispatch import raise_dispatch_unregistered_type

    raise_dispatch_unregistered_type(col, kind="Series")


@_is_date.specialize("pandas", argument_type="Column")
def _is_date_pandas(col):
    col = sbd.drop_nulls(col)
    if col.dt.tz is not None:
        return False
    return (col.dt.normalize() == col).all()


@_is_date.specialize("polars", argument_type="Column")
def _is_date_polars(col):
    import polars as pl

    # Only Datetime has a time_zone attribute; the Date dtype does not.
    if col.dtype == pl.Datetime and col.dtype.time_zone is not None:
        return False
    return (col.dt.date() == col).all()


@dispatch
def _get_dt_feature(col, feature):
    # Avoid circular import
    from ._dispatch import raise_dispatch_unregistered_type

    raise_dispatch_unregistered_type(col, kind="Series")


@_get_dt_feature.specialize("pandas", argument_type="Column")
def _get_dt_feature_pandas(col, feature):
    if feature == "total_seconds":
        if col.dt.tz is None:
            epoch = datetime(1970, 1, 1)
        else:
            epoch = datetime(1970, 1, 1, tzinfo=UTC)
        return ((col - epoch) / pd.Timedelta("1s")).astype("float32")
    if feature == "weekday":
        return col.dt.day_of_week + 1
    if feature == "day_of_year":
        return col.dt.day_of_year
    if feature.startswith("holidays_"):
        country_iso = feature.split("_")[1]
        return _is_holidays_pandas(col, country_iso)

    assert feature in _TIME_LEVELS
    return getattr(col.dt, feature)


@_get_dt_feature.specialize("polars", argument_type="Column")
def _get_dt_feature_polars(col, feature):
    import polars as pl

    if feature == "total_seconds":
        return (col.dt.timestamp(time_unit="ms") / 1000).cast(pl.Float32)
    if feature == "day_of_year":
        return col.dt.ordinal_day()
    if feature.startswith("holidays_"):
        country_iso = feature.split("_")[1]
        return _is_holidays_polars(col, country_iso)

    assert feature in _TIME_LEVELS + ["weekday"]
    return getattr(col.dt, feature)()


def _is_holidays_pandas(col, country):
    holidays = import_optional_dependency(
        "holidays",
        extra="The holidays package is needed when using the add_holidays "
        "parameter of DatetimeEncoder.",
    )

    try:
        country_holidays = holidays.country_holidays(country)
    except NotImplementedError:
        raise ValueError(
            f"Unknown country: {country} for holidays "
            "You could find supported country code in "
            "'holidays.list_supported_countries().keys()'"
        )

    # be wary that None gives NaT and only isnull or isna could test it
    return col.apply(lambda x: False if pd.isnull(x) else x in country_holidays)


def _is_holidays_polars(col, country):
    holidays = import_optional_dependency(
        "holidays",
        extra="The holidays package is needed when using the add_holidays "
        "parameter of DatetimeEncoder.",
    )

    # holidays dictionary is 'lazy' so we need to warm it up with
    # existing years
    # Only needed for polars's is_in (not needed with less performant
    # map_elements)
    unique_years = col.dt.year().drop_nulls().unique().to_list()
    try:
        country_holidays = holidays.country_holidays(
            country=country, years=unique_years
        )
    except NotImplementedError:
        raise ValueError(
            f"Unknown country: {country} for holidays "
            "You could find supported country code in "
            "'holidays.list_supported_countries().keys()'"
        )

    return col.dt.date().is_in(list(country_holidays))


class DatetimeEncoder(SingleColumnTransformer):
    """
    Extract temporal features such as month, day of the week, … from a datetime column.

    The ``DatetimeEncoder`` converts datetime features to numerical features that
    can be used by learners. It separates each datetime in its parts (year, month,
    day, etc.), and can add new features based on the datetime (weekday, seconds
    from epoch, day of year). Circular or spline-based periodic features may also
    be included.

    Parameters
    ----------
    resolution : str or None, default="hour"
        If a string, extract up to this resolution. Must be "year", "month",
        "day", "hour", "minute", "second", "microsecond", or "nanosecond". For
        example, ``resolution="day"`` generates the features "year", "month",
        and "day" only. If the input column contains dates with no time
        information, time features ("hour", "minute", … ) and no timezone are
        never extracted.
        If ``None``, the features listed above are not extracted (but day of
        the week and total seconds may still be extracted, see below).

    add_weekday : bool, default=False
        Extract the day of the week as a numerical feature from 1 (Monday) to 7
        (Sunday).

    add_total_seconds : bool, default=True
        Add the total number of seconds since the Unix epoch (00:00:00 UTC on 1
        January 1970).

    add_day_of_year : bool, default=False
        Add the day of year (ordinal day) as an integer in the range 1 to 365 (or
        366 in the case of leap years). January 1st will be day 1, December 31st
        will be day 365 on non-leap years.

    add_holidays: string or string list, string is the country ISO code, default=None
        Add a binary variable with value 1.0 if the day is holiday in the country
        or 0.0 if not.
        This requires the holidays package to be installed.
        For supported countries and ISO code please refer to:
        `holidays documentation <https://holidays.readthedocs.io/en/latest/#available-countries>`_

    periodic_encoding : 'circular', 'spline', or None, default=None
        Add periodic features with different granularities. Add periodic features
        using either trigonometric (``circular``) or ``spline`` encoding.
        If ``None``, no periodic encoding is applied.

    Attributes
    ----------
    extracted_features_ : list of strings
        The features that are extracted, a subset of ["year", …, "nanosecond",
        "weekday", "total_seconds", "day_of_year"]. If ``periodic_encoding`` is set to
        either ``circular`` or ``spline``, the extracted periodic features will also be
        added. Given a feature named ``date``, new features will be named
        ``date_month_circular_0``, ``date_month_circular_1`` etc., or
        ``date_month_spline_00``, ``date_month_spline_01`` etc., accordingly.

    See Also
    --------
    ToDatetime :
        Convert strings to datetimes.

    Notes
    -----
    All extracted features are provided as float32 columns.

    No timezone conversion is performed: if the input column is timezone aware, the
    extracted features will be in the column's timezone.

    An input column that does not have a Date or Datetime dtype will be
    rejected by raising a :class:`~core.RejectColumn` exception. See ``ToDatetime`` for
    converting strings to proper datetimes.
    **Note:** the :class:`~skrub.TableVectorizer` only sends datetime columns to its
    ``datetime_encoder``. Therefore it is always safe to use a ``DatetimeEncoder`` as
    the :class:`~skrub.TableVectorizer`'s ``datetime_encoder`` parameter.

    The ``DatetimeEncoder`` uses hardcoded values for generating periodic features.
    The period of each feature is:

    - ``month``: 12 (month in year)
    - ``day``: 30 (day in month)
    - ``hour``: 24 (hour in day)
    - ``weekday``: 7 (day in week)

    Additionally, we specify the number of splines for each feature to avoid
    generating too many features:

    - ``month``: 12
    - ``day``: 4
    - ``hour``: 12
    - ``weekday``: 7

    Examples
    --------
    >>> import pandas as pd
    >>> login = pd.to_datetime(
    ...     pd.Series(
    ...         ["2024-05-13T12:05:36", None, "2024-05-15T13:46:02"], name="login")
    ... )
    >>> login
    0   2024-05-13 12:05:36
    1                   NaT
    2   2024-05-15 13:46:02
    Name: login, dtype: datetime64[...]
    >>> from skrub import DatetimeEncoder
    >>> DatetimeEncoder().fit_transform(login)
       login_year  login_month  login_day  login_hour  login_total_seconds
    0      2024.0          5.0       13.0        12.0         1.715602e+09
    1         NaN          NaN        NaN         NaN                  NaN
    2      2024.0          5.0       15.0        13.0         1.715781e+09

    We can ask for a finer resolution:

    >>> DatetimeEncoder(resolution='second', add_total_seconds=False).fit_transform(
    ...     login
    ... )
       login_year  login_month  login_day  login_hour  login_minute  login_second
    0      2024.0          5.0       13.0        12.0           5.0          36.0
    1         NaN          NaN        NaN         NaN           NaN           NaN
    2      2024.0          5.0       15.0        13.0          46.0           2.0

    We can also ask for the day of the week. The week starts at 1 on Monday and ends
    at 7 on Sunday. This is consistent with the
    `ISO week date system <https://en.wikipedia.org/wiki/ISO_week_date>`_,
    the standard library
    :meth:`datetime.isoweekday() <python:datetime.datetime.isoweekday>` and polars
    :meth:`weekday <polars:polars.Series.dt.weekday>`, but not with pandas
    :attr:`day_of_week <pandas:pandas.Series.dt.day_of_week>`, which counts days from 0.

    >>> login.dt.strftime('%A = %w')
    0       Monday = 1
    1              NaN
    2    Wednesday = 3
    Name: login, dtype: ...
    >>> login.dt.day_of_week
    0    0.0
    1    NaN
    2    2.0
    Name: login, dtype: float64
    >>> DatetimeEncoder(add_weekday=True, add_total_seconds=False).fit_transform(login)
       login_year  login_month  login_day  login_hour  login_weekday
    0      2024.0          5.0       13.0        12.0            1.0
    1         NaN          NaN        NaN         NaN            NaN
    2      2024.0          5.0       15.0        13.0            3.0

    When a column contains only dates without time information, the time features
    are discarded, regardless of ``resolution``.

    >>> birthday = pd.to_datetime(
    ...     pd.Series(['2024-04-14', '2024-05-15'], name='birthday')
    ... )
    >>> encoder = DatetimeEncoder(resolution='second')
    >>> encoder.fit_transform(birthday)
       birthday_year  birthday_month  birthday_day  birthday_total_seconds
    0         2024.0             4.0          14.0            1.713053e+09
    1         2024.0             5.0          15.0            1.715731e+09
    >>> encoder.extracted_features_
    ['year', 'month', 'day', 'total_seconds']
    >>> encoder.all_outputs_
    ['birthday_year', 'birthday_month', 'birthday_day', 'birthday_total_seconds']

    (The number of seconds since Epoch can still be extracted but not "hour",
    "minute", etc.)

    Non-datetime columns are rejected by raising a :class:`~core.RejectColumn`
    exception.

    >>> s = pd.Series(['2024-04-14', '2024-05-15'], name='birthday')
    >>> s
    0    2024-04-14
    1    2024-05-15
    Name: birthday, dtype: ...
    >>> DatetimeEncoder().fit_transform(s)
    Traceback (most recent call last):
        ...
    skrub.core.RejectColumn: Column 'birthday' does not have Date or Datetime dtype.

    :class:`ToDatetime`: can be used for converting strings to datetimes.

    >>> from skrub import ToDatetime
    >>> from sklearn.pipeline import make_pipeline
    >>> make_pipeline(ToDatetime(), DatetimeEncoder()).fit_transform(s)
       birthday_year  birthday_month  birthday_day  birthday_total_seconds
    0         2024.0             4.0          14.0            1.713053e+09
    1         2024.0             5.0          15.0            1.715731e+09

    **Time zones**

    If the input column has a time zone, the extracted features are in this time zone.

    >>> login = pd.to_datetime(
    ...     pd.Series(
    ...         ["2024-05-13T12:05:36", None, "2024-05-15T13:46:02"], name="login")
    ... ).dt.tz_localize('Europe/Paris')
    >>> encoder = DatetimeEncoder()
    >>> encoder.fit_transform(login)['login_hour']
    0    12.0
    1     NaN
    2    13.0
    Name: login_hour, dtype: float32

    No special care is taken to convert inputs to ``transform`` to the same time
    zone as the column the encoder was fitted on. The features are always in the
    time zone of the input.

    >>> login_sp = login.dt.tz_convert('America/Sao_Paulo')
    >>> login_sp
    0   2024-05-13 07:05:36-03:00
    1                         NaT
    2   2024-05-15 08:46:02-03:00
    Name: login, dtype: datetime64[..., America/Sao_Paulo]
    >>> encoder.transform(login_sp)['login_hour']
    0    7.0
    1    NaN
    2    8.0
    Name: login_hour, dtype: float32

    To ensure datetime columns are in a consistent timezones, use ``ToDatetime``.

    >>> encoder = make_pipeline(ToDatetime(), DatetimeEncoder())
    >>> encoder.fit_transform(login)['login_hour']
    0    12.0
    1     NaN
    2    13.0
    Name: login_hour, dtype: float32
    >>> encoder.transform(login_sp)['login_hour']
    0    12.0
    1     NaN
    2    13.0
    Name: login_hour, dtype: float32

    Here we can see the Sao Paulo input of the encoder has been converted back to the
    time zone used during the fitting and that we get the same result for "hour".

    **Holidays**

    Provided the `holidays` package is installed, a binary feature is_holidays_COUNTRY-ISO-CODE
    is extracted. You can pass a single ISO code or a list of ISO code.
    Supported ISOs are available in `holidays documentation <https://holidays.readthedocs.io/en/latest/#available-countries>`_

    For example for France (iso "FR"):

    >>> birthday = pd.to_datetime(pd.Series([
    ...     "2020-01-01",
    ...     None,
    ...     "2018-11-11",
    ...     "2026-10-20"
    ... ], name='birthday'))
    >>> encoder = DatetimeEncoder(add_holidays="FR")
    >>> encoder.fit_transform(birthday)  # doctest: +SKIP
       birthday_year  birthday_month  birthday_day  birthday_total_seconds  birthday_holidays_FR
    0         2020.0             1.0           1.0            1.577837e+09                   1.0
    1            NaN             NaN           NaN                     NaN                   NaN
    2         2018.0            11.0          11.0            1.541894e+09                   1.0
    3         2026.0            10.0          20.0            1.792454e+09                   0.0

    And for a list including USA (iso "US") and Canada (ios "CA"):
    >>> birthday = pd.to_datetime(pd.Series([
    ...     "2020-01-01",
    ...     None,
    ...     "2018-11-11",
    ...     "2026-10-20"
    ... ], name='birthday'))
    >>> encoder = DatetimeEncoder(add_holidays=["US", "CA"])
    >>> encoder.fit_transform(birthday)  # doctest: +SKIP
       birthday_year  birthday_month  birthday_day  birthday_total_seconds  birthday_holidays_US  birthday_holidays_CA
    0         2020.0             1.0           1.0            1.577837e+09                   1.0                   1.0
    1            NaN             NaN           NaN                     NaN                   NaN                   NaN
    2         2018.0            11.0          11.0            1.541894e+09                   1.0                   0.0
    3         2026.0            10.0          20.0            1.792454e+09                   0.0                   0.0


    The DatetimeEncoder can also create new features based on either trigonometric
    functions or splines by setting ``periodic_encoder="circular"`` or
    ``periodic_encoder="spline"`` respectively.
    See `this example <https://scikit-learn.org/stable/auto_examples/applications/plot_cyclical_feature_engineering.html>`_
    in scikit-learn to know more about cyclical feature engineering.

    >>> encoder = make_pipeline(ToDatetime(), DatetimeEncoder(periodic_encoding="circular"))
    >>> encoder.fit_transform(login)
       login_year  ...  login_hour_circular_1
    0      2024.0  ...              -1.000000
    1         NaN  ...                    NaN
    2      2024.0  ...              -0.965926

    Added features can be explored using ``DatetimeEncoder.all_outputs_``:

    >>> encoder[-1].all_outputs_
    ['login_year', 'login_total_seconds', 'login_month_circular_0', 'login_month_circular_1',
        'login_day_circular_0', 'login_day_circular_1', 'login_hour_circular_0', 'login_hour_circular_1']
    """  # noqa: E501

    def __init__(
        self,
        resolution="hour",
        add_weekday=False,
        add_total_seconds=True,
        add_day_of_year=False,
        periodic_encoding=None,
        add_holidays=None,
    ):
        self.resolution = resolution
        self.add_weekday = add_weekday
        self.add_total_seconds = add_total_seconds
        self.add_day_of_year = add_day_of_year
        self.periodic_encoding = periodic_encoding
        self.add_holidays = add_holidays

    def fit_transform(self, column, y=None):
        """Fit the encoder and transform a column.

        Parameters
        ----------
        column : pandas or polars Series with dtype Date or Datetime
            The input to transform.

        y : None
            Ignored.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """
        del y
        self._check_params()
        if not sbd.is_any_date(column):
            raise RejectColumn(
                f"Column {sbd.name(column)!r} does not have Date or Datetime dtype."
            )
        column = sbd.arrow_datetime_to_numpy(column)
        if self.resolution is None:
            self.extracted_features_ = []
        else:
            idx_level = _TIME_LEVELS.index(self.resolution)
            if _is_date(column):
                idx_level = min(idx_level, _TIME_LEVELS.index("day"))
            self.extracted_features_ = _TIME_LEVELS[: idx_level + 1]
        if self.add_total_seconds:
            self.extracted_features_.append("total_seconds")
        if self.add_weekday:
            self.extracted_features_.append("weekday")
        if self.add_day_of_year:
            self.extracted_features_.append("day_of_year")
        if self.add_holidays:
            isos = self.add_holidays
            match isos:
                case str():
                    self.extracted_features_.append(f"holidays_{isos}")
                case Collection() if all(isinstance(iso, str) for iso in isos):
                    self.extracted_features_.extend([f"holidays_{iso}" for iso in isos])
                case _:
                    raise TypeError(
                        "add_holidays must be a single string or a list of strings, "
                        f"got: {isos!r}"
                    )

        col_name = sbd.name(column)

        # Adding transformers for periodic encoding
        self._periodic_encoders = {}
        if self.periodic_encoding is not None:
            encoding_levels = [
                feature
                for feature in self.extracted_features_
                if feature in _DEFAULT_ENCODING_PERIODS
            ]
            for enc_feature in encoding_levels:
                if self.periodic_encoding == "circular":
                    self._periodic_encoders[enc_feature] = _CircularEncoder(
                        period=_DEFAULT_ENCODING_PERIODS[enc_feature]
                    )
                elif self.periodic_encoding == "spline":
                    self._periodic_encoders[enc_feature] = _SplineEncoder(
                        period=_DEFAULT_ENCODING_PERIODS[enc_feature],
                        n_splines=_DEFAULT_ENCODING_SPLINES[enc_feature],
                    )
            self.all_outputs_ = [
                f"{col_name}_{f}"
                for f in self.extracted_features_
                if f not in encoding_levels
            ]

            for enc_feature, transformer in self._periodic_encoders.items():
                feat_to_encode = _get_dt_feature(column, enc_feature)
                feat_name = sbd.name(feat_to_encode) + "_" + enc_feature
                feat_to_encode = sbd.rename(feat_to_encode, feat_name)
                # Filling null values for periodc encoder
                transformer.fit(self._fill_nulls(feat_to_encode))
                self.all_outputs_ += transformer.all_outputs_
        else:
            self.all_outputs_ = [f"{col_name}_{f}" for f in self.extracted_features_]

        return self.transform(column)

    def transform(self, column):
        """Transform a column.

        Parameters
        ----------
        column : pandas or polars Series with dtype Date or Datetime
            The input to transform.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """
        check_is_fitted(self, "all_outputs_")
        # Extract the features from datetime64 values: pyarrow needs a time zone
        # database for the .dt accessors on time-zone-aware timestamps, which
        # Windows lacks by default, and pandas does not implement .dt.tz for
        # pyarrow dates.
        column = sbd.arrow_datetime_to_numpy(column)
        name = sbd.name(column)

        # Checking again which values are null if calling only transform
        not_nulls = ~sbd.is_null(column)
        # Replacing filled values back with nulls
        null_mask = sbd.copy_index(column, sbd.all_null_like(sbd.to_float32(column)))

        all_extracted = []
        new_features = []
        for feature in self.extracted_features_:
            if feature not in self._periodic_encoders:
                extracted = _get_dt_feature(column, feature).rename(f"{name}_{feature}")
                extracted = sbd.to_float32(extracted)
                all_extracted.append(extracted)
            else:
                transformer = self._periodic_encoders[feature]
                feat = _get_dt_feature(column, feature)
                # filling nulls only to the feature passed to the periodic encoder
                transformed = transformer.transform(self._fill_nulls(feat))
                new_features.append(transformed)

        # Setting the index back to that of the input column (pandas shenanigans)
        X_out = sbd.copy_index(column, sbd.make_dataframe_like(column, all_extracted))
        X_out = sbd.concat(X_out, *new_features, axis=1)

        self.all_outputs_ = sbd.column_names(X_out)

        # Censoring all the null features
        X_out = sbd.where_row(X_out, not_nulls, null_mask)

        return X_out

    def _fill_nulls(self, column):
        # Fill all null values in the column with an arbitrary value
        # This value will be replaced by nulls at the end of the transformation
        fill_value = 0

        return sbd.fill_nulls(column, fill_value)

    def _check_params(self):
        allowed = _TIME_LEVELS + [None]
        if self.resolution not in allowed:
            raise ValueError(
                f"'resolution' options are {allowed}, got {self.resolution!r}."
            )

        if self.periodic_encoding not in [None, "circular", "spline"]:
            raise ValueError(
                f"Unsupported value {self.periodic_encoding} for periodic_encoding."
            )

    def _more_tags(self):
        return {"preserves_dtype": []}

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.transformer_tags = TransformerTags(preserves_dtype=[])
        return tags

    def get_feature_names_out(self, input_features=None):
        """Get output feature names for transformation.

        Parameters
        ----------
        input_features : array-like of str or None, default=None
            Ignored.

        Returns
        -------
        feature_names_out : ndarray of str objects
            Transformed feature names.
        """
        check_is_fitted(self, "all_outputs_")
        return self.all_outputs_


class _BasePeriodicEncoder(SingleColumnTransformer):
    """Base class for periodic encoders."""

    def __init__(self, period=24):
        self.period = period

    def _post_process(self, X, new_features):
        result = sbd.make_dataframe_like(X, dict(zip(self.all_outputs_, new_features)))
        return sbd.copy_index(X, result)

    def get_feature_names_out(self, input_features=None):
        """Return a list of features generated by the transformer.

        Each feature has format ``{input_name}_{n_component}`` where ``input_name``
        is the name of the input column, or a default name for the encoder, and
        ``n_component`` is the idx of the specific feature.

        Parameters
        ----------
        input_features : None
            The input features. Ignored, only here for compatibility.

        Returns
        -------
        list of str
            The list of feature names.
        """
        check_is_fitted(self, "n_components_")
        num_digits = len(str(self.n_components_ - 1))
        return [
            f"{self.input_name_}_{str(i).zfill(num_digits)}"
            for i in range(self.n_components_)
        ]


class _SplineEncoder(_BasePeriodicEncoder):
    """Generate univariate B-spline bases for features.

    This encoder will apply the scikit-learn SplineTransformer to the given
    column and produce a dataframe with the encoded features as output.

    Parameters
    ----------
    period : int, default=24
        Period of the feature to be used as base for the periodic extrapolation
        at the boundaries of the data.

    n_splines : int or None, default=None
        Number of splines (features) to be generated. If set to None, ``n_splines``
        is set to be equal to ``period``.

    degree : int, default=3
        Degree of the polynomial used as the spline basis. Must be a non-negative
        integer.
    """

    def __init__(self, period=24, n_splines=None, degree=3):
        super().__init__(period=period)
        self.n_splines = n_splines
        self.degree = degree

    def _periodic_spline_transformer(self):
        n_splines = self.period if self.n_splines is None else self.n_splines
        n_knots = n_splines + 1  # periodic and include_bias is True
        return SplineTransformer(
            degree=self.degree,
            n_knots=n_knots,
            knots=np.linspace(0, self.period, n_knots).reshape(n_knots, 1),
            extrapolation="periodic",
            include_bias=True,
        )

    def fit_transform(self, X, y=None):
        """Fit the encoder and transform a column.

        Parameters
        ----------
        X : pandas or polars Series with dtype Date or Datetime
            The input to transform.

        y : None
            Ignored.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """

        del y

        self.transformer_ = self._periodic_spline_transformer()

        X_out = self.transformer_.fit_transform(sbd.to_numpy(X).reshape(-1, 1))

        self.n_components_ = X_out.shape[1]

        # TODO: this will raise an error if X is None, but it should not happen
        # since this function is always called by the DatetimeEncoder
        # If we decide to expose this class, we should handle the case where X is None
        # See https://github.com/skrub-data/skrub/pull/1405
        self.input_name_ = sbd.name(X) + "_spline"
        self.all_outputs_ = self.get_feature_names_out()

        return self._post_process(X, X_out.T)

    def transform(self, X):
        """Transform a column.

        Parameters
        ----------
        X : pandas or polars Series with dtype Date or Datetime
            The input to transform.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """

        X_out = self.transformer_.transform(sbd.to_numpy(X).reshape(-1, 1))

        return self._post_process(X, X_out.T)


class _CircularEncoder(_BasePeriodicEncoder):
    """Generate trigonometric features for the given feature.

    This encoder will generate two features corresponding to the sine and cosine
    of the feature, based on the given period as output.

    Parameters
    ----------
    period : int, default = 24
        Period to be used as basis of the trigonometric function.
    """

    def fit_transform(self, X, y=None):
        """Fit the encoder and transform a column.

        Parameters
        ----------
        X : pandas or polars Series with dtype Date or Datetime
            The input to transform.

        y : None
            Ignored.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """

        del y

        new_features = [
            np.sin(X / self.period * 2 * np.pi),
            np.cos(X / self.period * 2 * np.pi),
        ]

        self.n_components_ = 2

        # TODO: this will raise an error if X is None, but it should not happen
        # since this function is always called by the DatetimeEncoder
        # If we decide to expose this class, we should handle the case where X is None
        # See https://github.com/skrub-data/skrub/pull/1405
        self.input_name_ = sbd.name(X) + "_circular"
        self.all_outputs_ = self.get_feature_names_out()

        return self._post_process(X, new_features)

    def transform(self, X):
        """Transform a column.

        Parameters
        ----------
        X : pandas or polars Series with dtype Date or Datetime
            The input to transform.

        Returns
        -------
        transformed : DataFrame
            The extracted features.
        """

        new_features = [
            np.sin(X / self.period * 2 * np.pi),
            np.cos(X / self.period * 2 * np.pi),
        ]

        return self._post_process(X, new_features)
