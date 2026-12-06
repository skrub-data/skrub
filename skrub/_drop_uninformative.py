import numbers

from sklearn.utils.validation import check_is_fitted

from . import _dataframe as sbd
from ._single_column_transformer import SingleColumnTransformer

__all__ = ["DropUninformative"]


class DropUninformative(SingleColumnTransformer):
    """Drop column if it is found to be uninformative according to various criteria.

    Columns are considered "uninformative" if the fraction of missing values is larger
    than a threshold, or if they contain one unique value.

    Parameters
    ----------
    drop_if_constant : bool, default=False
        If True, drop the column if it contains only one unique value. Missing values
        count as one additional distinct value.

    drop_null_fraction : float or None, default=1.0
        Drop columns with a fraction of missing values larger than threshold. If None,
        keep the column even if all its values are missing.

    variance_threshold : float or None, default=None
        Drop numeric columns whose variance is lower than or equal to this
        threshold. The variance is the population variance (``ddof=0``) computed
        on the non-missing values only. This check is independent of
        ``drop_if_constant`` and is applied only to numeric columns; non-numeric
        columns are never dropped by it. If None, the variance is not checked.

        The appropriate value of the threshold depends on the scale of the data,
        so it must be chosen for each dataset. A threshold of 0 drops numeric
        columns whose non-missing values are all equal.

    Attributes
    ----------
    drop_ : bool
        Whether the column was found to be uninformative and should be dropped.

    See Also
    --------
    Cleaner :
        A full-frame transformer (as opposed to single column) that can
        drop columns with missing values.

    DropCols :
        Dropping cols by name, dtypes, or general skrub selectors.

    DropSimilar :
        Drops columns too closely correlated to the dataframe's other columns.

    Notes
    -----
    A column is considered to be "uninformative" if one or more of the following
    issues are found:

    - The fraction of missing values is larger than a certain fraction (by default,
      all values must be null for the column to be dropped).
    - The column includes only one unique value (the column is constant). Missing
      values are considered a separate value.
    - The column is numeric and the variance of its non-missing values is lower
      than or equal to ``variance_threshold``.

    Because the variance is computed only on the non-missing values, the two
    checks on constant columns can behave differently when there are missing
    values: a column such as ``[1, 1, None]`` is kept by ``drop_if_constant=True``
    (the missing value counts as a second distinct value), but it is dropped by
    ``variance_threshold=0``.

    Examples
    --------
    >>> from skrub import DropUninformative
    >>> import pandas as pd
    >>> df = pd.DataFrame({"col1": [None, None, None]})

    By default, only null columns are dropped:

    >>> du = DropUninformative()
    >>> du.fit_transform(df["col1"])
    []
    >>> du.drop_
    True

    It is also possible to drop constant columns, or specify a lower null fraction
    threshold:

    >>> df = pd.DataFrame({"col1": [1, 2, None], "col2": ["const", "const", "const"]})
    >>> du = DropUninformative(drop_if_constant=True, drop_null_fraction=0.1)
    >>> du.fit_transform(df["col1"])
    []
    >>> du.fit_transform(df["col2"])
    []

    Numeric columns with a low variance can be dropped with
    ``variance_threshold``. Missing values are ignored when computing the
    variance:

    >>> df = pd.DataFrame({"col1": [1.0, 1.0, None], "col2": [1.0, 1.1, 1.2]})
    >>> du = DropUninformative(variance_threshold=0.01)
    >>> du.fit_transform(df["col1"])
    []
    >>> du.fit_transform(df["col2"])
    []
    >>> du = DropUninformative(variance_threshold=0.001)
    >>> du.fit_transform(df["col2"])
    0    1.0
    1    1.1
    2    1.2
    Name: col2, dtype: float64
    """

    def __init__(
        self,
        drop_if_constant=False,
        drop_null_fraction=1.0,
        variance_threshold=None,
    ):
        self.drop_if_constant = drop_if_constant
        self.drop_null_fraction = drop_null_fraction
        self.variance_threshold = variance_threshold

    def _check_params(self):
        if not isinstance(self.drop_if_constant, bool):
            raise TypeError(
                f"drop_if_constant must be boolean, found {self.drop_if_constant}."
            )

        if self.drop_null_fraction is not None:
            if (
                not isinstance(self.drop_null_fraction, numbers.Number)
                or not 0.0 <= self.drop_null_fraction <= 1.0
            ):
                raise ValueError(
                    f"Threshold {self.drop_null_fraction} is invalid. Threshold"
                    " should be a number in the range [0, 1], or None."
                )
        if self.variance_threshold is not None:
            if isinstance(self.variance_threshold, bool) or not isinstance(
                self.variance_threshold, numbers.Real
            ):
                raise TypeError(
                    "variance_threshold must be a number, found "
                    f"{type(self.variance_threshold)}."
                )
            if not self.variance_threshold >= 0:
                raise ValueError(
                    "variance_threshold must be non-negative, "
                    f"found {self.variance_threshold}."
                )

    def _drop_if_too_many_nulls(self, column):
        if self.drop_null_fraction == 1.0:
            return self._null_count == len(column)
        # No nulls found, or no threshold
        if self._null_count == 0 or self.drop_null_fraction is None:
            return False
        return self._null_count / len(column) > self.drop_null_fraction

    def _drop_if_constant(self, column):
        return (
            self.drop_if_constant
            and self._null_count == 0
            and sbd.n_unique(column) == 1
        )

    def _drop_if_low_variance(self, column):
        if self.variance_threshold is None or not sbd.is_numeric(column):
            return False
        values = sbd.drop_nulls(column)
        if len(values) == 0:
            # All values are missing: this is handled by drop_null_fraction.
            return False
        return values.var(ddof=0) <= self.variance_threshold

    def fit_transform(self, column, y=None):
        """Fit the encoder and transform a column.

        Parameters
        ----------
        column : Pandas or Polars series
            The input column to check.
        y : None
            Ignored.

        Returns
        -------
        column
            The input column, or an empty list if the column is chosen to be
            dropped.
        """
        del y

        self._check_params()

        # Count nulls
        self._null_count = sum(sbd.is_null(column))

        self.drop_ = any(
            check(column)
            for check in [
                self._drop_if_too_many_nulls,
                self._drop_if_constant,
                self._drop_if_low_variance,
            ]
        )

        self.all_outputs_ = [] if self.drop_ else [sbd.name(column)]

        return self.transform(column)

    def transform(self, column):
        """Transform a column.

        Parameters
        -----------
        column : Pandas or Polars series
            The input column to check.

        Returns
        -------
        column
            The input column, or an empty list if the column is chosen to be
            dropped.
        """
        check_is_fitted(self, "all_outputs_")

        if self.drop_:
            return []
        return column
