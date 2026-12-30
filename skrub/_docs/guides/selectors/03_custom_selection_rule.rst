.. currentmodule:: skrub.selectors

.. _user_guide_advanced_selectors:

How to select columns with a custom rule
========================================

This guide shows how to select columns with your own criteria, using
:func:`filter` and :func:`filter_names`. These two selectors are also used to
implement many of the other selectors provided in :mod:`skrub.selectors`.

Select based on the content of the column
-----------------------------------------

:func:`filter` accepts a function that is called on each column (i.e., a pandas or
polars Series). This function, called a predicate, must return ``True`` if the
column should be selected.

>>> import pandas as pd
>>> import skrub.selectors as s
>>> df = pd.DataFrame(
...     {
...         "height_mm": [297.0, 420.0],
...         "width_mm": [210.0, 297.0],
...         "kind": ["A4", "A3"],
...         "ID": [4, 3],
...     }
... )
>>> s.select(df, s.filter(lambda col: "A4" in col.tolist()))
  kind
0   A4
1   A3

Select based on the name of the column
--------------------------------------

:func:`filter_names` accepts a predicate that is passed the column name,
instead of the column.

>>> s.select(df, s.filter_names(lambda name: name.endswith('mm')))
   height_mm  width_mm
0      297.0     210.0
1      420.0     297.0

Extra args and kwargs are forwarded to the predicate. This avoids lambdas and
local functions, and thus ensures the selector is picklable.

>>> s.select(df, s.filter_names(str.endswith, 'mm'))
   height_mm  width_mm
0      297.0     210.0
1      420.0     297.0

Example: select the columns that contain outliers
-------------------------------------------------

To select columns based on a more elaborate criterion, define a function that
returns ``True`` for the columns to keep. Here, the function computes the
interquartile range (IQR) of a column and checks if any data point is further
than 2 IQRs from the lower or upper quartile.

>>> def has_outliers(column):
...    q1 = column.quantile(0.25)
...    q3 = column.quantile(0.75)
...    IQR = q3 - q1
...    lower_bound = q1 - 2 * IQR
...    upper_bound = q3 + 2 * IQR
...    outliers = (column < lower_bound) | (column > upper_bound)
...    return any(outliers)

The function is then passed to :func:`filter`:

>>> from skrub import SelectCols
>>> select = SelectCols(s.filter(has_outliers))
>>> data = pd.DataFrame({
...     "A": [10, 12, 14, 15, 100],  # Outlier in column A
...     "B": [20, 22, 21, 19, 20],   # No outliers in column B
...     "C": [30, 29, 31, 32, 300]   # Outlier in column C
... })
>>> select.fit_transform(data)
     A    C
0   10   30
1   12   29
2   14   31
3   15   32
4  100  300
