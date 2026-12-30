.. _user_guide_selectors:

Skrub Selectors, for selecting columns in a dataframe
=====================================================

In skrub, a selector represents a column selection rule, such as "all columns
that have numeric data types, except the column ``'User ID'``".

Selectors have two main benefits:

- Expressing complex selection rules in a simple and concise way by combining
  selectors with operators. A range of useful selectors is provided by this module.
- Delayed selection: passing a selection rule which will evaluated later on a dataframe
  that is not yet available. For example, without selectors, it is not possible to
  instantiate a :class:`~skrub.SelectCols` that selects all columns except those with
  the suffix 'ID' if the data on which it will be fitted is not yet available.

Introduction to selectors
-------------------------

Here is an example dataframe. Note that selectors support both Pandas and Polars
dataframes:

>>> import pandas as pd
>>> df = pd.DataFrame(
...     {
...         "height_mm": [297.0, 420.0],
...         "width_mm": [210.0, 297.0],
...         "kind": ["A4", "A3"],
...         "ID": [4, 3],
...     }
... )

:func:`~skrub.selectors.cols` is a simple kind of selector which selects a fixed list of
column names:

>>> from skrub import selectors as s
>>> mm_cols = s.cols('height_mm', 'width_mm')
>>> mm_cols
cols('height_mm', 'width_mm')

Selectors can be used in several ways:

* **select function**: the above selector can be passed to the :func:`~skrub.selectors.select` function:

  >>> s.select(df, mm_cols)
     height_mm  width_mm
  0      297.0     210.0
  1      420.0     297.0

* **transformers**: various transformers in skrub use selectors to select and transform columns
  in a scikit-learn pipeline: :class:`~skrub.ApplyToCols`,
  :class:`~skrub.DropCols` and :class:`~skrub.SelectCols`. See
  :ref:`selectors_and_transformer` for examples.

* **DataOps**: selectors can be passed to
  :ref:`skrub DataOps <user_guide_data_ops_index>` when applying an
  estimator with the :func:`skrub.DataOp.skb.apply` function:

  >>> import skrub
  >>> from sklearn.preprocessing import StandardScaler
  >>> skrub.X(df).skb.apply(StandardScaler(), cols=mm_cols)
  <Apply StandardScaler>
  Result:
  ―――――――
  kind  ID  height_mm  width_mm
  0   A4   4       -1.0      -1.0
  1   A3   3        1.0       1.0

Selecting by name, dtype or content
-----------------------------------

:func:`~skrub.selectors.all` is another simple selector, especially useful for default
arguments since it keeps all columns:

>>> from skrub import SelectCols
>>> SelectCols(cols=s.all()).fit_transform(df)
   height_mm  width_mm kind  ID
0      297.0     210.0   A4   4
1      420.0     297.0   A3   3

This module provides several kinds of selectors, which allow to select columns by
name, data type, contents, or according to arbitrary user-provided rules:

>>> SelectCols(s.numeric()).fit_transform(df)
   height_mm  width_mm  ID
0      297.0     210.0   4
1      420.0     297.0   3

>>> SelectCols(s.glob('*_mm')).fit_transform(df)
   height_mm  width_mm
0      297.0     210.0
1      420.0     297.0

See :ref:`selectors_ref` for the full list of available selectors.

Combining selectors
-------------------

Selectors can be combined with the set operators ``|``, ``&``, ``-``, ``^``, with the
meaning of the usual python sets, and ``~`` (or :func:`~skrub.selectors.inv`) to
invert a selection. For example, to keep all columns except the "mm" columns:

>>> SelectCols(s.all() - s.cols("height_mm", "width_mm")).fit_transform(df)
  kind  ID
0   A4   4
1   A3   3

>>> SelectCols(~s.glob('*_mm')).fit_transform(df)
  kind  ID
0   A4   4
1   A3   3

>>> SelectCols(s.glob('*_mm') | s.cols('ID')).fit_transform(df)
   height_mm  width_mm  ID
0      297.0     210.0   4
1      420.0     297.0   3

>>> SelectCols(s.glob('*_mm') & s.glob('height_*')).fit_transform(df)
   height_mm
0      297.0
1      420.0

>>> SelectCols(s.glob('*_mm') ^ s.string()).fit_transform(df)
   height_mm  width_mm kind
0      297.0     210.0   A4
1      420.0     297.0   A3

.. dropdown:: Short-circuit evaluation
  :color: primary

  The operators respect the usual short-circuit rules. For example, the
  following selector won't compute the cardinality of non-categorical columns:

  >>> s.categorical() & s.cardinality_below(10)
  (categorical() & cardinality_below(10))

Going further
-------------

The following how-to guides show how to put selectors to work:

- :ref:`user_guide_selectors_expand`
- :ref:`selectors_and_transformer`
- :ref:`user_guide_advanced_selectors`
- :ref:`user_guide_select_by_null_proportion`
