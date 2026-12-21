.. currentmodule:: skrub.selectors

.. _user_guide_select_by_null_proportion:

How to select columns by their proportion of null values
========================================================

This guide shows how to select the columns that contain missing values, optionally
only if the proportion of missing values is above a threshold. This is useful for
identifying columns that may need imputation or further investigation.

The :func:`has_nulls` selector selects columns that contain at least one null
value. Its optional ``proportion`` parameter selects only the columns where the
proportion of null values is at least the given value.

To *drop* columns with many missing values instead, see
:ref:`user_guide_drop_uninformative`.

Consider a dataset with varying amounts of missing data:

>>> import pandas as pd
>>> import skrub.selectors as s
>>> df = pd.DataFrame({
...     'patient_id': [1, 2, 3, 4, 5, 6, 7, 8],
...     'age': [25.0, 30.0, None, 45.0, 50.0, None, 60.0, 65.0],           # 25% nulls
...     'blood_pressure': [120, None, None, None, 140, None, None, 150],  # 62.5% nulls
...     'diagnosis': ['flu', 'cold', None, None, None, None, None, None], # 75% nulls
...     'treatment': ['med_A', 'med_B', 'med_C', 'med_D', 'med_E', 'med_F', 'med_G', 'med_H']  # no nulls
... })

Select the columns with at least 25% missing values:

>>> s.select(df, s.has_nulls(proportion=0.25))
   blood_pressure diagnosis
0           120.0       flu
1             NaN      cold
2             NaN       ...
3             NaN       ...
4           140.0       ...
5             NaN       ...
6             NaN       ...
7           150.0       ...

The selector can be combined with other selectors and passed to a transformer.
For example, to keep only the columns that have no missing values at all:

>>> from skrub import SelectCols
>>> SelectCols(~s.has_nulls()).fit_transform(df).columns.tolist()
['patient_id', 'treatment']
