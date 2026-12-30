.. _selectors_and_transformer:

How to drop or transform only the columns picked by a selector
==============================================================

This guide shows how to use a :ref:`selector <user_guide_selectors>` to decide which
columns a skrub transformer works on. Selectors can be passed to the ``cols``
parameter of :class:`~skrub.ApplyToCols`, :class:`~skrub.SelectCols` and
:class:`~skrub.DropCols`, and to :func:`~skrub.DataOp.skb.apply`.

Drop columns that match a condition
-----------------------------------

To drop the columns that have more unique values than a certain amount, combine
:func:`~skrub.selectors.cardinality_below` with :class:`~skrub.DropCols`. A
selector targeting the columns with more than 3 unique values is defined by
inverting ``cardinality_below(3)``, and it is used as the ``cols`` parameter of
:class:`~skrub.DropCols`:

>>> import pandas as pd
>>> import skrub.selectors as s
>>> from skrub import DropCols
>>> df = pd.DataFrame({
... "not a lot": [1, 1, 1, 2, 2],
... "too_many":  [1, 2, 3, 4, 5]})
>>> DropCols(cols=~s.cardinality_below(3)).fit_transform(df)
   not a lot
0          1
1          1
2          1
3          2
4          2

Transform only some of the columns
----------------------------------

To apply a transformer to the columns that satisfy a condition, pass a selector
to :class:`~skrub.ApplyToCols`. Columns that are not selected are passed through
unchanged. Here we scale the numeric column and leave the string column alone:

>>> from skrub import ApplyToCols
>>> from sklearn.preprocessing import StandardScaler
>>> df = pd.DataFrame({
...     "subject": ["Math", "English", "History", "Science", "Art"],
...     "grade": [5, 4, 3, 4, 3]
... })
>>> ApplyToCols(StandardScaler(), cols=s.numeric()).fit_transform(df)
   subject     grade
0     Math  1.603567
1  English  0.267261
2  History -1.069045
3  Science  0.267261
4      Art -1.069045

The same selectors can be passed as the ``cols`` argument of
:meth:`.skb.apply() <skrub.DataOp.skb.apply>` to transform only some columns in a
:ref:`DataOps plan <user_guide_data_ops_index>`.
