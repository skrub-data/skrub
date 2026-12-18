.. _user_guide_selectors_expand:

How to list the columns a selector picks
========================================

This guide shows how to get the names (or positions) of the columns that a
:ref:`selector <user_guide_selectors>` keeps, without building a transformer.
This is useful to check a complicated combination of selectors, or to use selectors
together with any dataframe library.

All selectors have an ``expand`` method. Applied to a dataframe, it returns the
list of column names that the selector would keep. For instance, the following
selector keeps the columns that do not end in ``_mm``:

>>> import pandas as pd
>>> import skrub.selectors as s
>>> df = pd.DataFrame(
...     {
...         "height_mm": [210.0, 297.0],
...         "width_mm": [188.5, 210.0],
...         "kind": ["A5", "A4"],
...         "ID": [5, 4],
...     }
... )
>>> some_selector = ~s.glob("*_mm")
>>> some_selector.expand(df)
['kind', 'ID']

To get the positions of those columns in the dataframe instead of their names,
use ``expand_index``:

>>> some_selector.expand_index(df)
[2, 3]

The returned list can then be used with the API of your dataframe library, for
example to select the columns in pandas:

>>> df[some_selector.expand(df)]
  kind  ID
0   A5   5
1   A4   4
