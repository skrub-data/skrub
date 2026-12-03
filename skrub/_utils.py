import collections
import importlib
import itertools
import re
import reprlib
import secrets
from collections.abc import Iterable

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, clone

from skrub import _dataframe as sbd


class LRUDict:
    """Dict with limited capacity.

    Using LRU eviction avoids memorizing a full dataset.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.cache = collections.OrderedDict()

    def __getitem__(self, key):
        try:
            value = self.cache.pop(key)
            self.cache[key] = value
            return value
        except KeyError:
            return -1

    def __setitem__(self, key, value):
        try:
            self.cache.pop(key)
        except KeyError:
            if len(self.cache) >= self.capacity:
                self.cache.popitem(last=False)
        self.cache[key] = value

    def __contains__(self, key):
        return key in self.cache


def unique_strings(values, is_null):
    """Unique values, accounting for nulls.

    This is like np.unique except
    - it is only for 1d arrays of strings
    - caller must pass a boolean array indicating which values are null: ``is_null``
    - null values are considered to be the same as the empty string.

    >>> import numpy as np
    >>> import pandas as pd
    >>> from skrub._utils import unique_strings
    >>> a = np.asarray(['paris', '', 'berlin', None, 'london'])
    >>> values, idx = unique_strings(a, pd.isna(a))
    >>> values
    array(['', 'berlin', 'london', 'paris'], dtype=object)
    >>> values[idx]
    array(['paris', '', 'berlin', '', 'london'], dtype=object)
    """
    not_null_values = values[~is_null]
    unique, idx = np.unique(not_null_values, return_inverse=True)
    if not is_null.any():
        return unique, idx
    if not len(unique) or unique[0] != "":
        unique = np.concatenate([[""], unique])
        idx += 1
    full_idx = np.empty(values.shape, dtype=idx.dtype)
    full_idx[is_null] = 0
    full_idx[~is_null] = idx
    return unique, full_idx


def import_optional_dependency(name, extra=""):
    """Import an optional dependency.

    By default, if a dependency is missing an ImportError with a nice
    message will be raised.

    Parameters
    ----------
    name : str
        The module name.
    extra : str
        Additional text to include in the ImportError message.

    Returns
    -------
    maybe_module : Optional[ModuleType]
        The imported module when found.
    """

    msg = (
        f"Missing optional dependency '{name}'. {extra} "
        f"Use pip or conda to install {name}."
    )
    try:
        module = importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(msg) from exc

    return module


def atleast_1d_or_none(x):
    """``np.atleast_1d`` helper returning an empty list when x is None."""
    if x is None:
        return []
    return np.atleast_1d(x).tolist()


def _is_array_like(x):
    return (
        isinstance(x, Iterable)
        and not isinstance(x, (str, bytes))
        and not hasattr(x, "__dataframe__")
    )


def clone_if_default(estimator, default_estimator):
    return clone(estimator) if estimator is default_estimator else estimator


def random_string():
    return secrets.token_hex()[:8]


def get_duplicates(values):
    counts = collections.Counter(values)
    duplicates = [k for k, v in counts.items() if v > 1]
    return duplicates


def renaming_func(renaming):
    if isinstance(renaming, str):
        return renaming.format
    return renaming


class Repr(reprlib.Repr):
    fillvalue = "..."

    def repr_dict(self, x, level):
        # (probably for historical reasons) reprlib sorts dict keys, destroying
        # the actual order of the dictionary which is misleading.
        # We adapt the stdlib implementation:
        # https://github.com/python/cpython/blob/630dc2bd6422715f848b76d7950919daa8c44b99/Lib/reprlib.py#L156 # noqa
        # to remove the sorting
        n = len(x)
        if n == 0:
            return "{}"
        if level <= 0:
            return "{" + self.fillvalue + "}"
        newlevel = level - 1
        repr1 = self.repr1
        pieces = []
        for key in itertools.islice(x, self.maxdict):
            keyrepr = repr1(key, newlevel)
            valrepr = repr1(x[key], newlevel)
            pieces.append(f"{keyrepr}: {valrepr}")
        if n > self.maxdict:
            pieces.append(self.fillvalue)

        # in stdlib this line is:
        # s = self._join(pieces, level)
        # but we do not use indentation
        # so we can just ', '.join to avoid using a private method
        s = ", ".join(pieces)

        return f"{{{s}}}"


class _ShortRepr(Repr):
    def repr_instance(self, instance, level):
        if hasattr(instance, "__skrub_short_repr__"):
            return instance.__skrub_short_repr__()

        r = repr(instance)
        if "\n" in r or len(r) > 50:
            if (m := re.match(r"^(\w{1,25})\((.*)\)$", r)) is not None:
                return f"{m.group(1)}({m.group(2)[:20]}...)"
            return f"{instance.__class__.__name__}(...)"
        return super().repr_instance(instance, level)


def short_repr(obj):
    r = _ShortRepr()
    r.maxother = 50
    return r.repr(obj)


def repr_args(args, kwargs, defaults={}):  # noqa: B006
    return ", ".join(
        [short_repr(a) for a in args]
        + [
            f"{k}={short_repr(v)}"
            for k, v in kwargs.items()
            if k not in defaults or defaults[k] != v
        ]
    )


def set_output(transformer, X):
    if not hasattr(transformer, "set_output"):
        return
    target_module = sbd.dataframe_module_name(X)
    try:
        transformer.set_output(transform=target_module)
    except Exception:
        # Some scikit-learn estimators have a set_output method, but it can
        # fail -- for example a Pipeline containing a step that doesn't have
        # set_output. The pipeline may still produce the right output type if
        # it does it by default, without the set_output call. So we allow
        # set_output to fail and attempt the transform, and an error is raised
        # if the output of transform has the wrong type.
        pass


# When the encoder passed to ApplyToSubFrame or ApplyToEachCol returns sparse
# data, this causes an error (they need a dataframe, in particular to
# concatenate with columns that were not transformed). We want to raise a
# custom error type (SparseOutputError) so that if this happened because of the
# auto-wrapping in .skb.apply(), the DataOp can catch it and adapt the error
# message to suggest using no_wrap=True.
# The error can take 2 forms:
#     - if the encoder has no set_output method (HashingVectorizer): the
#       encoder's transform() succeeds, and we detect the sparse output and
#       raise in _utils.check_output
#     - if the encoder has a set_output method (OneHotEncoder): it accepts
#       being configured to output dataframes (set_output() succeeds), but
#       later fails at the end of transform() when it realizes it cannot
#       convert the sparse matrix. In this case the first error is raised by
#       scikit-learn inside the encoder's own transform(). We inspect the error
#       message to raise a SparseOutputError instead if needed (in
#       _utils.sparse_output_error).


class SparseOutputError(TypeError):
    """
    An encoder passed to ApplyToCols returned a sparse array.

    ApplyToCols needs the output to be a DataFrame and we do not silently
    densify sparse data.
    """


def sparse_output_error(exc, transformer, transform_input):
    """
    Check if `exc` comes from _SetOutputMixin.transform() failing due to sparse data.

    If so, return a SparseOutputError, otherwise return None.
    """
    # Scikit-learn raises a plain ValueError and the way to detect that this is
    # the cause of the error is to match the error message.
    # (see sklearn/utils/estimator_checks.py).

    if not isinstance(exc, ValueError):
        return None
    message = str(exc)
    if (
        # OneHotEncoder custom error message
        "output does not support sparse data" not in message
        # _SetOutputMixin default error message
        and "The transformer outputs a scipy sparse matrix" not in message
    ):
        return None
    target_module = sbd.dataframe_module_name(transform_input)
    return SparseOutputError(
        f"{transformer.__class__.__name__}.fit_transform returned sparse data, but a"
        f" {target_module} DataFrame was expected. Transformers that output sparse"
        " data cannot be used with ApplyToCols."
    )


def check_output(
    transformer, transform_input, transform_output, allow_column_list=True
):
    target_module = sbd.dataframe_module_name(transform_input)

    def has_correct_module(obj):
        return sbd.dataframe_module_name(obj) == target_module

    if sbd.is_dataframe(transform_output) and has_correct_module(transform_output):
        return transform_output
    if (
        allow_column_list
        and sbd.is_column(transform_output)
        and has_correct_module(transform_output)
    ):
        return transform_output
    if (
        allow_column_list
        and sbd.is_column_list(transform_output)
        and (not len(transform_output) or has_correct_module(transform_output[0]))
    ):
        return transform_output

    message = (
        f"{transformer.__class__.__name__}.fit_transform returned a result of type"
        f" {transform_output.__class__.__name__}, but a {target_module} DataFrame was"
        f" expected."
    )
    if sparse.issparse(transform_output):
        message += (
            " Transformers that output sparse data cannot be used with ApplyToCols."
        )
        raise SparseOutputError(message)
    message += (
        f" If {transformer.__class__.__name__} is a custom transformer class,"
        f" please make sure that the output is a {target_module} container when the"
        f" input is a {target_module} container."
    )
    if not hasattr(transformer, "set_output"):
        message += (
            f" One way of enabling a transformer to output {target_module} DataFrames"
            " is inheriting from the sklearn.base.TransformerMixin class and defining"
            " the 'get_feature_names_out' method. See"
            " https://scikit-learn.org/stable/auto_examples/miscellaneous/plot_set_output.html"
            " for details."
        )
    raise TypeError(message)


class PassThrough(BaseEstimator):
    def fit(self, X, y=None):
        return self

    def fit_transform(self, X, y=None):
        return X

    def transform(self, X):
        return X


def format_duration(seconds):
    if seconds < 0:
        raise ValueError(
            f"format_duration only handles non-negative durations, got: {seconds}"
        )
    hours, rest = divmod(seconds, 3600)
    minutes, rest = divmod(rest, 60)
    return f"{hours:.0f}h {minutes:.0f}m {rest:.2g}s"


def set_module(module):
    """
    Set the __module__ attribute on a class.

    The goal is to have a more readable repr for types that are defined in
    private sub-modules and re-exposed in the main skrub namespace.

    Examples
    --------
    >>> from skrub._utils import set_module
    >>> class A: pass
    >>> A
    <class 'skrub._utils.A'>
    >>> set_module('skrub')(A)
    <class 'skrub.A'>
    """

    def decorator(cls):
        cls.__skrub_defining_module__ = cls.__module__
        cls.__module__ = module
        return cls

    return decorator
