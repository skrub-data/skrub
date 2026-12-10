# Scikit-learn-ish interface to the skrub DataOps
import copy
import itertools
import numbers
from collections.abc import Mapping
from functools import partial

import numpy as np
import pandas as pd
from sklearn import model_selection
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import NotFittedError
from sklearn.metrics import check_scoring
from sklearn.model_selection import check_cv
from sklearn.utils._indexing import _safe_indexing
from sklearn.utils.validation import check_is_fitted

from .. import _join_utils
from .._base import SkrubBaseEstimator
from .._sklearn_compat import _VisualBlock
from .._utils import set_module, short_repr
from . import _evaluation
from ._choosing import BaseNumericChoice, get_default
from ._data_ops import Apply, DataOp, as_data_op, check_subsampled_X_y_shape
from ._evaluation import (
    choice_graph,
    eval_choices,
    evaluate,
    find_first_apply,
    find_scoring_node,
    find_X_y_and_cv,
    get_params,
    param_grid,
    set_params,
    supported_modes,
)
from ._inspection import describe_params
from ._parallel_coord import DEFAULT_COLORSCALE, plot_parallel_coord
from ._subsampling import env_with_subsampling
from ._utils import (
    PREDICTIONS_NAME,
    X_NAME,
    Y_NAME,
    _CloudPickle,
    attribute_error,
    unique_renaming,
)

_FITTING_METHODS = ["fit", "fit_transform"]
_SKLEARN_SEARCH_FITTED_ATTRIBUTES_TO_COPY = [
    # Some attributes are intentionally left out because the skrub ParamSearch
    # doesn't expose them or they need more than simply copying to the skrub
    # object and are handled separately.
    #
    # In particular this list does not include `best_estimator_` nor `classes_`.
    #
    "cv_results_",
    "best_score_",
    "best_params_",
    "best_index_",
    "scorer_",
    "n_splits_",
    "refit_time_",
    "multimetric_",
]
_SEARCH_FITTED_ATTRIBUTES = _SKLEARN_SEARCH_FITTED_ATTRIBUTES_TO_COPY + [
    "best_learner_",
    "refit_",
]


class _SharedDict(dict):
    """A dict that does not get copied during deepcopy/sklearn clone.

    To make the evaluation environment available to the learners' methods, we
    put it in an attribute of the _XyPipeline or _XyParamSearch objects (see
    _XyPipeline for details). As it is potentially large and is never modified
    we avoid making copies by overriding __deepcopy__ and __sklearn_clone__.
    """

    def __deepcopy__(self, memo):
        return self

    def __sklearn_clone__(self):
        return self

    def __repr__(self):
        return short_repr(dict(self))


def _copy_attr(source, target, attributes):
    for a in attributes:
        try:
            setattr(target, a, getattr(source, a))
        except AttributeError:
            pass


def _get_default_sklearn_tags():
    class _DummyTransformer(TransformerMixin, BaseEstimator):
        pass

    try:
        return _DummyTransformer().__sklearn_tags__()
    except AttributeError:
        # sklearn < 1.6
        return None


_DEFAULT_SKLEARN_TAGS = _get_default_sklearn_tags()


class _SklearnParamsReprHtml:
    """
    Helper for adding the dataop graph to the sklearn estimator diagram.
    """

    def __init__(self, html):
        self.html = html

    def _repr_html_inner(self):
        return self.html


class _DataOpWrapperMixin(_CloudPickle):
    """
    Mixin for learners and estimators that wrap a DataOp.

    It exposes some attributes (tags, classes_) needed by scikit-learn by
    inspecting the data_op attribute.

    It also relies on the _CloudPickle mixin to serialize the DataOp with
    cloudpickle rather than the normal pickle protocol when the learner is
    pickled.
    """

    _cloudpickle_attributes = ["data_op"]

    @property
    def _estimator_type(self):
        first = find_first_apply(self.data_op)
        if first is None:
            return "transformer"
        estimator = get_default(first._skrub_impl.estimator)
        if isinstance(estimator, DataOp):
            return "transformer"
        try:
            return estimator._estimator_type
        except AttributeError:
            return "transformer"

    if hasattr(BaseEstimator, "__sklearn_tags__"):
        # scikit-learn >= 1.6

        def __sklearn_tags__(self):
            first = find_first_apply(self.data_op)
            if first is None:
                return _DEFAULT_SKLEARN_TAGS
            estimator = get_default(first._skrub_impl.estimator)
            if isinstance(estimator, DataOp):
                return _DEFAULT_SKLEARN_TAGS
            try:
                return estimator.__sklearn_tags__()
            except AttributeError:
                return _DEFAULT_SKLEARN_TAGS

    @property
    def classes_(self):
        try:
            return _get_classes(self.data_op)
        except AttributeError:
            attribute_error(self, "classes_")

    def _get_params_html(self, deep=True, doc_link=""):
        # Function called by scikit-learn to display the estimator params in
        # diagram.
        # We override it to display the graph instead of just the default which
        # would be 'data_op: repr(self.data_op)'

        data_op_html = self.data_op._repr_html_()
        sklearn_params = super()._get_params_html()
        sklearn_params.pop("data_op")
        if sklearn_params:
            sklearn_html = sklearn_params._repr_html_inner()
            html = f"<div><div>{sklearn_html}</div><div>{data_op_html}</div></div>"
        else:
            html = f"<div>{data_op_html}</div>"
        return _SklearnParamsReprHtml(html)

    def __skrub_quoted_params__(self):
        """
        Estimator params (attributes) that are a DataOp but that should be
        treated as a quoted expressions: they are data, not code, and should
        not be evaluated and replaced with their value while evaluating the
        estimator itself.

        For example in Ridge(alpha=<some dataop or choice>) alpha should be
        evaluated, but the data_op attribute of a
        SkrubLearner(data_op=<some dataop>) passed to .skb.apply() should not.
        """
        return ["data_op"]

    def with_sklearn_interface(self, X="X", y="y", environment=None):
        """
        Wrap this learner in an estimator exposing the standard scikit-learn interface.

        Learners created from a :class:`DataOp` with :meth:`.skb.make_learner()
        <DataOp.skb.make_learner>`, :meth:`.skb.make_randomized_search()
        <DataOp.skb.make_randomized_search>`, etc. accept their inputs as a
        dictionary, because there are no restrictions on the number and type of
        inputs they can process:
        ``learner.fit({"some_input": ..., "some_other_input": ..., ...})``.

        When we need the standard scikit-learn interface ``fit(X, y)`` we can
        wrap our learner in a :class:`XySkrubLearner` by calling
        :meth:`SkrubLearner.with_sklearn_interface`. The returned estimator
        accepts X, y and kwargs and those are put in a dictionary that is
        passed to the wrapped SkrubLearner (or ParamSearch, or OptunaParamSearch).

        The parameters ``X`` and ``y`` give the names of variables that should
        be bound to the ``X`` and ``y`` arguments passed to ``fit``,
        ``predict``, etc. (by default "X" and "y").

        In addition, it is possible to pass ``environment`` to store data
        directly in an attribute. This can be useful to pass the learner to
        scikit-learn functions such as
        :func:`~sklearn.inspection.permutation_importance` so that other
        variables than X and y are accessible. However for learners that we
        want to keep and reuse on new data later and possibly serialize, we
        normally do not want to keep this data attached to it. Either pass no
        ``environment`` or drop it with :meth:`XySkrubLearner.drop_env`, and
        pass the extra data through method kwargs instead.

        In case of name collisions, the preference order from highest to lowest
        precedence is:
        X and y > kwargs > environment attribute.

        Parameters
        ----------
        X : str or int, default="X"
            :attr:`Name <DataOp.skb.name>` or :attr:`ID <DataOp.skb.id>` of the
            node (usually a :func:`variable <skrub.var>`) in the DataOp that
            receives the ``X`` argument. Can also be "skrub.X" to indicate the
            node marked with :meth:`DataOp.skb.mark_as_X`.

        y : str or int or None, default="y"
            :attr:`Name <DataOp.skb.name>` or :attr:`ID <DataOp.skb.id>` of the
            node (usually a :func:`variable <skrub.var>`) in the DataOp that
            receives the ``y`` argument. Only required if the DataOp uses a ``y``.
            Can also be "skrub.y" to indicate the node marked with
            :meth:`DataOp.skb.mark_as_y`.

            (Passing ``None`` explicitly disables passing any ``y`` even if one
            is provided to the estimator method. Usually leaving the default is
            fine even for DataOps that do not use a ``y``.)

        environment : dict or None, default=None
            Additional environment to which X and y are added before
            evaluation. This is stored as an attribute of the returned learner.
            Use only for metadata that is small and always valid for all
            inputs, or when creating a temporary object to pass it to some
            scikit-learn function such as
            :func:`sklearn.inspection.permutation_importance`.

        Returns
        -------
        :class:`skrub.XySkrubLearner`
            A wrapper that adapts this learner to the standard scikit-learn
            ``fit(X, y)`` interface.

        See Also
        --------
        XySkrubLearner :
            The class of the returned estimator.
        XySkrubLearner.get_param_grid :
            Param grid for tuning the learner's choices with scikit-learn's
            ``GridSearchCV`` or ``RandomizedSearchCV``.
        DataOp.skb.make_learner :
            Get a skrub learner for a DataOp.

        Notes
        -----
        The returned estimator can be used wherever a scikit-learn estimator is
        expected, for example in a :class:`~sklearn.pipeline.Pipeline`, with
        :func:`sklearn.model_selection.cross_validate`, or as the ``estimator``
        in :meth:`DataOp.skb.apply` to nest the DataOp in another one. Skrub
        functions that expect a skrub learner, such as
        :func:`skrub.cross_validate`, should be given the original learner
        instead.

        See also the :ref:`user guide <user_guide_data_ops_sklearn_interface>`
        and this :ref:`example <example_with_sklearn_interface>`.

        Examples
        --------
        We show examples with :meth:`.skb.make_learner()
        <DataOp.skb.make_learner>` here, which returns a :class:`SkrubLearner`,
        but this method works similarly for :class:`ParamSearch` and
        :class:`OptunaParamSearch` (created by :meth:`.skb.make_grid_search()
        <DataOp.skb.make_grid_search>` and :meth:`.skb.make_randomized_search()
        <DataOp.skb.make_randomized_search>`).

        >>> import sklearn
        >>> from sklearn.utils.fixes import parse_version
        >>> if parse_version(sklearn.__version__) < parse_version("1.9"):
        ...     import pytest
        ...     raise pytest.skip()
        >>> import skrub
        >>> from sklearn.preprocessing import TargetEncoder
        >>> from sklearn.model_selection import KFold

        **Example data**

        >>> data = skrub.datasets.toy_orders()
        >>> orders_df, delayed_col = data["X"], data["y"]
        >>> orders_df
           ID product  quantity        date
        0   1     pen         2  2020-04-03
        1   2     cup         3  2020-04-04
        2   3     cup         5  2020-04-04
        3   4   spoon         1  2020-04-05

        >>> delayed_col
        0    False
        1    False
        2     True
        3    False
        Name: delayed, dtype: bool

        **Skrub learner and scikit-learn adapter**

        Let us define a DataOp that preprocesses the orders dataframe,
        and build the corresponding skrub learner:

        >>> cv = KFold(2)
        >>> learner = (
        ...     skrub.var("X")
        ...     .skb.apply(skrub.Cleaner())
        ...     .skb.apply(skrub.DatetimeEncoder(add_total_seconds=False), cols="date")
        ...     .skb.apply(TargetEncoder(cv=cv), y=skrub.var("y"), cols="product")
        ... ).skb.make_learner()

        The SkrubLearner accepts an 'environment' dictionary, containing
        values for all the variables in the DataOp (here, X and y):

        >>> learner.fit_transform({"X": orders_df, "y": delayed_col})
           ID  quantity  date_year  date_month  date_day  product
        0   1         2     2020.0         4.0       3.0      0.5
        1   2         3     2020.0         4.0       4.0      1.0
        2   3         5     2020.0         4.0       4.0      0.0
        3   4         1     2020.0         4.0       5.0      0.0

        If we need an estimator that has the standard scikit-learn
        interface, we can use ``with_sklearn_interface()``:

        >>> learner.with_sklearn_interface().fit_transform(orders_df, delayed_col)
           ID  quantity  date_year  date_month  date_day  product
        0   1         2     2020.0         4.0       3.0      0.5
        1   2         3     2020.0         4.0       4.0      1.0
        2   3         5     2020.0         4.0       4.0      0.0
        3   4         1     2020.0         4.0       5.0      0.0

        In this case the ``X`` and ``y`` passed to ``fit_transform`` are
        mapped to the ``"X"`` and ``"y"`` keys in the environment.

        If the DataOp contains no supervised estimators, ``y`` can be
        omitted. Here ``y`` is needed because the TargetEncoder requires
        it.

        **The learner and its wrapper share state.**

        The estimator returned by ``with_sklearn_interface`` wraps the
        original learner (and not a copy), so any fitted attributes are
        shared. Thus it can also be obtained from an already-fitted
        model. Here our ``learner`` has been fitted, so we can call
        ``transform``:

        >>> learner.with_sklearn_interface().transform(orders_df, delayed_col)
           ID  quantity  date_year  date_month  date_day  product
        0   1         2     2020.0         4.0       3.0      0.0
        1   2         3     2020.0         4.0       4.0      0.4
        2   3         5     2020.0         4.0       4.0      0.4
        3   4         1     2020.0         4.0       5.0      0.0

        The wrapped learner can be obtained from the ``learner``
        attribute:

        >>> learner.with_sklearn_interface().learner is learner
        True

        **Using different variable names than X and y.**

        If the names of our variables are different than ``"X"`` and
        ``"y"``, we can specify the names to use in the call to
        ``with_sklearn_interface``. For example here we use the names
        ``"orders"`` and ``"delayed"`` instead:

        >>> learner = (
        ...     skrub.var("orders")
        ...     .skb.apply(skrub.Cleaner())
        ...     .skb.apply(skrub.DatetimeEncoder(add_total_seconds=False), cols="date")
        ...     .skb.apply(TargetEncoder(cv=cv), y=skrub.var("delayed"), cols="product")
        ... ).skb.make_learner()

        >>> learner.fit_transform({"orders": orders_df, "delayed": delayed_col})
           ID  quantity  date_year  date_month  date_day  product
        0   1         2     2020.0         4.0       3.0      0.5
        1   2         3     2020.0         4.0       4.0      1.0
        2   3         5     2020.0         4.0       4.0      0.0
        3   4         1     2020.0         4.0       5.0      0.0

        >>> learner.with_sklearn_interface(X="orders", y="delayed").fit_transform(
        ...     orders_df, delayed_col
        ... )
           ID  quantity  date_year  date_month  date_day  product
        0   1         2     2020.0         4.0       3.0      0.5
        1   2         3     2020.0         4.0       4.0      1.0
        2   3         5     2020.0         4.0       4.0      0.0
        3   4         1     2020.0         4.0       5.0      0.0

        Moreover, the names to which we map ``X`` and ``y`` are not required to
        belong to skrub variables (created with :func:`var()`, shown here).
        They can be any type of node with a name (set with
        :meth:`.skb.set_name() <DataOp.skb.set_name>`), or they can also be a
        node ID rather than a string (see :attr:`.skb.id <DataOp.skb.id>`).

        **Additional variables can be passed as kwargs.**

        When our DataOp has more than those 2 inputs, additional data can
        be passed to the sklearn interface through kwargs. Suppose we
        have a third table containing information about the products:

        >>> products_df = data.products
        >>> products_df
          product  price
        0     cup      5
        1     pen      2
        2   spoon      3
        3    fork      3

        >>> learner = (
        ...     skrub.var("orders")
        ...     .merge(skrub.var("products"), on="product", how="left")  # ⟵ Add the price information
        ...     .skb.apply(skrub.Cleaner())
        ...     .skb.apply(skrub.DatetimeEncoder(add_total_seconds=False), cols="date")
        ...     .skb.apply(TargetEncoder(cv=cv), y=skrub.var("delayed"), cols="product")
        ... ).skb.make_learner()

        In the usual SkrubLearner interface, bindings for all the
        variables are passed in the environment:

        >>> learner.fit_transform(
        ...     {"orders": orders_df, "delayed": delayed_col, "products": products_df}
        ... )
           ID  quantity  date_year  date_month  date_day  price  product
        0   1         2     2020.0         4.0       3.0      2      0.5
        1   2         3     2020.0         4.0       4.0      5      1.0
        2   3         5     2020.0         4.0       4.0      5      0.0
        3   4         1     2020.0         4.0       5.0      3      0.0

        In the scikit-learn-compatible wrapper, additional inputs are
        passed as named arguments (the name corresponds to the variable
        name, here "products"):

        >>> learner.with_sklearn_interface(X="orders", y="delayed").fit_transform(
        ...     orders_df, delayed_col, products=products_df
        ... )
           ID  quantity  date_year  date_month  date_day  price  product
        0   1         2     2020.0         4.0       3.0      2      0.5
        1   2         3     2020.0         4.0       4.0      5      1.0
        2   3         5     2020.0         4.0       4.0      5      0.0
        3   4         1     2020.0         4.0       5.0      3      0.0

        **Additional variables can be attached to the learner**

        When creating a temporary learner that will be consumed by some
        scikit-learn function that fits and validates it, the additional
        variables can also be attached to the learner so scikit-learn does not
        need to forward them.

        >>> from sklearn.inspection import permutation_importance
        >>> from sklearn.dummy import DummyClassifier

        >>> learner = (
        ...     skrub.var("orders", orders_df)
        ...     .skb.mark_as_X()
        ...     .merge(skrub.var("products", products_df), on="product", how="left")
        ...     .skb.apply(skrub.TableVectorizer())
        ...     .skb.apply(DummyClassifier(), y=skrub.var("delayed", delayed_col).skb.mark_as_y())
        ... ).skb.make_learner(fitted=True)
        >>> test_data = skrub.datasets.toy_orders(split="test")
        >>> xy_learner = learner.with_sklearn_interface(
        ...     X="orders", y="delayed", environment={"products": test_data["products"]}
        ... )
        >>> permutation_importance(xy_learner, test_data["orders"], test_data["delayed"])[
        ...     "importances_mean"
        ... ]
        array([0., 0., 0., 0., 0.])

        For learners we want to reuse, we do not want to keep data attached to
        them. Either do not pass an environment, or drop it later:

        >>> xy_learner.drop_env()
        XySkrubLearner(X='orders',
                       learner=SkrubLearner(data_op=<Apply DummyClassifier>),
                       y='delayed')
        """  # noqa: E501
        from ._xy_skrub_learner import XySkrubLearner, check_sklearn_interface

        if environment is not None:
            if not isinstance(environment, Mapping):
                raise TypeError(
                    "environment should be a dict or None, "
                    f"got: {environment.__class__.__name__!r}."
                )
            environment = _SharedDict(environment)
        check_sklearn_interface(self.data_op, X, y)
        return XySkrubLearner(self, X, y, environment)


@set_module("skrub")
class SkrubLearner(_DataOpWrapperMixin, SkrubBaseEstimator):
    """Learner that evaluates a skrub DataOp.

    This class is not meant to be instantiated manually, ``SkrubLearner``
    objects are created by calling :meth:`DataOp.skb.make_learner()` on a
    DataOp, or by accessing the ``best_learner_`` attribute of a :class:`ParamSearch`
    after fitting it.

    Its methods accept a dictionary of inputs rather than ``X`` and ``y``. See
    :meth:`SkrubLearner.with_sklearn_interface` to obtain an estimator with the
    standard scikit-learn interface.
    """

    def __init__(self, data_op):
        self.data_op = data_op

    def __skrub_to_Xy_pipeline__(self, environment):
        """Convert to a fully scikit-learn compatible pipeline (fit takes X, y)."""
        new = _XyPipeline(self.data_op, _SharedDict(environment))
        _copy_attr(self, new, ["_is_fitted"])
        return new

    def _set_is_fitted(self, mode):
        if mode in _FITTING_METHODS:
            self._is_fitted = True

    def __sklearn_is_fitted__(self):
        return getattr(self, "_is_fitted", False)

    def _eval_in_mode(self, mode, environment):
        if mode not in _FITTING_METHODS:
            check_is_fitted(self)
        result = evaluate(self.data_op, mode, environment, clear=True)
        self._set_is_fitted(mode)
        return result

    def report(self, *, environment=None, mode=None, **report_kwargs):
        """Call the method specified by ``mode`` and return the result and full report.

        See :meth:`DataOp.skb.report` for more information.

        Parameters
        ----------
        environment : dict
            Bindings for variables contained in the :class:`DataOp` that was
            used to create this learner
            (e.g. ``{"X": X_df, "other_table": df, ...}``).
            Must be provided unless passing eval=False, in which case it must
            be left to None (the default).
        mode : str
            The method to call in order to generate the report, such as
            ``"fit"``, ``"predict"``, etc.
            Must be provided unless passing eval=False, in which case it must
            be left to None (the default).
        report_kwargs : dict
            See :meth:`DataOp.skb.report`

        Returns
        -------
        dict
            The result of ``DataOp.skb.report``: a dict containing
            ``'result'``, ``'error'`` and ``'report_path'``.

        Examples
        --------
        We start by creating the learner for a simple DataOp:

        >>> import skrub
        >>> from sklearn.linear_model import LogisticRegression
        >>> from sklearn.datasets import make_classification
        >>> pred = skrub.X().skb.apply(LogisticRegression(), y=skrub.y())
        >>> X, y = make_classification(n_samples=20, random_state=0)
        >>> split = pred.skb.train_test_split({'X': X, 'y': y}, shuffle=False)
        >>> learner = pred.skb.make_learner()

        We can now obtain reports for the different methods of the learner such
        as 'fit', 'predict_proba', etc.

        >>> fit_results = learner.report(
        ...     environment=split["train"], mode="fit", open=False
        ... )  # doctest: +SKIP
        >>> fit_results['report_path']  # doctest: +SKIP
        PosixPath('.../skrub_data/execution_reports/full_data_op_report_.../index.html')

        Note that our learner has been fitted now, we can use it for predictions.

        >>> predict_results = learner.report(
        ...     environment=split["train"], mode="predict", open=False
        ... )  # doctest: +SKIP
        >>> predict_results['report_path']  # doctest: +SKIP
        PosixPath('.../skrub_data/execution_reports/full_data_op_report_.../index.html')

        In addition to the report, we can also retrieve the actual output of
        the 'predict' method:

        >>> predict_results['result']  # doctest: +SKIP
        array([0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 0, 1, 0])
        """
        if not report_kwargs.get("eval", True):
            if environment is not None:
                raise TypeError(
                    "environment must be None when eval=False, "
                    f"got {type(environment).__name__!r}."
                )
            if mode is not None:
                raise TypeError(
                    f"mode must be None when eval=False, got {type(mode).__name__!r}."
                )
            return self.data_op.skb.report(**report_kwargs)

        if environment is None:
            raise TypeError(
                "environment cannot be None unless eval=False, "
                "please provide an environment dictionary."
            )
        if mode is None:
            raise TypeError(
                "mode cannot be None unless eval=False, please pass an estimator "
                "method name such as 'fit_transform', 'predict_proba', etc."
            )

        if mode == "score" and find_scoring_node(self.data_op) is not None:
            raise NotImplementedError(
                "Creating the report for 'score' mode when .skb.with_scoring() "
                "has been used is not implemented yet."
            )
        from . import _inspection

        if mode not in _FITTING_METHODS:
            check_is_fitted(self)

        report_kwargs["clear"] = True
        result = _inspection.report(
            self.data_op, environment=environment, mode=mode, **report_kwargs
        )
        if mode == "fit" and result["result"] is not None:
            result["result"] = self
        self._set_is_fitted(mode)
        return result

    def _score(self, environment, return_predictions=False):
        score_node = find_scoring_node(self.data_op)
        if score_node is None:
            result = self._eval_in_mode("score", environment)
            return (result, {}) if return_predictions else result
        estimator = self.__skrub_to_Xy_pipeline__(environment)
        cv_data = _compute_X_y_and_cv(self.data_op, environment)
        X, y = cv_data["X"], cv_data.get("y")
        return estimator._score(
            X, y, cast_to_float=False, return_predictions=return_predictions
        )

    def __getattr__(self, name):
        if name not in supported_modes(self.data_op):
            attribute_error(self, name)

        def f(*args, **kwargs):
            if name == "score":
                return self._score(*args, **kwargs)
            result = self._eval_in_mode(name, *args, **kwargs)
            return self if name == "fit" else result

        f.__name__ = name
        return f

    def get_named_params(self):
        """
        Get the outcomes that have been set for named choices in the DataOp.

        The returned dictionary can be used with :meth:`SkrubLearner.set_named_params`.
        Only choices that have been given an explicit name are included in the result.

        Returns
        -------
        dict
            The choices set on this SkrubLearner. The key is the choice name.
            For discrete choices (created with :func:`skrub.choose_from`,
            :func:`skrub.choose_bool`, ...) the value is the index of the
            selected outcome in the outcome list (not its value).

        See Also
        --------
        SkrubLearner.set_named_params
            Set the choices returned by ``get_named_params`` on a learner.

        SkrubLearner.describe_params
            Get a dictionary describing all choices. It cannot be used to set
            parameters but is more helpful for manual inspection.

        Notes
        -----
        This is similar to the standard scikit-learn
        `interface <https://scikit-learn.org/stable/developers/develop.html#get-params-and-set-params>`_
        implemented by :meth:`SkrubLearner.get_params` and
        :meth:`SkrubLearner.set_params`, but a more robust way to transfer
        hyperparameters to another DataOp with a different topology, as relies
        on choice names rather than indices.

        Examples
        --------
        See the documentation for :meth:`SkrubLearner.set_named_params` for
        examples.
        """  # noqa: E501
        data_op_choices = _evaluation.choices(self.data_op)
        return {
            name: v
            for k, v in get_params(self.data_op).items()
            if (name := data_op_choices[k].name) is not None
        }

    def get_params(self, deep=True):
        params = super().get_params(deep=deep)
        if not deep:
            return params
        params.update({f"data_op__{k}": v for k, v in get_params(self.data_op).items()})
        return params

    def set_named_params(self, **params):
        """
        Set the tunable parameters (choices), indexed by choice name.

        Typically, the passed dictionary is created by
        :meth:`SkrubLearner.get_named_params`.

        The choice outcomes are set in-place, i.e. the input SkrubLearner is
        modified.

        Parameters
        ----------
        params : dict
           The key is the name of a skrub choice.

           - For numeric choices (:func:`choose_int` and :func:`choose_bool`),
             the value is the choice outcome i.e. the number that will be used
             e.g. 0.05.
           - For enumerated choices (:func:`choose_from`, :func:`choose_bool`,
             :func:`optional`), the value is an int: the **index (position)**
             of the outcome to select from the outcome list (or dict). The list
             can be checked with ``choice.outcomes``.

        See Also
        --------
        SkrubLearner.get_named_params
            Get the dictionary of choices, which can be used to set them on
            another learner.

        Notes
        -----
        This is similar to the standard scikit-learn
        `interface <https://scikit-learn.org/stable/developers/develop.html#get-params-and-set-params>`_
        implemented by :meth:`SkrubLearner.get_params` and
        :meth:`SkrubLearner.set_params`, but a more robust way to transfer
        hyperparameters to another DataOp with a different topology, as relies
        on choice names rather than indices.

        Examples
        --------
        >>> import skrub
        >>> from sklearn.decomposition import PCA
        >>> from sklearn.preprocessing import StandardScaler, MinMaxScaler
        >>> from sklearn.linear_model import Ridge
        >>> from sklearn.datasets import make_regression

        >>> X, y = make_regression(random_state=0)
        >>> scaler = skrub.choose_from(
        ...     [MinMaxScaler(), StandardScaler(), skrub.SquashingScaler()],
        ...     name="scaler",
        ... )
        >>> transform = (
        ...     skrub.X(X)
        ...     .skb.apply(scaler)
        ...     .skb.apply(
        ...         PCA(n_components=skrub.choose_int(10, 30, name="n_components"))
        ...     )
        ... )
        >>> pred = transform.skb.apply(
        ...     Ridge(alpha=skrub.choose_float(0.1, 10.0, log=True)), y=skrub.y(y)
        ... )
        >>> best_learner = pred.skb.make_randomized_search(
        ...     fitted=True, random_state=0
        ... ).best_learner_

        We can inspect the best hyperparameters found by the search:

        >>> best_learner.describe_params()
        {'scaler': 'SquashingScaler()', 'n_components': 11, 'choose_float(0.1, 10.0, log=True)': 0.351...}

        Now suppose we want to transfer them to a learner for a different DataOp, for
        example one that only does the transformation:

        >>> transformer = transform.skb.make_learner()

        This transformer has no values set, it uses the default parameters:

        >>> transformer.describe_params()
        {'scaler': 'MinMaxScaler()', 'n_components': 20}
        >>> transformer.fit_transform({"X": X}).shape
        (100, 20)

        We can get the params out of our best learner:

        >>> best_learner.get_named_params()  # doctest: +SKIP
        {'scaler': 2, 'n_components': np.int64(11)}

        Note that the ridge's ``alpha`` does not appear, as it has no name.

        Also note that the value for the scaler is the outcome's **index**,
        rather than its value. Here the SquashingScaler is the third item in the
        outcome list:

        >>> scaler.outcomes
        [MinMaxScaler(), StandardScaler(), SquashingScaler()]

        So we get ``'scaler': 2`` in the named params.

        >>> transformer.set_named_params(**best_learner.get_named_params())
        SkrubLearner(data_op=<Apply PCA>)
        >>> transformer.describe_params()
        {'scaler': 'SquashingScaler()', 'n_components': 11}

        (note that our ``transformer`` has been modified in-place.)

        >>> transformer.fit_transform({"X": X}).shape
        (100, 11)

        We can also set parameters manually:

        >>> transformer.set_named_params(n_components=7)
        SkrubLearner(data_op=<Apply PCA>)
        >>> transformer.describe_params()
        {'scaler': 'SquashingScaler()', 'n_components': 7}
        >>> transformer.fit_transform({"X": X}).shape
        (100, 7)

        Here also, note that for enumerated choices we must use the index:

        >>> transformer.set_named_params(scaler=1)
        SkrubLearner(data_op=<Apply PCA>)
        >>> transformer.describe_params()
        {'scaler': 'StandardScaler()', 'n_components': 7}

        trying to set a value directly results in an error:

        >>> best_learner.set_named_params(scaler=StandardScaler())
        Traceback (most recent call last):
            ...
        TypeError: For enumerated choices, the value must be a positional index (int) in the list of outcomes. Got value StandardScaler() of type StandardScaler for choice choose_from([MinMaxScaler(), StandardScaler(), SquashingScaler()], name='scaler').
        """  # noqa: E501
        data_op_choices = _evaluation.choices(self.data_op)
        name_to_id = {
            c.name: c_id for c_id, c in data_op_choices.items() if c.name is not None
        }

        # Check that values are indices in the list of outcomes
        for name, value in params.items():
            c = data_op_choices[name_to_id[name]]
            if hasattr(c, "outcomes"):
                # This is an enumerated choice (NumericChoices don't have `.outcomes`)
                # In this case the value must be an index into the list of outcomes.
                if not isinstance(value, numbers.Integral) or isinstance(
                    value, (bool, np.bool_)
                ):
                    raise TypeError(
                        "For enumerated choices, the value must be a positional "
                        f"index (int) in the list of outcomes. Got value {value!r} of "
                        f"type {value.__class__.__name__} for choice {c!r}."
                    )
                if not 0 <= value < len(c.outcomes):
                    raise IndexError(
                        "For enumerated choices, the value must be a positional "
                        "index (int) in the list of outcomes. "
                        f"Got index {value} out of range for choice {c!r} "
                        f"with {len(c.outcomes)} outcomes: {c.outcomes}."
                    )

        set_params(self.data_op, {name_to_id[k]: v for k, v in params.items()})
        return self

    def set_params(self, **params):
        if "data_op" in params:
            self.data_op = params.pop("data_op")

        def to_id(key):
            # scikit-learn style '__' for nested attributes
            if key.startswith("data_op__"):
                return int(key.removeprefix("data_op__"))
            # formatting of params passed to optuna:
            # <choice_id>:<choice name or human-readable repr>
            return int(key.split(":", 1)[0])

        def to_idx(val):
            # formatting of values passed to optuna for non-numeric choices:
            # <outcome_index>:<outcome name or human-readable repr>
            if isinstance(val, str):
                return int(val.split(":", 1)[0])
            return val

        set_params(self.data_op, {to_id(k): to_idx(v) for k, v in params.items()})
        return self

    def get_param_grid(self):
        grid = param_grid(self.data_op)
        new_grid = []
        for subgrid in grid:
            subgrid = {f"data_op__{k}": v for k, v in subgrid.items()}
            new_grid.append(subgrid)
        return new_grid

    def find_fitted_estimator(self, what):
        """
        Find the scikit-learn estimator that has been fitted in a ``.skb.apply()`` step.

        This can be useful for example to inspect the fitted attributes of the
        estimator.

        Parameters
        ----------
        what : str, int or callable

            Indicates which (Apply) node to look for and extract the estimator
            from.

            - If a string, it is the name (set with
              :meth:`DataOp.skb.set_name`) of the step we want to find.
            - If an int, it is the id (:attr:`DataOp.skb.id`) of the node to
              search for.
            - If a callable, it is the search predicate: it accepts a DataOp
              and returns a Boolean. The first node for which it returns True
              is used.

        Returns
        -------
        scikit-learn estimator
            The fitted estimator. Depending on the nature of the estimator it
            may be wrapped in a :class:`ApplyToCols`
            or ``skrub._apply_to_sub_frame.ApplyToSubFrame``,
            see examples below.

        See also
        --------
        DataOp.skb.find
            Search for a node directly from a DataOp.

        skrub.DataOp.skb.set_name :
            Give a name to this DataOp.

        skrub.DataOp.skb.apply :
            Apply a scikit-learn estimator to a dataframe or numpy array.

        Notes
        -----
        The IDs of nodes can be inspected with :attr:`DataOp.skb.id`, by
        passing ``show_ids=True`` to :meth:`DataOp.skb.draw_graph`, or in the
        nodes' detailed pages generated by :meth:`DataOp.skb.report`.

        Examples
        --------
        >>> from sklearn.decomposition import PCA
        >>> from sklearn.dummy import DummyClassifier
        >>> import skrub
        >>> from skrub import selectors as s

        >>> orders = skrub.datasets.toy_orders()
        >>> X, y = skrub.X(), skrub.y()
        >>> pred = (
        ...     X.skb.apply(skrub.StringEncoder(n_components=2), cols=["product"])
        ...     .skb.set_name("product_encoder")
        ...     .skb.apply(skrub.ToDatetime(), cols=["date"])
        ...     .skb.apply(skrub.DatetimeEncoder(add_total_seconds=False), cols=["date"])
        ...     .skb.apply(PCA(n_components=2), cols=s.glob("date_*"))
        ...     .skb.set_name("pca")
        ...     .skb.apply(DummyClassifier(), y=y)
        ...     .skb.set_name("classifier")
        ... )
        >>> learner = pred.skb.make_learner()
        >>> learner.fit({'X': orders.X, 'y': orders.y})
        SkrubLearner(data_op=<classifier | Apply DummyClassifier>)

        We can retrieve the fitted transformer for a given step with
        ``find_fitted_estimator``:

        >>> learner.find_fitted_estimator("classifier")
        DummyClassifier()

        Depending on the parameters passed to :meth:`DataOp.skb.apply`, the
        estimator we provide may or may not be wrapped in a
        :class:`ApplyToCols` transformer.

        Case 1: the ``StringEncoder`` is a skrub single-column transformer: it
        transforms a single column. In the learner it gets wrapped in a
        :class:`ApplyToCols` which independently fits a separate instance of the
        ``StringEncoder`` to each of the columns it transforms (in this case there is
        only one column, ``'product'``). The individual transformers can be found in the
        fitted attribute ``transformers_`` which maps column names to the corresponding
        fitted transformer.

        >>> encoder = learner.find_fitted_estimator('product_encoder')
        >>> encoder.transformers_
        {'product': StringEncoder(n_components=2)}
        >>> encoder.transformers_['product'].vectorizer_.vocabulary_
        {' pe': 2, 'pen': 12, 'en ': 8, ' pen': 3, 'pen ': 13, ' cu': 0, 'cup': 6, 'up ': 18, ' cup': 1, 'cup ': 7, ' sp': 4, 'spo': 16, 'poo': 14, 'oon': 10, 'on ': 9, ' spo': 5, 'spoo': 17, 'poon': 15, 'oon ': 11}

        This case happens when the estimator is a skrub
        single-column transformer (it has a ``__single_column_transformer__``
        attribute), the input is a DataFrame and we pass ``no_wrap=False`` (the
        default).

        Case 2: the ``PCA`` is a regular scikit-learn transformer. In the learner it
        gets wrapped in a :class:`ApplyToCols` which applies it to the subset of columns
        in the dataframe selected by the ``cols`` argument passed to ``.skb.apply()``.
        The fitted ``PCA`` can be found in the fitted attribute ``transformer_``.

        >>> pca = learner.find_fitted_estimator('pca')
        >>> pca
        ApplyToCols(cols=glob('date_*'), transformer=PCA(n_components=2))
        >>> pca.transformer_
        PCA(n_components=2)
        >>> pca.transformer_.mean_
        array([2020.,    4.,    4.], dtype=float32)

        This case happens when the estimator is a scikit-learn transformer but
        not a single-column transformer, the input is a DataFrame and we pass
        ``no_wrap=False`` (the default).

        The ``DummyRegressor`` is a scikit-learn predictor. In the learner it gets
        applied directly to the input dataframe without any wrapping.

        >>> classifier = learner.find_fitted_estimator('classifier')
        >>> classifier
        DummyClassifier()
        >>> classifier.class_prior_
        array([0.75, 0.25])

        This case (no wrapping) happens when the estimator is a scikit-learn predictor
        (not a transformer), the input is not a dataframe (e.g. it is a numpy array), or
        we pass ``.skb.apply(no_wrap=True)``.
        """  # noqa: E501
        node = self.data_op.skb.find(what)
        if node is None:
            raise ValueError(f"No node matching {what!r} could be found.")
        impl = node._skrub_impl
        if not isinstance(impl, Apply):
            raise TypeError(
                f"Node {node!r} does not represent "
                f"the application of an estimator (not created with .skb.apply())."
            )
        if not hasattr(impl, "estimator_"):
            raise NotFittedError(
                f"Node {node!r} has not been fitted. Call fit() on the learner "
                "before attempting to retrieve fitted sub-estimators."
            )
        return node._skrub_impl.estimator_

    def truncated_after(self, what):
        """Extract the part of the learner that leads up to the given step.

        This is similar to slicing a scikit-learn pipeline. It can be useful
        for example to drive the hyperparameter selection with a supervised
        task but then extract only the part of the learner that performs
        feature extraction.

        Parameters
        ----------
        what : str, int or callable
            - If a string, it is the name (set with
              :meth:`DataOp.skb.set_name`) of the step we want to extract.
            - If an int, it is the id (:attr:`DataOp.skb.id`) of the node to
              search for.
            - If a callable, it is the search predicate: it accepts a DataOp
              and returns a Boolean. The first node for which it returns True
              is returned.

        Returns
        -------
        SkrubLearner
            A skrub learner that performs all the transformations leading up to
            (and including) the required step.

        See Also
        --------
        DataOp.skb.find
            Search for a node directly from a DataOp rather than a SkrubLearner.

        DataOp.skb.find_X_y
            Find the nodes that have been marked with
            :meth:`DataOp.skb.mark_as_X` and :meth:`DataOp.skb.mark_as_y`.

        Notes
        -----
        The IDs of nodes can be inspected with :attr:`DataOp.skb.id`, by
        passing ``show_ids=True`` to :meth:`DataOp.skb.draw_graph`, or in the
        nodes' detailed pages generated by :meth:`DataOp.skb.report`.

        Examples
        --------
        >>> from sklearn.dummy import DummyClassifier
        >>> import skrub

        >>> orders = skrub.datasets.toy_orders()
        >>> X, y = skrub.X(), skrub.y()
        >>> pred = (
        ...     X.skb.apply(
        ...         skrub.TableVectorizer(datetime=skrub.DatetimeEncoder(add_total_seconds=False))
        ...     )
        ...     .skb.set_name("vectorizer")
        ...     .skb.apply(DummyClassifier(), y=y)
        ... )
        >>> learner = pred.skb.make_learner()
        >>> learner.fit({"X": orders.X, "y": orders.y})
        SkrubLearner(data_op=<Apply DummyClassifier>)
        >>> learner.predict({"X": orders.X})
        array([False, False, False, False])

        Truncate the learner after vectorization:

        >>> vectorizer = learner.truncated_after("vectorizer")
        >>> vectorizer
        SkrubLearner(data_op=<vectorizer | Apply TableVectorizer>)
        >>> vectorizer.transform({"X": orders.X})
            ID  product_cup  product_pen  ...  date_year  date_month  date_day
        0  1.0          0.0          1.0  ...     2020.0         4.0       3.0
        1  2.0          1.0          0.0  ...     2020.0         4.0       4.0
        2  3.0          1.0          0.0  ...     2020.0         4.0       4.0
        3  4.0          0.0          0.0  ...     2020.0         4.0       5.0

        Note this differs from ``find_fitted_estimator`` which extracts the inner
        scikit-learn estimator that has been fitted inside of a single step.

        This contains the full transformation up to the given step:

        >>> learner.truncated_after("vectorizer")
        SkrubLearner(data_op=<vectorizer | Apply TableVectorizer>)

        The result of ``find_fitted_estimator`` only contains the inner
        ``TableVectorizer`` that was fitted inside of the ``"vectorizer"``
        step:

        >>> learner.find_fitted_estimator("vectorizer")
        ApplyToCols(transformer=TableVectorizer(datetime=DatetimeEncoder(add_total_seconds=False)))
        """  # noqa: E501
        node = self.data_op.skb.find(what)
        if node is None:
            raise ValueError(f"No node matching {what!r} could be found.")
        if not isinstance(node, DataOp):
            # If the found node is a choice, wrap it in a DataOp
            node = as_data_op(node)
        new = self.__class__(node)
        _copy_attr(self, new, ["_is_fitted"])
        return new

    def describe_params(self):
        """Describe parameters for this learner.

        Returns a human-readable description (in form of a dict) of the
        parameters (outcomes of `choose_*` objects contained in the
        DataOp).
        """
        return describe_params(eval_choices(self.data_op), choice_graph(self.data_op))


def _to_Xy_pipeline(learner, environment):
    return learner.__skrub_to_Xy_pipeline__(environment)


def _to_env_learner(learner):
    return learner.__skrub_to_env_learner__()


def _get_classes(data_op):
    first = find_first_apply(data_op)
    if first is None:
        attribute_error(data_op, "classes_")
    try:
        estimator = first._skrub_impl.estimator_
    except AttributeError:
        attribute_error(data_op, "classes_")
    return estimator.classes_


class _XyPipelineMixin:
    def _get_env(self, X, y):
        xy_environment = {X_NAME: X}
        if y is not None:
            xy_environment[Y_NAME] = y
        return {**self.environment, **xy_environment}


class _XyPipeline(_XyPipelineMixin, SkrubLearner):
    """
    Scikit-learn compatible interface to the SkrubLearner.

    This is a private, transient class used only during cross-validation.

    It is used to swap out the fit({'baskets': ..., 'products': ...}) interface
    with the scikit-learn fit(X, y). It exists only during cross-validation and
    is converted back to the skrub learner interface after (if the fitted
    learners are kept, e.g., in the `best_learner_`). It shares state (the
    `DataOp`) with the `SkrubLearner` that it is converted to and from.

    To make the evaluation environment (the {'baskets': ...} dict) available,
    that is stored as an attribute of type SharedDict (a dict type for which
    scikit-learn's clone incurs no copy).
    """

    def __init__(self, data_op, environment):
        self.data_op = data_op
        self.environment = environment

    def __skrub_to_env_learner__(self):
        new = SkrubLearner(self.data_op)
        _copy_attr(self, new, ["_is_fitted"])
        return new

    def _eval_in_mode(self, mode, X, y=None):
        result = evaluate(self.data_op, mode, self._get_env(X, y), clear=True)
        self._set_is_fitted(mode)
        return result

    def _prepare_scorer(self, scoring, kwargs):
        scorer = check_scoring(self, scoring)
        kwargs = kwargs or {}
        if not hasattr(scorer, "get_metadata_routing"):
            return partial(scorer, **kwargs)
        scorer = copy.deepcopy(scorer)
        if hasattr(scorer, "_kwargs"):
            scorer._kwargs = {**scorer._kwargs, **kwargs}
        elif hasattr(scorer, "_scorers"):
            scorer._scorers = {
                k: self._prepare_scorer(v, kwargs) for k, v in scorer._scorers.items()
            }
        return scorer

    @staticmethod
    def _process_scores(scorer_info, scorer_output):
        name = scorer_info["name"]
        scoring = scorer_info["scoring"]
        if isinstance(scoring, str):
            return [(name or scoring, scorer_output)]
        if isinstance(scorer_output, dict):
            prefix = f"{name}_" if name else ""
            return [(f"{prefix}{k}", v) for (k, v) in scorer_output.items()]
        if not name:
            try:
                name = scoring._score_func.__name__
            except AttributeError:
                try:
                    name = scoring.__name__
                except AttributeError:
                    name = "score"
        return [(name, scorer_output)]

    def _score(self, X, y=None, cast_to_float=True, return_predictions=False):
        score_node = find_scoring_node(self.data_op)
        if score_node is None:
            result = self._eval_in_mode("score", X, y)
            return (result, {}) if return_predictions else result
        env = self._get_env(X, y)
        scorers = evaluate(
            score_node._skrub_impl.scorers,
            mode="fit_transform",
            environment=env,
            ancestor_data_op=self.data_op,
        )
        all_scores = []
        cache = dict(env.get(PREDICTIONS_NAME, {}))
        caching_estimator = _CachingXyPipeline(
            self.data_op, self.environment, X_id=id(X), cache=cache
        )
        _copy_attr(self, caching_estimator, ["_is_fitted"])
        for scorer_info in scorers:
            scorer = self._prepare_scorer(scorer_info["scoring"], scorer_info["kwargs"])
            scorer_output = scorer(caching_estimator, X, y)
            all_scores.extend(self._process_scores(scorer_info, scorer_output))
        rename = unique_renaming()
        result = {rename(name): score for name, score in all_scores}
        if cast_to_float and len(result) == 1 and not return_predictions:
            # If there is a single score stick to scikit-learn interface which
            # returns a number.
            return next(iter(result.values()))
        return (result, caching_estimator.cache) if return_predictions else result


class _CachingXyPipeline(_XyPipeline):
    def __init__(self, data_op, environment, X_id, cache):
        super().__init__(data_op, environment)
        self.X_id = X_id
        self.cache = cache

    def _eval_in_mode(self, mode, X, y=None):
        if y is not None or id(X) != self.X_id:
            # Only use caching for methods like predict, predict_proba etc.
            # (for which y is None), and when they are called on the "main" X,
            # the X that was passed to SkrubLearner.score . For example if a
            # scorer computes a metric on a subsample of the dataset (e.g. a
            # group for fairness etc.), we do not use the cached result for
            # that different input.
            return super()._eval_in_mode(mode, X, y=y)
        if mode not in self.cache:
            self.cache[mode] = super()._eval_in_mode(mode, X, y=y)
        return self.cache[mode]

    def _score(self, X, y=None):
        # If a scorer calls score(), eval in "score" mode (i.e. ignoring
        # with_scoring) rather than going into infinite recursion.
        return super()._eval_in_mode("score", X, y=y)


def data_op_needs_y(data_op):
    def is_apply_and_needs_y(node):
        if not isinstance(node, DataOp):
            # node is a choice object
            return False
        if not isinstance(node._skrub_impl, Apply):
            return False
        return node._skrub_impl.y is not None

    return data_op.skb.find(is_apply_and_needs_y) is not None


def _compute_X_y_and_cv(data_op, environment):
    """Evaluate the nodes marked with `.skb.mark_as_X()` and `.skb.mark_as_y()`."""
    nodes = find_X_y_and_cv(data_op.skb.clone())
    if "X" not in nodes:
        raise ValueError('DataOp should have a node marked with "mark_as_X()"')
    if "y" not in nodes and data_op_needs_y(data_op):
        # the estimator requests a y so some node must have been
        # marked as y
        raise ValueError('DataOp should have a node marked with "mark_as_y()"')
    values = evaluate(
        nodes,
        mode="fit_transform",
        environment=environment,
        clear=True,
        ancestor_data_op=data_op,
    )
    if "y" in nodes:
        msg = (
            "\nAre `.skb.subsample()` and `.skb.mark_as_*()` applied in the same order"
            " for both X and y?"
        )
        check_subsampled_X_y_shape(
            nodes["X"],
            nodes["y"],
            values["X"],
            values["y"],
            "fit_transform",
            environment,
            msg=msg,
        )
    values.setdefault("y")
    return values


class _Splitter:
    def __init__(self, splitter, split_kwargs):
        self.splitter = splitter
        self.split_kwargs = split_kwargs or {}

    def split(self, X, y=None, groups=None):
        # If user passed groups they will be in split_kwargs, the groups param
        # here is just for scikit-learn compatibility
        del groups
        return self.splitter.split(X, y, **self.split_kwargs)

    def get_n_splits(self, X, y=None, groups=None):
        # If user passed groups they will be in split_kwargs, the groups param
        # here is just for scikit-learn compatibility
        del groups
        return self.splitter.get_n_splits(X, y, **self.split_kwargs)

    def get_single_split(self, X, y=None, split_index=-1):
        if not isinstance(split_index, numbers.Integral):
            raise TypeError(f"split_index should be an int, got: {split_index!r}")
        n_splits = self.get_n_splits(X, y)
        if not -n_splits <= split_index < n_splits:
            raise IndexError(
                f"split_index {split_index} out of range for splitter "
                f"{self.splitter} with {n_splits} splits."
            )
        if split_index < 0:
            split_index = n_splits + split_index
        # Get the (train_idx, test_idx) pair at position split_index without
        # materializing the sequence in memory. islice() iterates over all
        # items starting from split_index and next() gets the first item from
        # that.
        return next(itertools.islice(self.split(X, y), split_index, None))


def _compute_cv_data(data_op, environment, cv):
    data = _compute_X_y_and_cv(data_op, environment)
    if cv is not None:
        return data["X"], data["y"], cv
    if "cv" in data:
        return (
            data["X"],
            data["y"],
            _Splitter(check_cv(data["cv"]), data["split_kwargs"]),
        )
    return data["X"], data["y"], None


def _rename_cv_param_learner_to_estimator(kwargs):
    if "return_estimator" in kwargs:
        raise TypeError(
            "`skrub.cross_validate` does not have a `return_estimator` parameter. The"
            " equivalent of scikit-learn's `return_estimator` is called"
            " `return_pipeline`. Use `cross_validate(return_learner=True)` instead of"
            " `cross_validate(return_estimator=True)`."
        )
    renamed = dict(kwargs)
    if "return_learner" not in renamed:
        return kwargs
    renamed["return_estimator"] = renamed.pop("return_learner")
    return renamed


def cross_validate(learner, environment, *, keep_subsampling=False, cv=None, **kwargs):
    """Cross-validate a learner built from a DataOp.

    This runs cross-validation from a learner that was built from a skrub
    DataOp with :func:`~DataOp.skb.make_learner`, :func:`~DataOp.skb.make_grid_search`
    or :func:`~DataOp.skb.make_randomized_search`.

    It is useful to run nested cross-validation of a grid search or randomized
    search.

    Parameters
    ----------
    learner : skrub learner
        A learner generated from a skrub DataOp.

    environment : dict
        Bindings for variables contained in the DataOp.

    keep_subsampling : bool, default=False
        If True, and if subsampling has been configured (see
        :meth:`~DataOp.skb.subsample`), use a subsample of the data. By
        default subsampling is not applied and all the data is used.

    cv : int, cross-validation iterator or iterable, default=None
        Cross-validation splitting strategy. It can be:

        - None: 5-fold (stratified) cross-validation
        - integer: specify the number of folds
        - sklearn `CV splitter <https://scikit-learn.org/stable/modules/cross_validation.html#cross-validation-iterators>`_
        - iterable yielding (train, test) splits as arrays of indices.

    kwargs : dict
        All other named arguments are forwarded to
        :func:`sklearn.model_selection.cross_validate`, except that scikit-learn's
        ``return_estimator`` parameter is named ``return_learner`` here.

    Returns
    -------
    dict
        Cross-validation results.

    See also
    --------
    :func:`sklearn.model_selection.cross_validate`:
        Evaluate metric(s) by cross-validation and also record fit/score times.

    :func:`~skrub.DataOp.skb.make_learner`:
        Get a skrub learner for this DataOp.

    :func:`~skrub.DataOp.skb.make_grid_search`:
        Find the best parameters with grid search.

    :func:`~skrub.DataOp.skb.make_randomized_search`:
        Find the best parameters with grid search.

    Examples
    --------
    >>> from sklearn.datasets import make_classification
    >>> from sklearn.linear_model import RidgeClassifier
    >>> import skrub

    >>> X_a, y_a = make_classification(random_state=0)
    >>> X, y = skrub.X(X_a), skrub.y(y_a)
    >>> ridge = RidgeClassifier(
    ...     **skrub.choose_float(0.01, 1.0, log=True, name="alpha")
    ... )
    >>> pred = X.skb.apply(ridge, y=y)
    >>> search = pred.skb.make_randomized_search(random_state=0)
    >>> skrub.cross_validate(search, pred.skb.get_data())['test_score']  # doctest: +SKIP
    0    0.75
    1    0.90
    2    0.80
    3    0.60
    4    0.80
    Name: test_score, dtype: float64
    """  # noqa: E501
    if not hasattr(learner, "__skrub_to_Xy_pipeline__"):
        raise ValueError(
            "`cross_validate` function requires either a Learner object or "
            f"a ParamSearch object, got {type(learner)}."
        )

    environment = env_with_subsampling(learner.data_op, environment, keep_subsampling)
    kwargs = _rename_cv_param_learner_to_estimator(kwargs)
    X, y, splitter = _compute_cv_data(learner.data_op, environment, cv)
    result = model_selection.cross_validate(
        _to_Xy_pipeline(learner, environment),
        X,
        y,
        cv=splitter,
        **kwargs,
    )
    if (fitted_learners := result.pop("estimator", None)) is not None:
        result["learner"] = [_to_env_learner(p) for p in fitted_learners]
    if (indices := result.pop("indices", None)) is not None:
        result["train_indices"] = indices["train"]
        result["test_indices"] = indices["test"]
    return pd.DataFrame(result)


def _build_split_dict(environment, X, y, train_idx, test_idx):
    X_train, X_test = _safe_indexing(X, train_idx), _safe_indexing(X, test_idx)
    train_env = {**environment, X_NAME: X_train}
    test_env = {**environment, X_NAME: X_test}
    split_info = {
        "train": train_env,
        "test": test_env,
        "X": X,
        "X_train": X_train,
        "X_test": X_test,
        "row_indices_train": train_idx,
        "row_indices_test": test_idx,
    }
    if y is not None:
        y_train, y_test = (
            _safe_indexing(y, train_idx),
            _safe_indexing(y, test_idx),
        )
        train_env[Y_NAME] = y_train
        test_env[Y_NAME] = y_test
        split_info["y"] = y
        split_info["y_train"] = y_train
        split_info["y_test"] = y_test
    return split_info


def train_test_split(
    data_op,
    environment,
    *,
    keep_subsampling=False,
    split_func=None,
    **split_func_kwargs,
):
    """Split an environment into training and testing environments.

    This functionality is exposed to users through the
    ``DataOp.skb.train_test_split()`` method. See the corresponding docstring for
    details and examples.
    """
    environment = env_with_subsampling(data_op, environment, keep_subsampling)
    data = _compute_X_y_and_cv(data_op, environment)
    X, y = data["X"], data["y"]
    if split_func is None and "cv" in data:
        extra_kwargs = set(split_func_kwargs).difference({"split_index"})
        if extra_kwargs:
            raise ValueError(
                "When using the splitter passed to .skb.mark_as_X(),\n"
                "the only split_func_kwarg accepted "
                "by .skb.train_test_split() is 'split_index'.\n"
                f"The splitter passed to .skb.mark_as_X() was:\n{data['cv']}\n"
                f"Got extra kwargs: {list(extra_kwargs)}."
            )
        splitter = _Splitter(check_cv(data["cv"]), data["split_kwargs"])
        train_idx, test_idx = splitter.get_single_split(X, y, **split_func_kwargs)
        return _build_split_dict(environment, X, y, train_idx, test_idx)

    split_func = model_selection.train_test_split if split_func is None else split_func
    if y is None:
        split = dict(zip(("X_train", "X_test"), split_func(X, **split_func_kwargs)))
    else:
        split = dict(
            zip(
                ("X_train", "X_test", "y_train", "y_test"),
                split_func(X, y, **split_func_kwargs),
            )
        )
    split["train"] = {**environment, X_NAME: split["X_train"]}
    split["test"] = {**environment, X_NAME: split["X_test"]}
    split["X"] = X
    if y is not None:
        split["train"][Y_NAME] = split["y_train"]
        split["test"][Y_NAME] = split["y_test"]
        split["y"] = y
    return split


def iter_cv_splits(data_op, environment, *, keep_subsampling=False, cv=None):
    """Yield splits of an environment into training and testing environments.

    This functionality is exposed to users through the
    ``DataOp.skb.iter_cv_splits()`` method. See the corresponding docstring for
    details and examples.
    """
    environment = env_with_subsampling(data_op, environment, keep_subsampling)
    X, y, splitter = _compute_cv_data(data_op, environment, cv)
    cv = check_cv(splitter)
    for train_idx, test_idx in cv.split(X, y):
        yield _build_split_dict(environment, X, y, train_idx, test_idx)


class _BaseParamSearch(_DataOpWrapperMixin, SkrubBaseEstimator):
    """Base class for hyperparameter search objects.

    It defines some default implementations for getting results, plotting, and
    using the best learner.

    Subclasses must define __skrub_to_Xy_pipeline__ and fit.
    After fit, the attributes data_op, cv_results_, best_learner_ (unless refit
    is False), and refit_ must be available.
    """

    def __getattr__(self, name):
        if name not in supported_modes(self.data_op):
            attribute_error(self, name)

        def f(*args, **kwargs):
            return self._call_predictor_method(name, *args, **kwargs)

        f.__name__ = name
        return f

    def _call_predictor_method(self, name, environment, **kwargs):
        check_is_fitted(self, "cv_results_")
        if not hasattr(self, "best_learner_"):
            raise AttributeError(
                "This parameter search was initialized with `refit=False`. "
                f"{name} is available only after refitting on the best parameters. "
                "Please pass another value to `refit` or fit a learner manually "
                "using the `best_params_` or `cv_results_` attributes."
            )
        return getattr(self.best_learner_, name)(environment, **kwargs)

    @property
    def results_(self):
        """
        Cross-validation results containing parameters and scores in a dataframe.
        """
        try:
            return self._get_cv_results_table()[0]
        except NotFittedError:
            attribute_error(self, "results_")

    @property
    def detailed_results_(self):
        """
        More detailed cross-validation results table.

        Similar to ``results_`` but also contains the standard deviation of
        scores across folds, the scores on training data, and the fit and
        score durations.
        """
        try:
            return self._get_cv_results_table(detailed=True)[0]
        except NotFittedError:
            attribute_error(self, "results_")

    def _get_score_names(self):
        return [
            k.removeprefix("mean_test_")
            for k in self.cv_results_.keys()
            if k.startswith("mean_test_")
        ]

    def _get_choice_names(self):
        return [
            n
            for c in choice_graph(self.data_op)["choices"].values()
            if (n := c.name) is not None
        ]

    def _get_cv_results_table(self, detailed=False):
        check_is_fitted(self, "cv_results_")
        data_op_choices = choice_graph(self.data_op)

        all_rows = []
        for params in self.cv_results_["params"]:
            params = {int(k.removeprefix("data_op__")): v for k, v in params.items()}
            all_rows.append(describe_params(params, data_op_choices))

        table = pd.DataFrame(
            all_rows, columns=list(data_op_choices["choice_display_names"].values())
        )
        columns_metadata = []
        for c_id, display_name in data_op_choices["choice_display_names"].items():
            c = data_op_choices["choices"][c_id]
            columns_metadata.append({"type": "choice", "name": c.name})
        score_names = self._get_score_names()

        if isinstance(self.refit_, str):
            score_names.insert(0, score_names.pop(score_names.index(self.refit_)))
        result_keys = [
            *(f"mean_test_{n}" for n in score_names),
            *(f"std_test_{n}" for n in score_names),
            "mean_fit_time",
            "std_fit_time",
            "mean_score_time",
            "std_score_time",
            *(f"mean_train_{n}" for n in score_names),
            *(f"std_train_{n}" for n in score_names),
        ]
        new_names = _join_utils.pick_column_names(table.columns, result_keys)
        renaming = dict(zip(table.columns, new_names))
        table.columns = new_names
        metadata = _get_results_metadata(data_op_choices)
        metadata["log_scale_columns"] = [
            renaming[c] for c in metadata["log_scale_columns"]
        ]
        if detailed:
            for k in result_keys[len(score_names) :][::-1]:
                if k in self.cv_results_:
                    table.insert(table.shape[1], k, self.cv_results_[k])
                    columns_metadata.append({"type": "score", "name": k})
        for k in result_keys[: len(score_names)][::-1]:
            table.insert(table.shape[1], k, self.cv_results_[k])
            columns_metadata.append({"type": "score", "name": k})
        metadata["col_score"] = f"mean_test_{score_names[0]}"
        metadata["columns_metadata"] = dict(zip(table.columns, columns_metadata))
        table = table.sort_values(
            metadata["col_score"],
            ascending=False,
            ignore_index=True,
            kind="stable",
        )
        return table, metadata

    def plot_results(
        self,
        *,
        colorscale=DEFAULT_COLORSCALE,
        min_score=None,
        show_scores=None,
        show_choices=None,
        show_times=None,
    ):
        """Create a parallel coordinate plot of the cross-validation results.

        Plotly must be installed to use this method.

        Parameters
        ----------
        colorscale : str, optional
            A colorscale name understood by plotly.

        min_score : float, optional
            Lines for models that have a score lower than ``min_score`` are not
            displayed, and the color scale lower bound is adjusted accordingly.
            This is useful when we are only interested in the models that
            perform well, to make the plot less cluttered and to make better
            use of the colorscale's range.

        show_scores : list of str, optional
            List of score names to show
            (e.g. "accuracy" in ``.skb.with_scoring(["roc_auc", "accuracy"])``).
            By default all are shown.

        show_choices : list of str, optional
            List of choice names to show
            (e.g. "alpha" in ``choose_float(0.0, 1.0, name="alpha")``).
            Only choices that were given an explicit name (with the ``name``
            parameter, as above) can be selected by the filter.
            By default there is no filtering and all choices (even those
            without names) are shown.

        show_times : list of str, optional
            List of durations to show. Available times are ["fit", "score"].
            By default both are shown.

        Returns
        -------
        Plotly Figure
        """

        check_is_fitted(self, "cv_results_")

        # Check that requested show_scores, show_choices, and show_times
        # (if any) are available

        def _check(requested, available, name):
            if isinstance(requested, str):
                requested = [requested]
            if requested is not None:
                missing = set(requested).difference(available)
                if missing:
                    raise ValueError(
                        f"The following {name} were requested in show_{name} "
                        f"but do not exist in the results:\n{missing}.\n"
                        f"The available {name} are:\n{available}."
                    )
            return requested

        show_scores = _check(show_scores, self._get_score_names(), "scores")
        show_choices = _check(show_choices, self._get_choice_names(), "choices")
        show_times = _check(show_times, ["fit", "score"], "times")

        # Prepare the figure data

        cv_results, metadata = self._get_cv_results_table(detailed=True)

        # Find columns to show based on show_scores, show_choices and show_times

        to_drop = set()
        for col_name, col_meta in metadata["columns_metadata"].items():
            if col_meta["type"] == "score":
                if col_meta["name"].startswith("std_") or col_meta["name"].startswith(
                    "mean_train_"
                ):
                    to_drop.add(col_name)
                if (
                    show_scores is not None
                    and col_meta["name"].removeprefix("mean_test_") not in show_scores
                ):
                    to_drop.add(col_name)
            if col_meta["type"] == "choice":
                if show_choices is not None and col_meta["name"] not in show_choices:
                    to_drop.add(col_name)
        for meth in ["fit", "score"]:
            if show_times is None or meth in show_times:
                to_drop.discard(f"mean_{meth}_time")
            else:
                to_drop.add(f"mean_{meth}_time")
        to_show = set(cv_results.columns) - to_drop

        # Find rows to show based on min_score

        if min_score is not None:
            col_score = metadata["col_score"]
            cv_results = cv_results[cv_results[col_score] >= min_score]
        if not cv_results.shape[0]:
            raise ValueError("No results to plot")

        # Make the figure

        return plot_parallel_coord(
            cv_results=cv_results,
            show_columns=to_show,
            metadata=metadata,
            colorscale=colorscale,
        )


def _get_results_metadata(data_op_choices):
    log_scale_columns = set()
    int_columns = set()
    for choice_id, choice in data_op_choices["choices"].items():
        if isinstance(choice, BaseNumericChoice):
            choice_name = data_op_choices["choice_display_names"][choice_id]
            if choice.log:
                log_scale_columns.add(choice_name)
            if choice.to_int:
                int_columns.add(choice_name)
    return {
        "log_scale_columns": list(log_scale_columns),
        "int_columns": list(int_columns),
    }


def default_score(estimator, X, y=None):
    """
    Score an estimator by calling its .score() method.
    """
    # We wrap estimator.score to force sklearn to take refit parameter into account.
    #
    # The 'refit' parameter of GridSearchCV and RandomizedSearchCV can be a
    # string to specify which score defines the best model, but only when they
    # are passed a 'scoring' parameter. When using the learner's score()
    # method, i.e. when 'scoring' is None, they assume it returns a single
    # score and that 'refit' is a Boolean.
    #
    # When scorers are configured with .skb.with_scoring() a SkrubLearner.score
    # returns a dict of scores. By passing this wrapper as the 'scoring'
    # parameter we can reach the score() method while having the possibility to
    # pass a string (score name) as 'refit'.

    return estimator.score(X, y=y)


@set_module("skrub")
class ParamSearch(_BaseParamSearch):
    """Learner that evaluates a skrub DataOp with hyperparameter tuning.

    This class is not meant to be instantiated manually, ``ParamSearch``
    objects are created by calling :meth:`~DataOp.skb.make_grid_search()` or
    :meth:`~DataOp.skb.make_randomized_search()` on a DataOp.

    Its methods accept a dictionary of inputs rather than ``X`` and ``y``. See
    :meth:`ParamSearch.with_sklearn_interface` to obtain an estimator with the
    standard scikit-learn interface.
    """

    def __init__(self, data_op, search):
        self.data_op = data_op
        self.search = search

    def __skrub_to_Xy_pipeline__(self, environment):
        new = _XyParamSearch(self.data_op, self.search, _SharedDict(environment))
        _copy_attr(self, new, _SEARCH_FITTED_ATTRIBUTES)
        return new

    def fit(self, environment):
        self.refit_ = self.search.refit
        search = clone(self.search)
        search.estimator = _XyPipeline(self.data_op, _SharedDict(environment))
        param_grid = search.estimator.get_param_grid()
        if hasattr(search, "param_grid"):
            search.param_grid = param_grid
        else:
            assert hasattr(search, "param_distributions")
            search.param_distributions = param_grid
        X, y, splitter = _compute_cv_data(self.data_op, environment, search.cv)
        search.cv = splitter
        if search.scoring is None:
            search.scoring = default_score
        search.fit(X, y)
        _copy_attr(search, self, _SKLEARN_SEARCH_FITTED_ATTRIBUTES_TO_COPY)
        try:
            self.best_learner_ = _to_env_learner(search.best_estimator_)
        except AttributeError:
            # refit is set to False, there is no best_estimator_
            pass
        return self

    def _sk_visual_block_(self):
        # Function called by scikit-learn to get the kind of estimator to
        # display (nested in parallel or sequentially, or not nested). We
        # override it to not display the inner search object and add detail to
        # the title.
        name = self.__class__.__name__
        if hasattr(self.search, "param_grid"):
            name += " (grid search)"
        else:
            name += " (randomized search)"
        return _VisualBlock("single", self, names=name, name_details=repr(self))

    def _get_params_html(self, deep=True, doc_link=""):
        # Function called by scikit-learn to display the estimator params in
        # diagram.
        # We override it to display the graph and the search parameters (n_iter etc.)

        data_op_html = self.data_op._repr_html_()
        search_params = self.search._get_params_html()
        search_params.pop("estimator")
        search_params.pop("param_grid", None)
        search_params.pop("param_distributions", None)
        sklearn_html = search_params._repr_html_inner()
        html = f"<div><div>{sklearn_html}</div><div>{data_op_html}</div></div>"
        return _SklearnParamsReprHtml(html)


class _XyParamSearch(_XyPipelineMixin, ParamSearch):
    # Similar to _XyPipeline but for ParamSearch. See _XyPipeline docstring.

    def __init__(self, data_op, search, environment):
        self.data_op = data_op
        self.search = search
        self.environment = environment

    def __skrub_to_env_learner__(self):
        new = ParamSearch(self.data_op, self.search)
        _copy_attr(self, new, _SEARCH_FITTED_ATTRIBUTES)
        return new

    @property
    def classes_(self):
        if not hasattr(self, "best_learner_"):
            attribute_error(self, "classes_")
        try:
            return _get_classes(self.best_learner_.data_op)
        except AttributeError:
            attribute_error(self, "classes_")

    def fit(self, X, y=None):
        super().fit(self._get_env(X, y))
        return self

    def _call_predictor_method(self, name, X, y=None):
        return getattr(self.best_learner_, name)(self._get_env(X, y))
