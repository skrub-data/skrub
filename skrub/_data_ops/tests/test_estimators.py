import copy
import io
import pickle
import warnings
from collections import defaultdict
from functools import partial
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import sklearn
from numpy.testing import assert_allclose
from sklearn.base import BaseEstimator, clone
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs, make_classification
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import FitFailedWarning, NotFittedError
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    get_scorer,
    make_scorer,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    LeaveOneGroupOut,
    TimeSeriesSplit,
    cross_validate,
    train_test_split,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

import skrub
from skrub._data_ops._estimator import _SharedDict

#
# testing utils
#


def is_fitted(estimator):
    try:
        check_is_fitted(estimator)
        return True
    except NotFittedError:
        return False


@skrub.deferred
def _read_csv(csv_str):
    return pd.read_csv(io.BytesIO(csv_str), encoding="utf-8")


def _to_csv(df):
    buf = io.BytesIO()
    df.to_csv(buf, index=False, encoding="utf-8")
    return buf.getvalue()


def _make_classifier(X, y):
    return (
        X.skb.apply(SelectKBest(), y=y)
        .skb.apply(StandardScaler())
        .skb.apply(
            HistGradientBoostingClassifier(
                max_iter=20,
                learning_rate=skrub.choose_float(
                    0.01, 0.9, log=True, n_steps=4, name="learning_rate"
                ),
            ),
            y=y,
        )
    )


def _simple_data():
    X, y = make_classification(random_state=0)
    return {"X": X, "y": y}


def _simple_data_classifier():
    return _make_classifier(skrub.X(), skrub.y())


def _unprocessed_data():
    X, y = make_classification(random_state=0)
    X = pd.DataFrame(X, columns=[f"c_{i}" for i in range(X.shape[1])]).assign(
        ID=np.arange(X.shape[0])
    )
    y = pd.DataFrame({"target": y, "ID": X["ID"]}).sample(frac=1).reset_index()
    return {"X": _to_csv(X), "y": _to_csv(y)}


def _unprocessed_X_y():
    X, y = skrub.var("X"), skrub.var("y")
    X = _read_csv(X)
    y = _read_csv(y)
    y = X.merge(y, on="ID", how="left")["target"].skb.mark_as_y()
    X = X.drop(columns="ID").skb.mark_as_X()
    return X, y


def _unprocessed_data_classifier():
    return _make_classifier(*_unprocessed_X_y())


def get_data_op_and_data(data_kind):
    assert data_kind in ["simple", "unprocessed"]
    if data_kind == "simple":
        return _simple_data_classifier(), _simple_data()
    return _unprocessed_data_classifier(), _unprocessed_data()


@pytest.fixture(params=["simple", "unprocessed"])
def _data_op_and_data(request):
    data_kind = request.param
    data_op, data = get_data_op_and_data(data_kind)
    return {"data_kind": data_kind, "data_op": data_op, "data": data}


@pytest.fixture
def data_op(_data_op_and_data):
    return _data_op_and_data["data_op"]


@pytest.fixture
def data(_data_op_and_data):
    return _data_op_and_data["data"]


@pytest.fixture
def data_kind(_data_op_and_data):
    return _data_op_and_data["data_kind"]


@pytest.fixture(params=[None, 1, 2])
def n_jobs(request):
    return request.param


@pytest.fixture(params=("sklearn", "optuna"))
def randomized_search_backend(request):
    backend = request.param
    if backend == "optuna":
        pytest.importorskip("optuna")
    return backend


#
# fit, predict, param search & (possibly nested) cross-validation
#


def test_fit_predict():
    data_op, data = get_data_op_and_data("simple")
    learner = data_op.skb.make_learner()
    X_train, X_test, y_train, y_test = train_test_split(
        data["X"], data["y"], shuffle=False
    )
    with pytest.raises(NotFittedError):
        learner.predict({})
    learner.fit({"X": X_train, "y": y_train})

    # Note that y is missing from the environment here. It is not needed for
    # predict (or transform, score etc.)
    assert learner.decision_function({"X": X_test}).shape == (25,)
    predicted = learner.predict({"X": X_test})

    assert accuracy_score(y_test, predicted) == pytest.approx(0.96, abs=0.05)


def test_cross_validate(data_op, data, n_jobs):
    results = data_op.skb.cross_validate(data, n_jobs=n_jobs, return_learner=True)
    learners = results["learner"]
    assert len(learners) == 5
    for p in learners:
        assert p.__class__.__name__ == "SkrubLearner"
        assert is_fitted(p)
    score = results["test_score"]
    assert len(score) == 5

    assert score.mean() == pytest.approx(0.92, abs=0.05)


def test_cross_validate_with_scoring():
    X_a, y_a = make_classification(random_state=0)
    X = skrub.X(X_a)

    def get_sample_weight(X):
        return np.abs(X[:, 0])

    sw_a = get_sample_weight(X_a)
    sw = X.skb.apply_func(get_sample_weight)

    # Single metric without kwargs

    data_op = X.skb.apply(DummyClassifier(), y=skrub.y(y_a))
    skrub_scores = data_op.skb.with_scoring("accuracy").skb.cross_validate()
    sklearn_scores = cross_validate(DummyClassifier(), X_a, y_a, scoring="accuracy")
    assert np.allclose(skrub_scores["test_score"], sklearn_scores["test_score"])

    # Different types of scoring such as strings, callables and multimetric

    acc_scorer = make_scorer(accuracy_score)
    roc_scorer = make_scorer(roc_auc_score)

    def custom_brier_score(estimator, X, y):
        return get_scorer("neg_brier_score")(estimator, X, y)

    def custom_roc_auc(estimator, X, y):
        return get_scorer("roc_auc")(estimator, X, y)

    # unlikely case of a scorer with metadata routing but not _kwargs nor
    # _scorers, mostly here to get full test coverage
    custom_roc_auc.get_metadata_routing = None

    skrub_scores = (
        data_op.skb.with_scoring("accuracy")
        .skb.with_scoring("roc_auc", name="ROC")
        .skb.with_scoring(
            {
                "accuracy": acc_scorer,
                "roc": roc_scorer,
                "custom_brier": custom_brier_score,
                "custom_roc_auc": custom_roc_auc,
            },
            name="in_dict",
        )
        .skb.cross_validate()
    )
    sklearn_scores = cross_validate(
        DummyClassifier(),
        X_a,
        y_a,
        scoring={
            "accuracy": acc_scorer,
            "ROC": roc_scorer,
            "in_dict_accuracy": acc_scorer,
            "in_dict_roc": roc_scorer,
            "in_dict_custom_brier": custom_brier_score,
            "in_dict_custom_roc_auc": custom_roc_auc,
        },
    )
    for name in [
        "accuracy",
        "ROC",
        "in_dict_accuracy",
        "in_dict_roc",
        "in_dict_custom_brier",
        "in_dict_custom_roc_auc",
    ]:
        assert np.allclose(skrub_scores[f"test_{name}"], sklearn_scores[f"test_{name}"])

    # Using dynamically-computed kwargs or a dynamically-computed-scorer

    data_op = X.skb.apply(
        DummyClassifier(), y=skrub.y(y_a), fit_kwargs={"sample_weight": sw}
    )
    kwargs_skrub_scores = data_op.skb.with_scoring(
        "accuracy", kwargs={"sample_weight": sw}
    ).skb.cross_validate()

    deferred_skrub_scores = data_op.skb.with_scoring(
        skrub.deferred(make_scorer)(accuracy_score, sample_weight=sw), name="accuracy"
    ).skb.cross_validate()

    scorer = make_scorer(accuracy_score)
    with sklearn.config_context(enable_metadata_routing=True):
        scorer.set_score_request(sample_weight=True)
        sklearn_scores = cross_validate(
            DummyClassifier().set_fit_request(sample_weight=True),
            X_a,
            y_a,
            scoring=scorer,
            params=dict(sample_weight=sw_a),
        )
    for skrub_scores in [kwargs_skrub_scores, deferred_skrub_scores]:
        assert np.allclose(skrub_scores["test_score"], sklearn_scores["test_score"])


def test_score_no_scoring():
    data_op, data = get_data_op_and_data("simple")
    split = data_op.skb.train_test_split(data)
    learner = data_op.skb.make_learner().fit(split["train"])
    skrub_score = learner.score(split["test"])
    pred = learner.predict(split["test"])
    sklearn_score = accuracy_score(split["y_test"], pred)
    assert np.allclose(skrub_score, sklearn_score)


def test_score_with_scoring():
    data_op, data = get_data_op_and_data("simple")
    data_op = data_op.skb.with_scoring("neg_brier_score")
    split = data_op.skb.train_test_split(data)
    learner = data_op.skb.make_learner().fit(split["train"])
    skrub_score = learner.score(split["test"])["neg_brier_score"]
    pred = learner.predict_proba(split["test"])[:, 1]
    sklearn_score = -brier_score_loss(split["y_test"], pred)
    assert np.allclose(skrub_score, sklearn_score)


def test_with_scoring_names():
    data_op, data = get_data_op_and_data("simple")
    acc_scorer = make_scorer(accuracy_score)

    def acc_scorer_func(e, X, y):
        return acc_scorer(e, X, y)

    acc_scorer_func_no_name = partial(acc_scorer_func)

    data_op = (
        data_op.skb.with_scoring("accuracy")
        .skb.with_scoring(acc_scorer)
        .skb.with_scoring(acc_scorer, name="accuracy_with_name")
        .skb.with_scoring(acc_scorer_func_no_name)
        .skb.with_scoring("accuracy")
        .skb.with_scoring({"a1": acc_scorer, "a2": acc_scorer_func}, name="dict_name")
    )
    scores = data_op.skb.make_learner().fit(data).score(data)
    assert list(scores.keys()) == [
        "accuracy",
        "accuracy_score",
        "accuracy_with_name",
        "score",
        "accuracy_1",
        "dict_name_a1",
        "dict_name_a2",
    ]


def test_score_caching():
    X, y = make_classification(random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)

    class CountingDummy(DummyClassifier):
        counts = defaultdict(int)

        def predict(self, X):
            self.counts["predict"] += 1
            return super().predict(X)

        def predict_proba(self, X):
            self.counts["predict_proba"] += 1
            return super().predict_proba(X)

    def my_accuracy(e, X, y):
        return accuracy_score(y, e.predict(X))

    def my_accuracy_on_subset(e, X, y):
        return accuracy_score(y[:20], e.predict(X[:20]))

    def builtin_score(e, X, y):
        return e.score(X, y)

    learner = (
        skrub.X()
        .skb.apply(CountingDummy(), y=skrub.y())
        .skb.with_scoring("accuracy")
        .skb.with_scoring("f1")
        .skb.with_scoring("roc_auc")
        .skb.with_scoring("neg_brier_score")
        .skb.with_scoring("neg_log_loss")
        .skb.with_scoring(my_accuracy)
        .skb.with_scoring(my_accuracy_on_subset)
        .skb.with_scoring(builtin_score)
        .skb.make_learner()
        .fit({"X": X_train, "y": y_train})
    )

    scores = learner.score({"X": X_test, "y": y_test})
    assert scores["accuracy"] == 0.44
    assert scores["my_accuracy_on_subset"] == 0.35
    assert scores["builtin_score"] == scores["accuracy"]
    # predict:
    #  . 1 in accuracy()
    #  . 1 in my_accuracy_on_subset() because it is called on a different X
    #  . 1 in builtin_score because it is called directly by
    #    DummyClassifier.score which does not use the cache
    #   (cached in f1, my_accuracy)
    # predict_proba:
    #  . 1 in roc_auc
    #    (cached in neg_brier_score and neg_log_loss)
    assert CountingDummy.counts == {"predict": 3, "predict_proba": 1}

    prediction = learner.predict({"X": X_test, "y": y_test})
    CountingDummy.counts.clear()
    # called only for my_accuracy_on_subset and builtin_score
    new_scores = learner.score(
        {"X": X_test, "y": y_test, "skrub.predictions": {"predict": prediction}}
    )
    assert new_scores == scores
    # predict called only for my_accuracy_on_subset and builtin_score
    assert CountingDummy.counts == {"predict": 2, "predict_proba": 1}


def test_score_caching_non_predict_methods():
    # trigger corner case for codecov
    X, y = make_classification(random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)
    train_env = {"X": X_train, "y": y_train}
    test_env = {"X": X_test, "y": y_test}
    learner = (
        skrub.X()
        .skb.apply(DummyClassifier(), y=skrub.y())
        .skb.with_scoring(lambda e, X, y: e.fit(X, y) and 3.0, name="s")
        .skb.make_learner()
        .fit(train_env)
    )
    assert learner.score(test_env)["s"] == 3.0


def test_score_return_predictions():
    X, y = make_classification(random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)
    train_env = {"X": X_train, "y": y_train}
    learner = (
        skrub.X()
        .skb.apply(DummyClassifier(), y=skrub.y())
        .skb.with_scoring("accuracy")
        .skb.with_scoring("roc_auc")
        .skb.make_learner()
        .fit(train_env)
    )
    test_env = {"X": X_test, "y": y_test}
    scores, predictions = learner.score(test_env, return_predictions=True)
    assert scores["accuracy"] == 0.44
    assert list(predictions.keys()) == ["predict", "predict_proba"]
    assert (predictions["predict"] == learner.predict(test_env)).all()
    assert (predictions["predict_proba"] == learner.predict_proba(test_env)).all()

    # When only the applied estimator's score() is called, we have no
    # predictions to cache
    learner_no_scoring = (
        skrub.X()
        .skb.apply(DummyClassifier(), y=skrub.y())
        .skb.make_learner()
        .fit(train_env)
    )
    acc, new_pred = learner_no_scoring.score(test_env, return_predictions=True)
    assert acc == 0.44
    assert new_pred == {}


def test_score_provide_predictions():
    X, y = make_classification(random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)
    train_env = {"X": X_train, "y": y_train}
    test_env = {"X": X_test, "y": y_test}
    learner = (
        skrub.X()
        .skb.apply(DummyClassifier(), y=skrub.y())
        .skb.with_scoring("accuracy")
        .skb.make_learner()
        .fit(train_env)
    )
    prediction = learner.predict(test_env)
    assert learner.score(test_env) == learner.score(
        test_env | {"skrub.predictions": {"predict": prediction}}
    )

    # check that the prediction in the env is actually being used
    assert learner.score(test_env | {"skrub.predictions": {"predict": y_test}}) == {
        "accuracy": 1.0
    }

    # when using the builtin score 'skrub.predictions' is not used
    learner_no_scoring = (
        skrub.X()
        .skb.apply(DummyClassifier(), y=skrub.y())
        .skb.make_learner()
        .fit(train_env)
    )
    assert (
        learner_no_scoring.score(test_env | {"skrub.predictions": {"predict": y_test}})
        == 0.44
    )


def test_scorer_calls_score():
    # Test case where the scorer passed to with_scoring calls score(): it uses
    # the applied estimator's score instead of the skrublearner's score which
    # would fall into infinite recursion.
    #
    # As in scikit-learn cross_validate, the scorer None also gives that result
    # (with the key 'score')

    X, y = make_classification(random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False)
    train_env = {"X": X_train, "y": y_train}
    test_env = {"X": X_test, "y": y_test}

    def estimator_score(e, X, y):
        return e.score(X, y)

    learner = (
        skrub.X()
        .skb.apply(DummyClassifier(), y=skrub.y())
        .skb.with_scoring("accuracy")
        .skb.with_scoring(estimator_score)
        .skb.with_scoring(None)
        .skb.make_learner()
        .fit(train_env)
    )
    scores = learner.score(test_env)
    assert scores["estimator_score"] == scores["accuracy"] == scores["score"]


def test_cross_validate_return_indices():
    """
    Non-regression for #1487.
    """
    data_op, data = get_data_op_and_data("simple")
    results = data_op.skb.cross_validate(data, return_indices=True)
    for col in ["train_indices", "test_indices"]:
        assert col in results.columns


def test_cross_validate_type_error():
    # Checks that cross_validate fails as expected when passed anything
    # other than a Learner, ParamSearch or OptunaParamSearch object
    data_op, data = get_data_op_and_data("simple")
    learner = data_op.skb.make_learner()
    skrub.cross_validate(learner, data)

    with pytest.raises(
        ValueError,
        match="`cross_validate` function requires either a Learner object or "
        "a ParamSearch object, got *.",
    ):
        skrub.cross_validate(data_op, data)


def test_return_estimator():
    data_op, data = get_data_op_and_data("simple")
    with pytest.raises(TypeError, match=".*return_learner"):
        data_op.skb.cross_validate(data, return_estimator=True)


def test_randomized_search(data_op, data, n_jobs, randomized_search_backend):
    search = data_op.skb.make_randomized_search(
        n_iter=3, n_jobs=n_jobs, random_state=0, backend=randomized_search_backend
    )
    with pytest.raises(NotFittedError):
        search.predict(data)
    assert not hasattr(search, "results_")
    assert not hasattr(search, "detailed_results_")
    search.fit(data)
    assert list(search.results_.columns) == ["learning_rate", "mean_test_score"]
    assert list(search.detailed_results_.columns) == [
        "learning_rate",
        "std_score_time",
        "mean_score_time",
        "std_fit_time",
        "mean_fit_time",
        "std_test_score",
        "mean_test_score",
    ]
    assert search.results_["mean_test_score"].iloc[0] == pytest.approx(0.89, abs=0.05)
    assert search.decision_function(data).shape == (100,)
    train_score = search.score(data)
    assert train_score == pytest.approx(0.96, abs=0.05)


def test_randomized_search_with_scoring(randomized_search_backend):
    data_op, data = get_data_op_and_data("simple")

    # single score

    split = data_op.skb.train_test_split(data)

    search = data_op.skb.with_scoring("neg_brier_score").skb.make_randomized_search(
        n_iter=3, random_state=0, backend=randomized_search_backend
    )
    search.fit(split["train"])
    assert (search.results_["mean_test_score"] <= 0).all()
    assert search.score(split["test"])["neg_brier_score"] < 0

    # multiple scores

    search = data_op.skb.with_scoring(
        ["neg_brier_score", "roc_auc"]
    ).skb.make_randomized_search(
        n_iter=3, random_state=0, backend=randomized_search_backend, refit="roc_auc"
    )
    search.fit(split["train"])
    assert (search.results_["mean_test_neg_brier_score"] <= 0).all()
    assert list(search.score(split["test"]).keys()) == ["neg_brier_score", "roc_auc"]
    # Test return_predictions is forwarded to best_learner_.score
    scores, predictions = search.score(split["test"], return_predictions=True)
    assert list(scores.keys()) == ["neg_brier_score", "roc_auc"]
    assert predictions["predict_proba"].shape == (split["y_test"].shape[0], 2)


def test_grid_search(data_op, data, n_jobs):
    search = data_op.skb.make_grid_search(n_jobs=n_jobs)
    search.fit(data)
    assert search.results_["mean_test_score"].iloc[0] == pytest.approx(0.92, abs=0.05)
    assert search.decision_function(data).shape == (100,)
    train_score = search.score(data)
    assert train_score == pytest.approx(0.94, abs=0.05)


def test_no_names():
    X, y = make_classification(random_state=0, n_samples=20)
    e = (
        skrub.X(X)
        .skb.apply(StandardScaler(with_mean=skrub.choose_bool()))
        .skb.apply(StandardScaler(with_mean=skrub.choose_bool()))
        .skb.apply(StandardScaler(with_mean=skrub.choose_bool(name="m")))
        .skb.apply(LogisticRegression(), y=skrub.y(y))
    ).skb.make_grid_search(fitted=True, cv=2)
    assert list(e.results_.columns) == [
        "choose_bool()",
        "choose_bool()_1",
        "m",
        "mean_test_score",
    ]


def test_nested_cv(
    data_op, data, data_kind, n_jobs, monkeypatch, randomized_search_backend
):
    search = data_op.skb.make_randomized_search(
        n_iter=3, n_jobs=n_jobs, random_state=0, backend=randomized_search_backend
    )
    mock = Mock(side_effect=pd.read_csv)
    monkeypatch.setattr(pd, "read_csv", mock)

    results = skrub.cross_validate(search, data, n_jobs=n_jobs, return_learner=True)
    assert not is_fitted(search)
    score = results["test_score"]
    learners = results["learner"]
    assert len(learners) == 5
    for p in learners:
        assert is_fitted(p)
        assert p.__class__.__name__ in ("ParamSearch", "OptunaParamSearch")

    # when data is loaded from csv we check that the caching results in
    # read_csv being called exactly twice (we have 2 different 'files' to
    # load).
    assert mock.call_count == (2 if data_kind == "unprocessed" else 0)

    assert len(score) == 5
    assert score.mean() == pytest.approx(0.92, abs=0.08)


def test_unsupervised_no_y():
    X = np.random.default_rng(0).normal(size=(30, 20))
    data_op = skrub.X(X).skb.apply(
        PCA(**skrub.choose_from([4, 8], name="n_components"))
    )
    data_op_scores = skrub.cross_validate(
        data_op.skb.make_grid_search(), data_op.skb.get_data()
    )["test_score"]
    sklearn_search = GridSearchCV(PCA(), {"n_components": [4, 8]})
    sklearn_scores = cross_validate(sklearn_search, X)["test_score"]
    assert_allclose(sklearn_scores, data_op_scores)


def test_grid_search_default_score_no_y():
    X = np.random.default_rng(0).normal(size=(30, 20))
    data_op = skrub.X(X).skb.apply(
        PCA(**skrub.choose_from([4, 8], name="n_components"))
    )
    scores = data_op.skb.make_grid_search(fitted=True).results_["mean_test_score"]
    assert not scores.isna().any()


def test_unsupervised():
    X, y = make_blobs(n_samples=10, random_state=0)
    k_means = KMeans(n_clusters=2, random_state=0, n_init=1)
    e = skrub.X(X).skb.apply(k_means, y=skrub.y(y), unsupervised=True)
    data_op_scores = e.skb.cross_validate()["test_score"]
    sklearn_scores = cross_validate(k_means, X, y)["test_score"]
    assert_allclose(sklearn_scores, data_op_scores)
    data_op_k_means = e.skb.make_learner()
    data_op_k_means.fit({"X": X})
    k_means.fit(X)
    assert (k_means.predict(X) == data_op_k_means.predict({"X": X})).all()
    assert_allclose(k_means.score(X, y), data_op_k_means.score({"X": X, "y": y}))
    with pytest.raises(KeyError):
        data_op_k_means.score({"X": X})


def test_no_apply_step():
    assert list(
        skrub.X().skb.cross_validate(
            {"X": np.ones((10, 2))}, cv=2, scoring=lambda e, X: 0
        )["test_score"]
    ) == [0, 0]


def test_multiclass():
    X, y = make_classification(n_classes=5, n_informative=10, random_state=0)
    data_op = skrub.X(X).skb.apply(
        RidgeClassifier(**skrub.choose_from([0.001, 0.1], name="alpha")),
        y=skrub.y(y),
    )
    data_op_scores = skrub.cross_validate(
        data_op.skb.make_grid_search(), data_op.skb.get_data()
    )["test_score"]
    sklearn_search = GridSearchCV(RidgeClassifier(), {"alpha": [0.001, 0.1]})
    sklearn_scores = cross_validate(sklearn_search, X, y)["test_score"]
    assert_allclose(sklearn_scores, data_op_scores)


def test_multimetric():
    X, y = make_classification(random_state=0)
    scoring = ["accuracy", "roc_auc"]
    data_op_search = (
        skrub.X(X)
        .skb.apply(
            RidgeClassifier(**skrub.choose_from([0.001, 0.1], name="alpha")),
            y=skrub.y(y),
        )
        .skb.make_grid_search(fitted=True, scoring=scoring, refit="roc_auc")
    )
    assert list(data_op_search.results_.columns) == [
        "alpha",
        "mean_test_accuracy",
        "mean_test_roc_auc",
    ]
    assert list(data_op_search.detailed_results_.columns) == [
        "alpha",
        "std_score_time",
        "mean_score_time",
        "std_fit_time",
        "mean_fit_time",
        "std_test_accuracy",
        "std_test_roc_auc",
        "mean_test_accuracy",
        "mean_test_roc_auc",
    ]

    sklearn_results = (
        GridSearchCV(
            RidgeClassifier(),
            {"alpha": [0.001, 0.1]},
            scoring=scoring,
            refit="roc_auc",
        )
        .fit(X, y)
        .cv_results_
    )
    for metric in scoring:
        col = f"mean_test_{metric}"
        assert np.allclose(sklearn_results[col], data_op_search.results_[col].values)


@pytest.mark.parametrize("scoring_format", ["list", "dict", "callable"])
def test_multimetric_randomized_search(randomized_search_backend, scoring_format):
    if scoring_format == "list":
        scoring = ["roc_auc", "accuracy"]
    elif scoring_format == "dict":
        scoring = {"roc_auc": "roc_auc", "accuracy": "accuracy"}
    else:
        assert scoring_format == "callable"

        def scoring(e, X, y):
            return {
                "roc_auc": roc_auc_score(y, e.decision_function(X)),
                "accuracy": accuracy_score(y, e.predict(X)),
            }

    X, y = make_classification(random_state=0)
    data_op_search = (
        skrub.X(X)
        .skb.apply(
            RidgeClassifier(**skrub.choose_float(0.1, 10.0, log=True, name="alpha")),
            y=skrub.y(y),
        )
        .skb.make_randomized_search(
            fitted=True,
            scoring=scoring,
            refit="roc_auc",
            backend=randomized_search_backend,
            cv=2,
            n_iter=2,
        )
    )
    assert list(data_op_search.results_.columns) == [
        "alpha",
        "mean_test_accuracy",
        "mean_test_roc_auc",
    ]


def test_scorer_returns_dict(randomized_search_backend):
    def scoring(estimator, X, y):
        acc = accuracy_score(y, estimator.predict(X))
        return {"neg_accuracy": -acc, "true_accuracy": acc}

    data_op = skrub.X().skb.apply(
        skrub.choose_from(
            (
                DummyClassifier(),
                RidgeClassifier(alpha=skrub.choose_float(0.01, 10.0, log=True)),
            )
        ),
        y=skrub.y(),
    )
    X, y = make_classification()
    data = {"X": X, "y": y}
    search = data_op.skb.make_randomized_search(
        n_iter=5,
        scoring=scoring,
        cv=2,
        refit="true_accuracy",
        backend=randomized_search_backend,
    ).fit(data)
    assert search.results_["mean_test_true_accuracy"].is_monotonic_decreasing
    assert search.best_score_ == search.results_["mean_test_true_accuracy"][0]


def test_failing_estimator(randomized_search_backend):
    class BadClassifier(DummyClassifier):
        def fit(self, X, y):
            raise RuntimeError("error from BadClassifier")

    data_op = skrub.X().skb.apply(
        skrub.choose_from(
            (
                RidgeClassifier(alpha=skrub.choose_float(0.1, 10.0, log=True)),
                BadClassifier(),
            )
        ),
        y=skrub.y(),
    )
    X, y = make_classification(random_state=0)
    data = {"X": X, "y": y}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FitFailedWarning)
        warnings.filterwarnings(
            "ignore", message="One or more of the test scores are non-finite"
        )
        search = data_op.skb.make_randomized_search(
            n_iter=5, cv=2, random_state=0, backend=randomized_search_backend
        ).fit(data)
    assert search.best_score_ > 0.6
    assert search.results_.shape[0] == 5
    assert search.results_["mean_test_score"].isna().any()
    # the search should pick the ridge classifier
    assert search.best_learner_.get_params()["data_op__1"] == 0
    # setting error_score="raise" to make sure the exception
    # from BadClassifier is raised and caught
    with pytest.raises(RuntimeError) as e:
        data_op.skb.make_randomized_search(
            n_iter=5,
            cv=2,
            random_state=0,
            backend=randomized_search_backend,
            error_score="raise",
        ).fit(data)
    assert "error from BadClassifier" in str(e.getrepr(style="native"))


def test_no_refit(data_op, data, randomized_search_backend):
    search = data_op.skb.make_randomized_search(
        random_state=0, cv=2, refit=False, backend=randomized_search_backend
    ).fit(data)
    try:
        learning_rate = search.best_params_["data_op__0"]
    except KeyError:
        learning_rate = search.best_params_["0:learning_rate"]
    assert 0.01 <= learning_rate <= 0.9
    assert search.results_.shape == (10, 2)
    with pytest.raises(
        AttributeError,
        match="This parameter search was initialized with `refit=False`",
    ):
        search.predict(data)


def test_multimetric_no_refit(data_op, data, randomized_search_backend):
    search = data_op.skb.make_randomized_search(
        random_state=0,
        cv=2,
        refit=False,
        scoring=["accuracy", "roc_auc"],
        backend=randomized_search_backend,
    ).fit(data)
    if randomized_search_backend != "optuna":
        assert not hasattr(search, "best_params_")
    assert search.results_.shape == (10, 3)


def test_when_last_step_is_not_apply(data_op, data, randomized_search_backend):
    new_data_op = skrub.choose_from(
        [
            data_op.skb.apply_func(lambda x: x),
            data_op.skb.apply_func(lambda x: x),
        ],
        name="model",
    ).as_data_op()
    search = new_data_op.skb.make_randomized_search(
        n_iter=3,
        random_state=0,
        backend=randomized_search_backend,
    ).fit(data)
    assert search.results_.shape == (3, 3)
    assert search.results_["mean_test_score"].iloc[0] == pytest.approx(0.89, abs=0.05)
    assert search.decision_function(data).shape == (100,)
    train_score = search.score(data)
    assert train_score == pytest.approx(0.96, abs=0.05)


@pytest.mark.parametrize("with_y", [False, True])
def test_train_test_split(with_y):
    n = skrub.var("n", 8)
    X = skrub.deferred(list)(skrub.deferred(range)(n)).skb.mark_as_X()
    y = skrub.deferred(list)(skrub.deferred(range)(n, 2 * n)).skb.mark_as_y()
    transformed = X[::-1]
    e = transformed + y if with_y else transformed
    split = e.skb.train_test_split(shuffle=False)
    if with_y:
        assert split == {
            "train": {
                "n": 8,
                "skrub.X": [0, 1, 2, 3, 4, 5],
                "skrub.y": [8, 9, 10, 11, 12, 13],
                "skrub.is_preview_data_env": True,
            },
            "test": {
                "n": 8,
                "skrub.X": [6, 7],
                "skrub.y": [14, 15],
                "skrub.is_preview_data_env": True,
            },
            "X": list(range(8)),
            "y": list(range(8, 16)),
            "X_train": [0, 1, 2, 3, 4, 5],
            "X_test": [6, 7],
            "y_train": [8, 9, 10, 11, 12, 13],
            "y_test": [14, 15],
        }
    else:
        assert split == {
            "train": {
                "n": 8,
                "skrub.X": [0, 1, 2, 3, 4, 5],
                "skrub.is_preview_data_env": True,
            },
            "test": {
                "n": 8,
                "skrub.X": [6, 7],
                "skrub.is_preview_data_env": True,
            },
            "X": list(range(8)),
            "X_train": [0, 1, 2, 3, 4, 5],
            "X_test": [6, 7],
        }
    split = e.skb.train_test_split({"n": 4}, shuffle=False)
    if with_y:
        assert split == {
            "train": {"n": 4, "skrub.X": [0, 1, 2], "skrub.y": [4, 5, 6]},
            "test": {"n": 4, "skrub.X": [3], "skrub.y": [7]},
            "X": list(range(4)),
            "y": list(range(4, 8)),
            "X_train": [0, 1, 2],
            "X_test": [3],
            "y_train": [4, 5, 6],
            "y_test": [7],
        }
        assert e.skb.eval(split["train"]) == [2, 1, 0, 4, 5, 6]
        assert e.skb.eval(split["test"]) == [3, 7]
        assert e.skb.eval() == [7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11, 12, 13, 14, 15]
    else:
        assert split == {
            "train": {"n": 4, "skrub.X": [0, 1, 2]},
            "test": {"n": 4, "skrub.X": [3]},
            "X": list(range(4)),
            "X_train": [0, 1, 2],
            "X_test": [3],
        }
        assert e.skb.eval(split["train"]) == [2, 1, 0]
        assert e.skb.eval(split["test"]) == [3]
        assert e.skb.eval() == [7, 6, 5, 4, 3, 2, 1, 0]


def test_train_test_split_X_y_aligned():
    """
    Assert that X & y are evaluated jointly in train-test-split, CV etc.
    """
    df = skrub.var(
        "df", pd.DataFrame({"a": list(range(1_000)), "b": list(range(1_000))})
    )
    shuffled = df.sample(frac=1)
    X = shuffled[["a"]].skb.mark_as_X()
    y = shuffled["b"].skb.mark_as_y()
    data_op = X.skb.apply(Ridge(), y=y)
    split = data_op.skb.train_test_split()
    assert (split["X_train"]["a"].to_numpy() == split["y_train"].to_numpy()).all()


@pytest.mark.parametrize("with_y", [False, True])
def test_train_test_split_split_index(with_y):
    """
    train_test_split using the mark_as_X() splitter allows selecting the split
    index.
    """
    X = np.arange(20)[:, None] * 10
    y = X[:, 0]

    data_op = skrub.var("X", X).skb.mark_as_X(cv=TimeSeriesSplit())
    if with_y:
        data_op = data_op.skb.apply(
            DummyRegressor(), y=skrub.var("y", y).skb.mark_as_y()
        )

    # by default we get the last split
    assert list(data_op.skb.train_test_split()["X_test"].ravel()) == [170, 180, 190]
    # we also get the row indices
    assert list(data_op.skb.train_test_split()["row_indices_test"]) == [17, 18, 19]

    # we can ask for a specific split.
    assert list(
        data_op.skb.train_test_split(split_index=0)["X_test"].ravel(),
    ) == [50, 60, 70]
    assert list(
        data_op.skb.train_test_split(split_index=1)["X_test"].ravel(),
    ) == [80, 90, 100]

    # we can still override the split function and pass the kwargs our
    # function expects.
    assert list(
        data_op.skb.train_test_split(
            split_func=train_test_split,
            test_size=5,
            shuffle=True,
            random_state=0,
        )["X_test"].ravel()
    ) == [180, 10, 190, 80, 100]


def test_train_test_split_bad_kwarg():
    """
    Check error message when an unrecognized kwarg is passed to
    skb.train_test_split() when using the mark_as_X splitter.
    """
    X = np.arange(20)[:, None]
    y = X[:, 0]

    pred = (
        skrub.var("X", X)
        .skb.mark_as_X(cv=TimeSeriesSplit())
        .skb.apply(DummyRegressor(), y=skrub.var("y", y).skb.mark_as_y())
    )
    with pytest.raises(
        ValueError,
        match=r"(?s).*using the splitter passed to \.skb.mark_as_X\(\)"
        r".*Got extra kwargs: \['random_state'\]",
    ):
        pred.skb.train_test_split(random_state=0)


def test_train_test_split_bad_split_index():
    """
    Check error message when a bad split_index is passed to
    skb.train_test_split() when using the mark_as_X splitter.
    """
    X = np.arange(20)[:, None]
    y = X[:, 0]

    pred = (
        skrub.var("X", X)
        .skb.mark_as_X(cv=TimeSeriesSplit())
        .skb.apply(DummyRegressor(), y=skrub.var("y", y).skb.mark_as_y())
    )
    with pytest.raises(TypeError, match="split_index should be an int"):
        pred.skb.train_test_split(split_index=None)
    with pytest.raises(
        IndexError,
        match="split_index 100 out of range.*TimeSeriesSplit.* with 5 splits",
    ):
        pred.skb.train_test_split(split_index=100)


def test_iter_cv_splits():
    X = skrub.X(np.arange(5) * 10)
    splits = X.skb.iter_cv_splits()
    s = next(splits)
    assert list(s["X_train"]) == list(s["train"]["skrub.X"]) == [10, 20, 30, 40]
    assert list(s["X_test"]) == list(s["test"]["skrub.X"]) == [0]
    assert list(s["row_indices_train"]) == [1, 2, 3, 4]
    assert list(s["row_indices_test"]) == [0]
    s = next(splits)
    assert list(s["X_train"]) == list(s["train"]["skrub.X"]) == [0, 20, 30, 40]
    assert list(s["X_test"]) == list(s["test"]["skrub.X"]) == [10]
    assert list(s["row_indices_train"]) == [0, 2, 3, 4]
    assert list(s["row_indices_test"]) == [1]

    X = skrub.X(np.arange(4) * 10)
    y = skrub.y(np.arange(4) * -10)
    splits = skrub.as_data_op((X, y)).skb.iter_cv_splits(cv=4)
    s = next(splits)
    assert list(s["X_train"]) == list(s["train"]["skrub.X"]) == [10, 20, 30]
    assert list(s["X_test"]) == list(s["test"]["skrub.X"]) == [0]
    assert list(s["y_train"]) == list(s["train"]["skrub.y"]) == [-10, -20, -30]
    assert list(s["y_test"]) == list(s["test"]["skrub.y"]) == [0]
    assert list(s["row_indices_train"]) == [1, 2, 3]
    assert list(s["row_indices_test"]) == [0]
    s = next(splits)
    assert list(s["X_train"]) == list(s["train"]["skrub.X"]) == [0, 20, 30]
    assert list(s["X_test"]) == list(s["test"]["skrub.X"]) == [10]
    assert list(s["y_train"]) == list(s["train"]["skrub.y"]) == [0, -20, -30]
    assert list(s["y_test"]) == list(s["test"]["skrub.y"]) == [-10]
    assert list(s["row_indices_train"]) == [0, 2, 3]
    assert list(s["row_indices_test"]) == [1]


def _make_grouped_data():
    return pd.DataFrame(
        {"x": np.arange(100), "g": np.arange(100) % 2, "y": np.arange(100)}
    )


def _to_list(s):
    return list(map(list, s))


def _train_idx(cv_results):
    return _to_list(cv_results["train_indices"])


def _test_idx(cv_results):
    return _to_list(cv_results["test_indices"])


def _unzip_splits(splits):
    train, test = zip(*splits)
    return _to_list(train), _to_list(test)


def test_mark_as_X_splitter():
    data_value = _make_grouped_data()

    data = skrub.var("df", data_value)
    groups = data["g"]
    targets = data["y"].skb.mark_as_y()
    features_with_groups = data[["x"]].skb.mark_as_X(
        cv=LeaveOneGroupOut(), split_kwargs={"groups": groups}
    )
    features_no_groups = data[["x"]].skb.mark_as_X()
    pred_with_groups = features_with_groups.skb.apply(DummyRegressor(), y=targets)
    pred_no_groups = features_no_groups.skb.apply(DummyRegressor(), y=targets)

    # Use the default splitter when nothing is specified
    cv_results = pred_no_groups.skb.cross_validate(return_indices=True)
    train, test = _unzip_splits(KFold().split(data_value))
    assert _train_idx(cv_results) == train
    assert _test_idx(cv_results) == test

    assert pred_no_groups.skb.make_grid_search(fitted=True).n_splits_ == 5

    split = pred_no_groups.skb.train_test_split()
    assert split["X_train"].shape[0] == 75
    assert split["X_test"].shape[0] == 25

    # Use the splitter passed to mark_as_X
    cv_results = pred_with_groups.skb.cross_validate(return_indices=True)
    train, test = _unzip_splits(
        LeaveOneGroupOut().split(data_value, groups=data_value["g"])
    )
    assert _train_idx(cv_results) == train
    assert _test_idx(cv_results) == test

    assert pred_with_groups.skb.make_grid_search(fitted=True).n_splits_ == 2

    split = pred_with_groups.skb.train_test_split()
    assert list(split["X_train"]["x"]) == train[-1]
    assert list(split["X_test"]["x"]) == test[-1]

    # Override with another splitter
    cv_results = pred_with_groups.skb.cross_validate(return_indices=True, cv=7)
    train, test = _unzip_splits(KFold(7).split(data_value))
    assert _train_idx(cv_results) == train
    assert _test_idx(cv_results) == test

    assert pred_with_groups.skb.make_grid_search(fitted=True, cv=7).n_splits_ == 7

    split = pred_with_groups.skb.train_test_split(
        split_func=train_test_split, test_size=30
    )
    assert split["X_train"].shape[0] == 70
    assert split["X_test"].shape[0] == 30

    # Check for unsupervised estimator (train/test split without y)

    split = features_with_groups.skb.train_test_split()
    assert split["X_train"].shape[0] == 50

    split = features_no_groups.skb.train_test_split()
    assert split["X_train"].shape[0] == 75


def test_iter_learners():
    e = skrub.choose_from([1, 2, 3], name="c").as_data_op()
    assert [p.describe_params() for p in e.skb.iter_learners_grid()] == [
        {"c": 1},
        {"c": 2},
        {"c": 3},
    ]

    e = skrub.choose_int(0, 1000, name="c").as_data_op()
    assert [
        p.describe_params() for p in e.skb.iter_learners_randomized(3, random_state=0)
    ] == [{"c": 549}, {"c": 715}, {"c": 603}]


def test_optuna_storage(tmp_path, data_op, data, n_jobs):
    # cannot use optuna search without optuna installed
    pytest.importorskip("optuna")

    # providing explicit storage: sqlite db
    storage = f"sqlite:///{tmp_path / 'search_data.sqlite'}"
    search = data_op.skb.make_randomized_search(
        n_iter=2,
        cv=2,
        backend="optuna",
        storage=storage,
        study_name="classif_search",
        n_jobs=n_jobs,
    )
    search.fit(data)
    assert len(search.study_.trials) == 2
    search.fit(data)
    assert len(search.study_.trials) == 4

    # providing explicit storage: journal
    storage = f"journal:///{tmp_path / 'search_data.journal'}"
    search = data_op.skb.make_randomized_search(
        n_iter=2,
        cv=2,
        backend="optuna",
        storage=storage,
        study_name="classif_search",
        n_jobs=n_jobs,
    )
    search.fit(data)
    assert len(search.study_.trials) == 2
    search.fit(data)
    assert len(search.study_.trials) == 4

    # default storage: check study is moved to in-memory storage
    storage = None
    search = data_op.skb.make_randomized_search(
        n_iter=2,
        cv=2,
        backend="optuna",
        storage=storage,
        study_name="classif_search",
        n_jobs=n_jobs,
    )
    search.fit(data)
    # If we didn't move the study to in-memory storage, we would get a
    # FileNotFound error for the temp file created for optimization.
    assert len(search.study_.trials) == 2
    assert len(pickle.loads(pickle.dumps(search)).study_.trials) == 2

    # bad storage: actual storage objects or other types are not accepted, only
    # strings
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend

    with pytest.raises(TypeError, match="storage should be a database URL or None"):
        storage = JournalStorage(
            JournalFileBackend(file_path=str(tmp_path / "search_data_1.journal"))
        )
        search = data_op.skb.make_randomized_search(
            n_iter=2,
            cv=2,
            backend="optuna",
            storage=storage,
            study_name="classif_search",
        )
        search.fit(data)


def test_optuna_storage_with_incomplete_trial(tmp_path):
    # non-regression test: loading a persisted study with an interrupted
    # (RUNNING) trial used to raise KeyError: 'cv_results'.
    optuna = pytest.importorskip("optuna")
    data_op, data = get_data_op_and_data("simple")
    storage = f"sqlite:///{tmp_path / 'search_data.sqlite'}"
    kwargs = dict(
        n_iter=1, cv=2, backend="optuna", storage=storage, study_name="search"
    )
    search = data_op.skb.make_randomized_search(**kwargs).fit(data)
    assert len(search.study_.trials) == 1
    assert len(search.cv_results_["params"]) == 1
    study = optuna.load_study(study_name="search", storage=storage)
    study.add_trial(
        optuna.trial.create_trial(state=optuna.trial.TrialState.RUNNING, params={})
    )
    search = data_op.skb.make_randomized_search(**kwargs).fit(data)
    assert len(search.study_.trials) == 3
    assert len(search.cv_results_["params"]) == 2


@pytest.mark.parametrize("sampler_class", ("RandomSampler", "TPESampler"))
def test_optuna_sampler(sampler_class):
    pytest.importorskip("optuna")
    from optuna import samplers

    data_op, data = get_data_op_and_data("simple")
    sampler = getattr(samplers, sampler_class)()
    search = data_op.skb.make_randomized_search(
        n_iter=2,
        cv=2,
        n_jobs=2,
        backend="optuna",
        sampler=sampler,
    )
    search.fit(data)
    assert search.study_.sampler is sampler
    assert len(search.study_.trials) == 2


def test_optuna_timeout():
    pytest.importorskip("optuna")

    data_op, data = get_data_op_and_data("simple")
    search = data_op.skb.make_randomized_search(
        n_iter=100,
        cv=5,
        n_jobs=1,
        backend="optuna",
        timeout=0.01,
    )
    search.fit(data)
    assert len(search.study_.trials) < 50


def test_bad_search_backend():
    with pytest.raises(ValueError, match="backend must be 'sklearn' or 'optuna'"):
        skrub.X().skb.make_randomized_search(backend="bad")


@pytest.mark.parametrize("param", ["storage", "study_name", "sampler", "timeout"])
def test_optuna_params_for_sklearn_backend(param):
    with pytest.raises(
        TypeError,
        match="(?s).*were provided with backend='sklearn'"
        f".*only with backend='optuna'.*{param}",
    ):
        skrub.X().skb.make_randomized_search(backend="sklearn", **{param: 0})


#
# caching
#


@skrub.deferred
def _count_passthrough(value, counter, name):
    counter["count"] = counter.get("count", 0) + 1
    return value


@skrub.deferred
def _load_data():
    X, y = make_classification(random_state=0)
    return {"features": X, "target": y}


def test_caching(randomized_search_backend):
    data = _load_data()
    data = _count_passthrough(data, skrub.var("load_counter"), "load")
    X = data["features"].skb.mark_as_X()
    y = data["target"].skb.mark_as_y()
    X = X.skb.apply(StandardScaler())
    X = _count_passthrough(X, skrub.var("scale_counter"), "scale")
    X = (
        X + X + X
    )  # without caching the _count_passthrough above would be computed 3 times per run
    pred = X.skb.apply(
        RidgeClassifier(**skrub.choose_float(0.1, 1.0, name="alpha")), y=y
    )
    cv, search_iter, search_cv = 4, 3, 2
    search = pred.skb.make_randomized_search(
        n_iter=search_iter, cv=search_cv, backend=randomized_search_backend
    )
    data = {"load_counter": {}, "scale_counter": {}}
    skrub.cross_validate(search, data, cv=cv)
    assert data["load_counter"]["count"] == 1
    assert data["scale_counter"]["count"] == (
        # for each train-test split in outer loop
        cv
        * (
            # outer loop test
            1
            + (
                # refit best model
                1
                # for each hyper parameter
                + search_cv
                * (
                    # for each train-test split in inner loop
                    search_iter
                    * (
                        # train
                        1
                        # test
                        + 1
                    )
                )
            )
        )
    )


@pytest.mark.parametrize(
    "e",
    [
        skrub.var("a").skb.apply_func(lambda x, f: x * f(), lambda: 2),
        skrub.as_data_op(lambda x: x * 2)(skrub.var("a")),
        (skrub.as_data_op([]) + [lambda x: x * 2])[0](skrub.var("a")),
    ],
)
def test_pickling(e):
    learner = pickle.loads(pickle.dumps(e.skb.make_learner()))
    assert learner.fit_transform({"a": 10}) == 20


#
# misc utils from the _estimator module
#


def test_shared_dict():
    d = _SharedDict({"a": 0})
    assert clone(d, safe=False) is d
    assert copy.deepcopy(d) is d


#
# reporting & plotting
#


def test_plot_results(randomized_search_backend):
    pytest.importorskip("plotly")
    data_op, data = get_data_op_and_data("simple")
    search = data_op.skb.make_randomized_search(
        n_iter=2, cv=2, random_state=0, backend=randomized_search_backend
    )
    with pytest.raises(NotFittedError):
        search.plot_results()
    search.fit(data)
    with pytest.raises(ValueError, match="No results to plot"):
        search.plot_results(min_score=2.0)
    for min_score in [None, 0.1]:
        try:
            import plotly  # noqa: F401

            plotly_installed = True
        except ImportError:
            plotly_installed = False
        fig = search.plot_results(min_score=min_score)
        assert (fig is None) == (not plotly_installed)


def test_report(tmp_path):
    data_op, data = get_data_op_and_data("simple")
    pipe = data_op.skb.make_learner()
    with pytest.raises(NotFittedError):
        pipe.report(mode="score", environment=data)
    fit_report = pipe.report(
        mode="fit",
        environment=data,
        output_dir=tmp_path / "report",
        overwrite=True,
        open=False,
    )
    assert fit_report["result"] is pipe
    assert fit_report["error"] is None
    assert fit_report["report_path"].is_relative_to(tmp_path)
    score_report = pipe.report(
        mode="score",
        environment=data,
        output_dir=tmp_path / "report",
        overwrite=True,
        open=False,
    )
    assert score_report["result"] == pytest.approx(0.94, abs=0.1)
    assert score_report["error"] is None
    assert score_report["report_path"].is_relative_to(tmp_path)

    # get a fresh unfitted learner
    pipe = data_op.skb.make_learner()

    no_eval_report = pipe.report(
        eval=False, open=False, output_dir=tmp_path / "report", overwrite=True
    )
    assert not pipe.__sklearn_is_fitted__()
    assert no_eval_report["result"] is None
    assert no_eval_report["error"] is None
    assert no_eval_report["report_path"].is_relative_to(tmp_path)


def test_report_eval_argument_errors():
    learner = get_data_op_and_data("simple")[0].skb.make_learner()
    with pytest.raises(TypeError, match="environment must be None"):
        learner.report(environment={}, eval=False, open=False)
    with pytest.raises(TypeError, match="mode must be None"):
        learner.report(mode="fit", eval=False, open=False)
    with pytest.raises(TypeError, match="environment cannot be None"):
        learner.report(open=False)
    with pytest.raises(TypeError, match="mode cannot be None"):
        learner.report(environment={}, open=False)


#
# methods & attributes of the learners
#


def test_get_params():
    e = (skrub.X() + skrub.choose_from([100, 200], name="a")).skb.apply(
        skrub.choose_from(
            {
                "dummy": DummyClassifier(),
                "ridge": RidgeClassifier(
                    **skrub.choose_float(0.01, 1.0, log=True, name="alpha"),
                    **skrub.choose_bool(name="fit_intercept"),
                ),
            },
            name="classifier",
        ),
        y=skrub.y(),
    )
    learner = e.skb.make_learner()
    params = {
        "data_op",
        "data_op__0",
        "data_op__1",
        "data_op__2",
        "data_op__3",
    }
    assert learner.get_params(deep=True).keys() == params
    assert learner.get_params(deep=False).keys() == {"data_op"}


def test_set_data_op_in_params():
    e1 = skrub.var("a") + skrub.var("b")
    e2 = skrub.var("a") - skrub.var("b")
    learner = e1.skb.make_learner()
    data = {"a": 10, "b": 20}
    assert learner.fit_transform(data) == 30
    learner.set_params(data_op=e2)
    assert learner.fit_transform(data) == -10


def test_get_set_named_params():
    a = skrub.as_data_op("")
    b = skrub.choose_from(["A", "B", "C"], name="b")
    c = skrub.choose_from(["U", "V", "W"])
    d = a + b + "_" + c
    learner = d.skb.make_learner()
    assert learner.fit_transform({}) == "A_U"
    assert learner.get_named_params() == {"b": None}
    learner.set_named_params(b=1)
    assert learner.fit_transform({}) == "B_U"
    assert learner.get_named_params() == {"b": 1}


def test_set_named_params_value_or_index():
    a = skrub.as_data_op(
        [
            skrub.choose_from(["A", "B", "C"], name="b"),
            skrub.choose_bool(name="c"),
            skrub.choose_int(100, 110, name="d"),
        ]
    )
    learner = a.skb.make_learner()
    assert learner.get_named_params() == {"b": None, "c": None, "d": None}
    assert learner.describe_params() == {"b": "A", "c": True, "d": 105}
    learner.set_named_params(b=1, c=1, d=107)
    assert learner.get_named_params() == {"b": 1, "c": 1, "d": 107}
    assert learner.describe_params() == {"b": "B", "c": False, "d": 107}
    with pytest.raises(TypeError, match="must be a positional index.*'C'.*name='b'"):
        learner.set_named_params(b="C")
    with pytest.raises(TypeError, match="must be a positional index.*True.*name='c'"):
        learner.set_named_params(c=True)
    with pytest.raises(
        IndexError, match="must be a positional index.*out of range.*3 outcomes"
    ):
        learner.set_named_params(b=7)


def test_find_fitted_estimator():
    scaler = (
        (skrub.X() * 1.0)
        .skb.set_name("mul")
        .skb.apply(StandardScaler())
        .skb.set_name("scaler")
    )

    learner = (
        scaler.skb.apply(LogisticRegression(), y=skrub.y())
        .skb.set_name("predictor")
        .skb.make_learner()
    )
    with pytest.raises(ValueError, match="'xyz'"):
        learner.find_fitted_estimator("xyz")
    with pytest.raises(TypeError, match="Node <Var 'X'> does not represent"):
        learner.find_fitted_estimator("X")
    with pytest.raises(
        ValueError, match="Node <scaler | Apply StandardScaler> has not been fitted"
    ):
        learner.find_fitted_estimator("scaler")
    data = _simple_data()
    learner.fit(data)
    assert isinstance(learner.find_fitted_estimator("scaler"), StandardScaler)
    assert isinstance(learner.find_fitted_estimator(scaler.skb.id), StandardScaler)
    assert isinstance(learner.find_fitted_estimator("predictor"), LogisticRegression)


@pytest.mark.parametrize("wrap_in_choice", [False, True])
def test_truncated_after(wrap_in_choice):
    scaled = skrub.X().skb.apply(MinMaxScaler())
    if wrap_in_choice:
        scaled = skrub.as_data_op(skrub.choose_from([scaled], name="scaling"))
    else:
        scaled = scaled.skb.set_name("scaling")
    learner = scaled.skb.apply(LogisticRegression(), y=skrub.y()).skb.make_learner()
    X = np.array([10.0, 5.0, 0.0])[:, None]
    y = np.array([1, 0, 1])
    learner.fit({"X": X, "y": y})
    sub_learner = learner.truncated_after("scaling")
    assert isinstance(sub_learner.data_op, skrub.DataOp)
    assert np.allclose(
        sub_learner.transform({"X": X}), np.array([1.0, 0.5, 0.0])[:, None]
    )
    X = np.array([100.0, 50.0, -10.0])[:, None]
    assert np.allclose(
        sub_learner.transform({"X": X}), np.array([10.0, 5.0, -1.0])[:, None]
    )
    with pytest.raises(ValueError, match="'xyz'"):
        learner.truncated_after("xyz")


#
# methods of private types for compatibility with GridSearchCV, cross_validate etc.
#


# In old scikit-learn versions it uses attributes like _estimator_type, in
# recent versions the __sklearn_tags__


@pytest.mark.parametrize(
    "estimator_type, expected",
    [
        (LogisticRegression, "classifier"),
        (DummyClassifier, "classifier"),
        (Ridge, "regressor"),
        (DummyRegressor, "regressor"),
        (SelectKBest, "transformer"),
        (SelectKBest, "transformer"),
    ],
)
@pytest.mark.parametrize("bury_apply", [False, True])
def test_estimator_type(
    estimator_type, expected, bury_apply, randomized_search_backend
):
    estimator = estimator_type()
    e = skrub.X().skb.apply(
        skrub.choose_from([estimator, estimator], name="_"), y=skrub.y()
    )
    if bury_apply:
        # add some choosing steps after the estimator so the root node is not
        # an Apply node
        e = (
            skrub.choose_from(["a", "b"], name="model")
            .match({"a": e, "b": e})
            .as_data_op()
        )
    for pipe in [
        e.skb.make_learner(),
        e.skb.make_grid_search(),
        e.skb.make_randomized_search(n_iter=2, backend=randomized_search_backend),
    ]:
        Xy_pipe = pipe.__skrub_to_Xy_pipeline__({})
        if hasattr(estimator, "_estimator_type"):
            assert Xy_pipe._estimator_type == expected
        if hasattr(estimator_type, "__sklearn_tags__"):
            # scikit-learn >= 1.6
            assert Xy_pipe.__sklearn_tags__() == estimator.__sklearn_tags__()
        else:
            assert not hasattr(Xy_pipe, "__sklearn_tags__")


def test_estimator_type_no_apply(randomized_search_backend):
    e = skrub.X()
    for pipe in [
        e.skb.make_learner(),
        e.skb.make_grid_search(),
        e.skb.make_randomized_search(n_iter=2, backend=randomized_search_backend),
    ]:
        Xy_pipe = pipe.__skrub_to_Xy_pipeline__({})
        assert Xy_pipe._estimator_type == "transformer"
        if hasattr(BaseEstimator, "__sklearn_tags__"):
            # scikit-learn >= 1.6
            assert Xy_pipe.__sklearn_tags__().transformer_tags is not None
            assert Xy_pipe.__sklearn_tags__().classifier_tags is None
        else:
            assert not hasattr(Xy_pipe, "__sklearn_tags__")


@pytest.mark.parametrize("bury_apply", [False, True])
def test_classes(bury_apply, randomized_search_backend):
    data_op, data = get_data_op_and_data("simple")
    if bury_apply:
        data_op = (
            skrub.choose_from(
                {"a": data_op.skb.apply_func(lambda x: x), "b": data_op},
                name="model",
            )
            .as_data_op()
            .skb.apply_func(lambda x: x)
        )
    logreg = LogisticRegression().fit(data["X"], data["y"])
    for pipe in [
        data_op.skb.make_learner(),
        data_op.skb.make_grid_search(),
        data_op.skb.make_randomized_search(n_iter=2, backend=randomized_search_backend),
    ]:
        Xy_pipe = pipe.__skrub_to_Xy_pipeline__({})
        assert not hasattr(Xy_pipe, "classes_")
        Xy_pipe.fit(data["X"], data["y"])
        assert (Xy_pipe.classes_ == logreg.classes_).all()


def test_classes_no_apply(randomized_search_backend):
    data_op = skrub.X() + skrub.choose_from([0.0, 1.0], name="_")
    for pipe in [
        data_op.skb.make_learner(),
        data_op.skb.make_grid_search(scoring=lambda e, X: 0),
        data_op.skb.make_randomized_search(
            n_iter=2, scoring=lambda e, X: 0, backend=randomized_search_backend
        ),
    ]:
        Xy_pipe = pipe.__skrub_to_Xy_pipeline__({})
        assert not hasattr(Xy_pipe, "classes_")
        Xy_pipe.fit(np.ones((10, 2)))
        assert not hasattr(Xy_pipe, "classes_")


@pytest.mark.parametrize("bury_apply", [False, True])
def test_support_modes(bury_apply):
    _, data = get_data_op_and_data("simple")
    choice = skrub.choose_from(["dummy", "logistic"], name="c")
    classif = choice.match(
        {"dummy": DummyClassifier(), "logistic": LogisticRegression()}
    )
    e = skrub.X().skb.apply(classif, y=skrub.y())
    if bury_apply:
        e = skrub.as_data_op({"a": e})["a"]
    learner = e.skb.make_learner()

    # as in grid-search, before fitting the learner's capabilities are read
    # from the default learner and after fitting from the fitted learner
    assert hasattr(learner, "predict")
    assert hasattr(learner, "predict_proba")
    assert not hasattr(learner, "decision_function")
    learner.fit(data | {"c": "logistic"})
    assert hasattr(learner, "decision_function")
    assert learner.decision_function(data).shape == data["y"].shape


def test_support_modes_no_apply():
    learner = skrub.X().skb.make_learner()
    for a in ["predict", "predict_proba", "score", "decision_function"]:
        assert not hasattr(learner, a)
    for a in ["fit", "transform", "fit_transform"]:
        assert hasattr(learner, a)


def test_random_search_no_vars():
    # non-regression test for #1600

    @skrub.deferred
    def load_data():
        X, y = make_classification(n_samples=10)
        return {"X": X, "y": y}

    data = load_data()
    X = data["X"].skb.mark_as_X()
    y = data["y"].skb.mark_as_y()
    pred = X.skb.apply(DummyClassifier(), y=y)
    search = pred.skb.make_grid_search(scoring="roc_auc").fit({})
    assert search.results_.shape[0] == 1


def test_learner_docstring():
    data_op, data = get_data_op_and_data("simple")
    split = data_op.skb.train_test_split(data)
    learner = data_op.skb.make_learner().fit(split["train"])
    link = learner._get_doc_link()
    assert link == (
        "https://skrub-data.org/stable/reference/generated/skrub.SkrubLearner.html"
    )
