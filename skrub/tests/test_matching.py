import numpy as np
import pytest
from scipy import sparse

from skrub import _matching


@pytest.mark.parametrize(
    "strategy,expected",
    [
        (_matching.Matching, 2.0),
        (_matching.OtherNeighbor, 0.5),
        (_matching.SelfJoinNeighbor, 1.0),
        (_matching.RandomPairs, 1.0),
    ],
)
def test_matching_rescaled_distance(strategy, expected):
    main = np.asarray([[0.0]])
    aux = np.asarray([2.0, 4.0])[:, None]
    match_result = strategy().fit(aux).match(main, np.inf)
    assert match_result["rescaled_distance"][0] == expected


def test_percentile_bad_params():
    with pytest.raises(ValueError, match="must be a positive integer"):
        _matching.RandomPairs(n_sampled_pairs=0).fit(np.zeros((3, 1)))
    with pytest.raises(ValueError, match="with only 1 rows"):
        _matching.RandomPairs().fit(np.zeros((1, 1)))


@pytest.mark.parametrize(
    "metric, expected", [("euclidean", 5.0), ("manhattan", 7.0), ("minkowski", 5.0)]
)
@pytest.mark.parametrize("to_input", [np.asarray, sparse.csr_matrix])
def test_random_pairs_reference_distance_uses_metric(to_input, metric, expected):
    aux = to_input([[0.0, 0.0], [3.0, 4.0]])
    matching = _matching.RandomPairs(metric=metric).fit(aux)
    assert matching.ref_dist_ == expected


@pytest.mark.parametrize("metric, expected", [("p", 5.0), ("infinity", 4.0)])
def test_random_pairs_nearest_neighbors_metric_names(metric, expected):
    # Names accepted by NearestNeighbors but not by pairwise_distances
    aux = np.asarray([[0.0, 0.0], [3.0, 4.0]])
    matching = _matching.RandomPairs(metric=metric).fit(aux)
    assert matching.ref_dist_ == expected


def test_random_pairs_reference_distance_is_computed_in_blocks(monkeypatch):
    calls = []
    original = _matching.pairwise_distances

    def counting_pairwise_distances(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_matching, "pairwise_distances", counting_pairwise_distances)
    aux = np.random.RandomState(0).normal(size=(30, 3))
    _matching.RandomPairs(n_sampled_pairs=500, metric="manhattan").fit(aux)
    assert 0 < len(calls) <= 10


@pytest.mark.parametrize("metric", ["euclidean", "l2", "minkowski", "p"])
def test_random_pairs_identical_rows_are_at_distance_zero(metric):
    row = np.random.RandomState(0).normal(size=50)
    matching = _matching.RandomPairs(metric=metric).fit(np.tile(row, (3, 1)))
    assert matching.ref_dist_ == 0.0


@pytest.mark.parametrize("metric", ["euclidean", "manhattan", "jaccard"])
def test_random_pairs_zero_reference_distance(metric):
    # All the rows of aux are identical, so the reference distance is 0
    aux = np.ones((3, 2))
    matching = _matching.RandomPairs(metric=metric).fit(aux)
    result = matching.match(np.asarray([[1.0, 1.0], [0.0, 0.0]]), max_dist=1.0)
    assert matching.ref_dist_ == 0.0
    assert result["rescaled_distance"].tolist() == [0.0, np.inf]


@pytest.mark.parametrize("metric", ["sokalmichener", "rogerstanimoto"])
def test_random_pairs_sokalmichener(metric):
    aux = np.asarray([[1.0, 1.0], [1.0, 0.0]])
    matching = _matching.RandomPairs(metric=metric).fit(aux)
    assert matching.ref_dist_ == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "aux, expected",
    [
        # The distance between the two all-zero rows is undefined
        ([[0.0, 0.0], [0.0, 0.0], [1.0, 1.0]], 1.0),
        # All distances are undefined: no rescaling
        ([[0.0, 0.0], [0.0, 0.0]], 1.0),
    ],
)
def test_random_pairs_undefined_distances_are_ignored(aux, expected):
    matching = _matching.RandomPairs(metric="dice").fit(np.asarray(aux))
    assert matching.ref_dist_ == expected
