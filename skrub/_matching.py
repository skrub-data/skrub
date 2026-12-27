import numpy as np
from scipy import sparse
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state

from ._base import SkrubBaseEstimator


class Matching(SkrubBaseEstimator):
    """Base class for fuzzy-join matching & distance rescaling.

    This class is a helper for the ``Joiner`` and ``fuzzy_join``. It is
    provided with the main and auxiliary tables to join. It computes for each
    row in the main table its nearest neighbor in the auxiliary table. It also
    computes a reference distance, by which distances between a row and its
    nearest match are rescaled. This base class does not apply any rescaling:
    the reference distance is 1.0. Subclasses can override
    ``_get_reference_distances`` to modify the rescaling behavior.

    Parameters
    ----------
    metric : str, default='euclidean'
        The distance metric to use for nearest neighbor search.
        See :class:`~sklearn.neighbors.NearestNeighbors` for all available metrics.
    """

    def __init__(self, metric="euclidean"):
        self.metric = metric

    def fit(self, aux):
        if sparse.issparse(aux):
            aux = sparse.csr_array(aux)
        self.aux_ = aux
        self.neighbors_ = NearestNeighbors(n_neighbors=1, metric=self.metric).fit(aux)
        return self

    def match(self, main, max_dist):
        distances, indices = self.neighbors_.kneighbors(main, return_distance=True)
        distances, indices = distances.ravel(), indices.ravel()
        reference_distances = self._get_reference_distances(main, indices)
        rescaled_distances = self._rescale_distances(distances, reference_distances)
        return {
            "index": indices,
            "distance": distances,
            "rescaled_distance": rescaled_distances,
            "match_accepted": rescaled_distances <= max_dist,
        }

    def _get_reference_distances(self, main, indices):
        # Here we do no rescaling so the parameters are there because
        # subclasses overriding this function might need them but we do not use
        # them.
        del main, indices
        return 1.0

    def _rescale_distances(self, distances, reference_distances):
        # The reference distance can be a scalar, shared by all the rows.
        reference_distances = np.broadcast_to(reference_distances, distances.shape)
        ref_is_zero = reference_distances == 0.0
        rescaled_distances = np.zeros_like(distances)
        rescaled_distances[~ref_is_zero] = (
            distances[~ref_is_zero] / reference_distances[~ref_is_zero]
        )
        rescaled_distances[ref_is_zero] = np.inf
        rescaled_distances[distances == 0] = 0.0
        return rescaled_distances


def _sample_pairs(n_items, n_pairs, random_state):
    assert n_items > 1
    assert n_pairs > 0
    parts = []
    n_found = 0
    while n_found < n_pairs:
        new_part = random_state.randint(n_items, size=(n_pairs, 2))
        new_part = new_part[new_part[:, 0] != new_part[:, 1]]
        parts.append(new_part)
        n_found += new_part.shape[0]
    return np.concatenate(parts, axis=0)[:n_pairs]


class RandomPairs(Matching):
    """Fuzzy joining with rescaling by 1st quartile distance of random auxiliary rows.

    Pairs of (different) rows are sampled randomly from the auxiliary table,
    and the distance that separates each pair is computed. The reference
    distance is a percentile (by default 25%) of the resulting distances.

    Parameters
    ----------
    percentile : float, default=25.0
        Percentile to use for reference distance.
    n_sampled_pairs : int, default=500
        Number of random pairs to sample.
    random_state : int or RandomState, default=0
        Random state for sampling.
    metric : str, default='euclidean'
        The distance metric to use. See Matching class.
    """

    def __init__(
        self,
        percentile=25.0,
        n_sampled_pairs=500,
        random_state=0,
        metric="euclidean",
    ):
        super().__init__(metric=metric)
        self.percentile = percentile
        self.n_sampled_pairs = n_sampled_pairs
        self.random_state = random_state

    def fit(self, aux):
        super().fit(aux)
        self._check_inputs()
        n_rows = self.aux_.shape[0]
        pairs = _sample_pairs(n_rows, self.n_sampled_pairs, self.random_state_)
        # Use the metric of the nearest neighbor search, so that the reference
        # distance and the match distances are on the same scale.
        # effective_metric_ is "euclidean" for the default "minkowski".
        metric = self.neighbors_.effective_metric_
        if metric in ["euclidean", "l2", "p"]:
            # pairwise_distances is not exact for the euclidean distance: identical
            # dense rows can be given a small non-zero distance.
            diff = self.aux_[pairs[:, 0]] - self.aux_[pairs[:, 1]]
            if sparse.issparse(self.aux_):
                distances = sparse.linalg.norm(diff, axis=1)
            else:
                distances = np.linalg.norm(diff, axis=1)
        else:
            # These names are known to NearestNeighbors but not to
            # pairwise_distances; each pair of names is the same distance.
            metric = {
                "infinity": "chebyshev",
                "sokalmichener": "rogerstanimoto",
            }.get(metric, metric)
            # Computed in blocks: one call per pair is slow, a single call would
            # build an n_pairs x n_pairs matrix.
            distances = np.concatenate(
                [
                    np.diag(
                        pairwise_distances(
                            self.aux_[block[:, 0]],
                            self.aux_[block[:, 1]],
                            metric=metric,
                        )
                    )
                    for block in np.array_split(pairs, 10)
                    if len(block)
                ]
            )
        # Some distances are undefined for some rows (e.g. "dice" between two
        # all-zero rows); ignore those pairs, and do not rescale if none is left.
        distances = distances[~np.isnan(distances)]
        self.ref_dist_ = (
            np.percentile(distances, self.percentile) if len(distances) else 1.0
        )
        return self

    def _get_reference_distances(self, main, indices):
        # Only the self.aux_ table is needed for this distance; the parameters
        # are there for compatibility and unused.
        del main, indices
        return self.ref_dist_

    def _check_inputs(self):
        if self.n_sampled_pairs <= 0:
            raise ValueError("n_sampled_pairs must be a positive integer")
        n_rows = self.aux_.shape[0]
        if n_rows <= 1:
            raise ValueError(
                "Cannot estimate the distribution of distances between rows  of a"
                f" table with only {n_rows} rows"
            )
        self.random_state_ = check_random_state(self.random_state)


class SelfJoinNeighbor(Matching):
    """Fuzzy joining rescaling by nearest neighbor to the aux row within the aux table.

    For each match, we take the auxiliary table row (the target of the match)
    and compute its nearest neighbor (excluding itself) within its own table
    (the auxiliary table). This is the reference distance (note that unlike
    some other rescaling strategies the reference distance differs for each
    pair of matching rows).

    Instead of the nearest neighbor, another (more distant neighbor) can be
    chosen by setting ``reference_neighbor``.

    Parameters
    ----------
    reference_neighbor : int, default=1
        Which neighbor to use as reference (1 = nearest, 2 = second nearest, etc.)
    metric : str, default='euclidean'
        The distance metric to use. See Matching class.
    """

    def __init__(self, reference_neighbor=1, metric="euclidean"):
        super().__init__(metric=metric)
        self.reference_neighbor = reference_neighbor

    def _get_reference_distances(self, main, indices):
        # these parameters are there for compatibility with other distances but
        # are unused here
        del main
        reference_distances, _ = self.neighbors_.kneighbors(
            self.aux_[indices],
            return_distance=True,
            n_neighbors=self.reference_neighbor + 1,
        )
        reference_distances = reference_distances[:, -1]
        return reference_distances


class OtherNeighbor(Matching):
    """Fuzzy joining rescaling by nearest neighbor to the main row within the aux table.

    For each match, we rescale by the distance of the main (query) row to its
    _second_ nearest neighbor in the auxiliary table (the first being the
    actual match candidate). Note that unlike some other rescaling strategies
    the reference distance differs for each pair of matching rows

    Instead of the nearest neighbor, another (more distant neighbor) can be
    chosen by setting ``reference_neighbor``.

    Parameters
    ----------
    reference_neighbor : int, default=1
        Which neighbor to use as reference (1 = nearest, 2 = second nearest, etc.)
    metric : str, default='euclidean'
        The distance metric to use. See Matching class.
    """

    def __init__(self, reference_neighbor=1, metric="euclidean"):
        super().__init__(metric=metric)
        self.reference_neighbor = reference_neighbor

    def _get_reference_distances(self, main, indices):
        # these parameters are there for compatibility with other distances but
        # are unused here
        del indices
        reference_distances, _ = self.neighbors_.kneighbors(
            main, return_distance=True, n_neighbors=self.reference_neighbor + 1
        )
        reference_distances = reference_distances[:, -1]
        return reference_distances
