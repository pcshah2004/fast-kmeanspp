"""
Scikit-learn compatible wrapper for fast-kmeanspp algorithms.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.utils.validation import check_array, check_is_fitted
from sklearn.utils import check_random_state

from fast_kmeanspp._fast_kmeanspp import (
    Dataset,
    create_seeding,
    LloydRefinement,
)


def available_algorithms():
    """
    Return list of available initialization algorithms.
    """
    return ["k-means++", "kmeans++"]


class KMeans(BaseEstimator, ClusterMixin):
    """
    K-Means clustering with fast initialization algorithms.

    This class provides a scikit-learn compatible interface to the fast-kmeanspp
    library, which implements state-of-the-art k-means initialization methods.

    Parameters
    ----------
    n_clusters : int, default=8
        The number of clusters to form.

    init : str, default='k-means++'
        Method for initialization:
        - 'k-means++': Standard k-means++ (Arthur & Vassilvitskii 2007)
        More algorithms will be added soon.

    max_iter : int, default=300
        Maximum number of iterations of Lloyd's algorithm.

    tol : float, default=1e-4
        Relative tolerance for convergence.

    random_state : int or None, default=None
        Random seed for reproducibility.

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Coordinates of cluster centers.

    labels_ : ndarray of shape (n_samples,)
        Labels of each point.

    inertia_ : float
        Sum of squared distances to nearest cluster center.

    n_iter_ : int
        Number of Lloyd iterations performed.

    initialization_time_ : float
        Time spent on initialization (seconds).

    refinement_time_ : float
        Time spent on Lloyd iterations (seconds).

    Examples
    --------
    >>> from fast_kmeanspp import KMeans
    >>> import numpy as np
    >>> X = np.random.randn(100, 10)
    >>> kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
    >>> kmeans.fit(X)
    >>> labels = kmeans.predict(X)
    """

    def __init__(
        self,
        n_clusters=8,
        init="k-means++",
        max_iter=300,
        tol=1e-4,
        random_state=None,
    ):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def fit(self, X, y=None):
        """
        Compute k-means clustering.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.

        y : Ignored
            Not used, present for scikit-learn compatibility.

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X = check_array(X, accept_sparse=False, dtype=np.float64, ensure_2d=True)

        # Get random state
        random_state = check_random_state(self.random_state)
        seed = random_state.randint(0, 2**31 - 1)

        # Create dataset
        dataset = Dataset(X)

        # Initialize centers
        seeding = create_seeding(self.init, seed)
        seeding_result = seeding.initialize(dataset, self.n_clusters)

        # Store initialization results
        self.initialization_time_ = seeding_result.time_seconds
        initial_centers = seeding_result.centers

        # Refine with Lloyd's algorithm
        lloyd = LloydRefinement(self.max_iter, self.tol)
        result = lloyd.refine(dataset, initial_centers)

        # Store results
        self.cluster_centers_ = result.centers
        self.labels_ = np.array(result.labels, dtype=np.int32)
        self.inertia_ = result.final_cost
        self.n_iter_ = result.iterations
        self.refinement_time_ = result.refinement_time

        return self

    def predict(self, X):
        """
        Predict the closest cluster for each sample in X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to predict.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        check_is_fitted(self, ["cluster_centers_"])
        X = check_array(X, accept_sparse=False, dtype=np.float64)

        # Compute distances to all centers
        n_samples = X.shape[0]
        labels = np.zeros(n_samples, dtype=np.int32)

        for i in range(n_samples):
            distances = np.sum((self.cluster_centers_ - X[i]) ** 2, axis=1)
            labels[i] = np.argmin(distances)

        return labels

    def fit_predict(self, X, y=None):
        """
        Compute cluster centers and predict cluster index for each sample.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.

        y : Ignored
            Not used, present for scikit-learn compatibility.

        Returns
        -------
        labels : ndarray of shape (n_samples,)
            Index of the cluster each sample belongs to.
        """
        self.fit(X)
        return self.labels_

    def transform(self, X):
        """
        Transform X to a cluster-distance space.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to transform.

        Returns
        -------
        X_new : ndarray of shape (n_samples, n_clusters)
            X transformed in the new space, with distances to cluster centers.
        """
        check_is_fitted(self, ["cluster_centers_"])
        X = check_array(X, accept_sparse=False, dtype=np.float64)

        # Compute squared distances to all centers
        distances = np.zeros((X.shape[0], self.n_clusters))
        for i in range(self.n_clusters):
            distances[:, i] = np.sum((X - self.cluster_centers_[i]) ** 2, axis=1)

        return np.sqrt(distances)

    def score(self, X, y=None):
        """
        Opposite of the value of X on the K-means objective.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data.

        y : Ignored
            Not used, present for scikit-learn compatibility.

        Returns
        -------
        score : float
            Opposite of the sum of squared distances to cluster centers.
        """
        check_is_fitted(self, ["cluster_centers_"])
        X = check_array(X, accept_sparse=False, dtype=np.float64)

        labels = self.predict(X)
        inertia = 0.0
        for i in range(len(X)):
            inertia += np.sum((X[i] - self.cluster_centers_[labels[i]]) ** 2)

        return -inertia
