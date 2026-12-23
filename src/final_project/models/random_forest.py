import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class DecisionTree:
    """Decision tree for binary classification, grown node by node."""

    def __init__(self, max_depth=3, max_features=None, seed=0):
        self.max_depth = max_depth          # a node at this depth becomes a leaf
        self.max_features = max_features    # features tried at every node; None = all (forest passes sqrt(d))
        self.seed = seed

    def gini(self, y):
        """Gini impurity G(y) = 1 - sum_k p_k^2 of the labels y of one node."""
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1 - np.sum(p ** 2)

    def best_split(self, X, y):
        """Best question "x_j <= t": returns (j, t, gain), or (None, None, 0.0) if no split helps.

        For each feature, sort the rows once; cumulative sums then give the number of
        positives left of every possible threshold, so all thresholds are scored at once.
        """
        n, d = X.shape
        columns = np.arange(d) if self.max_features is None else \
            self.rng_.choice(d, self.max_features, replace=False)
        G = self.gini(y)
        total_pos = y.sum()
        n_left = np.arange(1, n)            # split after sorted position i → i+1 rows on the left
        n_right = n - n_left
        best_j, best_t, best_gain = None, None, 0.0

        for j in columns:
            order = np.argsort(X[:, j], kind="stable")
            xs, ys = X[order, j], y[order]
            pos_left = np.cumsum(ys)[:-1]   # positives on the left of each candidate split
            p_left = pos_left / n_left
            p_right = (total_pos - pos_left) / n_right
            gini_left = 1 - p_left ** 2 - (1 - p_left) ** 2
            gini_right = 1 - p_right ** 2 - (1 - p_right) ** 2
            gains = G - (n_left * gini_left + n_right * gini_right) / n
            gains[xs[1:] == xs[:-1]] = -np.inf   # can't split between two equal values
            i = np.argmax(gains)
            if gains[i] > best_gain:
                best_j, best_t, best_gain = j, (xs[i] + xs[i + 1]) / 2, gains[i]   # midpoint threshold

        return best_j, best_t, best_gain

    def fit(self, X, y):
        self.rng_ = np.random.RandomState(self.seed)
        self.root_ = self._grow(np.asarray(X, dtype=float), np.asarray(y, dtype=int), depth=0)
        return self

    def _grow(self, X, y, depth):
        """Grow the node holding (X, y): a leaf, or a question with its two children."""
        leaf = {"leaf": True, "value": np.bincount(y, minlength=2).argmax()}   # majority class
        if depth == self.max_depth or len(np.unique(y)) == 1:   # max depth reached, or pure node
            return leaf
        j, t, gain = self.best_split(X, y)
        if j is None:                                             # no split reduces impurity
            return leaf
        left = X[:, j] <= t
        return {"leaf": False, "column": j, "threshold": t,
                "left": self._grow(X[left], y[left], depth + 1),
                "right": self._grow(X[~left], y[~left], depth + 1)}

    # ---- given ----
    def predict(self, X, node=None):
        node = self.root_ if node is None else node
        if node["leaf"]:
            return np.full(len(X), node["value"], dtype=float)
        left = X[:, node["column"]] <= node["threshold"]
        prediction = np.zeros(len(X))
        prediction[left] = self.predict(X[left], node["left"])
        prediction[~left] = self.predict(X[~left], node["right"])
        return prediction


class NumpyRandomForest(ClassifierMixin, BaseEstimator):
    """Random forest: trees on bootstrap resamples, random feature subsets, and a vote."""

    def __init__(self, n_trees=100, max_depth=8, max_features="sqrt", seed=0):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.max_features = max_features    # "sqrt" → sqrt(num_features), None → all (= bagging)
        self.seed = seed

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        n, d = X.shape
        k = max(1, int(np.sqrt(d))) if self.max_features == "sqrt" else self.max_features
        rng = np.random.RandomState(self.seed)
        self.trees_ = []
        for _ in range(self.n_trees):
            rows = rng.choice(n, n, replace=True)                        # bootstrap resample
            tree = DecisionTree(self.max_depth, k, seed=rng.randint(2**31 - 1))
            tree.fit(X[rows], y[rows])
            self.trees_.append(tree)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X, m=None):
        """Share of the first m trees (all when m is None) voting for each class."""
        X = np.asarray(X, dtype=float)
        votes = np.array([tree.predict(X) for tree in self.trees_[:m]])
        p1 = votes.mean(axis=0)
        return np.column_stack([1 - p1, p1])

    def predict(self, X, m=None):
        """Majority vote."""
        return np.where(self.predict_proba(X, m)[:, 1] >= 0.5, 1, 0)