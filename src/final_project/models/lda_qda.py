import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def log_gaussian(X, mu, Sigma):
    """Log density of N(mu, Sigma) at every row of X."""
    D = X - mu
    p = X.shape[1]
    _, logdet = np.linalg.slogdet(Sigma)                          # stable log|Sigma|
    mahalanobis = np.sum(D * np.linalg.solve(Sigma, D.T).T, axis=1)   # (x-mu)^T Sigma^-1 (x-mu)
    return -0.5 * (p * np.log(2 * np.pi) + logdet + mahalanobis)


class GaussianDiscriminant(ClassifierMixin, BaseEstimator):
    """LDA (shared_cov=True) or QDA (shared_cov=False).

    Each class is modelled as a Gaussian; prediction uses Bayes' rule:
    log P(class k | x) = log prior_k + log N(x; mu_k, Sigma_k) + const.
    """

    def __init__(self, shared_cov=True, reg_param=0.0):
        self.shared_cov = shared_cov    # True → one pooled Sigma (LDA), False → one per class (QDA)
        self.reg_param = reg_param      # shrinkage toward identity; keeps Sigma invertible

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, counts = np.unique(y, return_counts=True)
        n, p = X.shape
        k = len(self.classes_)

        self.priors_ = counts / n
        self.means_ = np.zeros((k, p))
        self.covs_ = np.zeros((k, p, p))
        pooled = np.zeros((p, p))

        for i, c in enumerate(self.classes_):
            Xc = X[y == c]
            self.means_[i] = Xc.mean(axis=0)
            Dc = Xc - self.means_[i]
            pooled += Dc.T @ Dc                         # within-class scatter, summed
            self.covs_[i] = Dc.T @ Dc / (len(Xc) - 1)  # per-class covariance (QDA)

        if self.shared_cov:
            self.covs_[:] = pooled / (n - k)           # pooled covariance (LDA)

        # Shrink toward identity: (1 - r) Sigma + r I, as in sklearn's reg_param
        r = self.reg_param
        self.covs_ = (1 - r) * self.covs_ + r * np.eye(p)
        return self

    def _log_joint(self, X):
        """log prior_k + log N(x; mu_k, Sigma_k), shape (num_samples, num_classes)."""
        X = np.asarray(X, dtype=float)
        return np.column_stack([
            np.log(self.priors_[i]) + log_gaussian(X, self.means_[i], self.covs_[i])
            for i in range(len(self.classes_))
        ])

    def predict_proba(self, X):
        L = self._log_joint(X)
        L -= L.max(axis=1, keepdims=True)              # log-sum-exp trick, avoids overflow
        P = np.exp(L)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self._log_joint(X), axis=1)]