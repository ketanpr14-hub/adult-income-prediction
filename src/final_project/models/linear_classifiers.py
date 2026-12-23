import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

# Helper function
def add_intercept(X):
    """Return X with a first column of ones, shape (num_samples, num_features + 1)."""
    ones = np.ones((X.shape[0], 1))
    return np.hstack([ones, X])

class NumpyLogisticRegression(ClassifierMixin, BaseEstimator):
    """Logistic regression trained by gradient descent on the log loss."""

    def __init__(self, learning_rate=0.5, n_iter=5000):
        self.learning_rate = learning_rate  # step size eta
        self.n_iter = n_iter                # number of gradient steps
        self.coef_ = None                   # will hold [beta_0, beta_1, ..., beta_d]

    def sigmoid(self, z):
        """Sigmoid 1 / (1 + exp(-z)), applied to every entry of the array z."""
        sigmoid = 1 / (1 + np.exp(-z))
        return sigmoid

    def fit(self, X, y):
        """Fit the data (X, y) and store the coefficients in self.coef_.

        Parameters:
        -----------
        X: (num_samples, num_features) np.array
            Design matrix
        y: (num_samples,) np.array
            Labels, 0 or 1
        """
        # Step 1: add the column of ones: X_aug = add_intercept(X)
        X_aug = add_intercept(X)
        # Step 2: start from beta = 0, one entry per column of X_aug (np.zeros)
        beta = np.zeros(X_aug.shape[1])
        # Step 3: repeat self.n_iter times:
        for i in range(self.n_iter):
        #     a) probabilities of class 1: p = sigmoid(X_aug @ beta)
            p = self.sigmoid(X_aug @ beta)
        #     b) gradient of the log loss: gradient = X_aug^T (p - y) / num_samples
            gradient = X_aug.T @ (p - y) / X_aug.shape[0]
        #     c) gradient step: beta = beta - learning_rate * gradient
            beta = beta - self.learning_rate * gradient
        # Step 4: store beta in self.coef_
        self.coef_ = beta
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        """Probability of class 1 for every row of X."""
        # Step 1: add the column of ones
        p1 = self.sigmoid(add_intercept(np.asarray(X, dtype=float)) @ self.coef_)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        """Predicted class, 0 or 1, for every row of X."""
        return np.where(self.predict_proba(X) >= 0.5, 1, 0)


class NumpyLinearSVM(ClassifierMixin, BaseEstimator):
    """Linear soft-margin SVM trained by gradient descent on the hinge loss."""

    def __init__(self, C=100.0, learning_rate=0.001, n_iter=5000):
        self.C = C                          # cost of the points inside the margin or misclassified
        self.learning_rate = learning_rate  # step size
        self.n_iter = n_iter                # number of gradient steps
        self.coef_ = None                   # will hold [beta_0, beta_1, ..., beta_d]

    def fit(self, X, y):
        """Fit the data (X, y) and store the coefficients in self.coef_.

        Parameters:
        -----------
        X: (num_samples, num_features) np.array
            Design matrix
        y: (num_samples,) np.array
            Labels, 0 or 1
        """
        # Step 1: add the column of ones: X_aug = add_intercept(X)
        X_aug = add_intercept(X)
        # Step 2: labels -1 / +1: s = 2 * y - 1
        s = 2 * y - 1
        # Step 3: start from beta = 0 (np.zeros)
        beta = np.zeros(X_aug.shape[1])
        # Step 4: repeat self.n_iter times:
        for i in range(self.n_iter):
        #     a) margins of all points: s * (X_aug @ beta)
            margins = s * (X_aug @ beta)
        #     b) violating points: margins < 1 (an array of True / False)
            violating = margins < 1
        #     c) gradient of the penalty: w0 = beta.copy(), then w0[0] = 0 (intercept not penalised)
            w0 = beta.copy()
            w0[0] = 0
        #     d) gradient of the hinge part: -C * X_aug[violating]^T @ s[violating]
            gradient_hinge = -self.C * X_aug[violating].T @ s[violating] / X_aug.shape[0]
            # This rescales the objective by averaging over samples (~30000 training rows, so rescaling allows for a larger learning rate)
        #     e) gradient step: beta = beta - learning_rate * (penalty gradient + hinge gradient)
            beta = beta - self.learning_rate * (w0 + gradient_hinge)
        # Step 5: store beta in self.coef_
        self.coef_ = beta
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        """Score f(x) for every row of X: class 1 when the score is >= 0."""
        # Step 1: add the column of ones
        X_aug = add_intercept(X)
        # Step 2: return X_aug @ self.coef_
        return X_aug @ self.coef_

    def predict(self, X):
        """Predicted class, 0 or 1, for every row of X."""
        # 1 where decision_function(X) >= 0, and 0 elsewhere (np.where)
        return np.where(self.decision_function(X) >= 0, 1, 0)