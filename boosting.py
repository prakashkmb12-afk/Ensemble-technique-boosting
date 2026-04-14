import numpy as np
from sklearn.tree import DecisionTreeClassifier

class SimpleBoosting:
    def __init__(self, n_estimators=10):
        self.n_estimators = n_estimators
        self.models = []
        self.alphas = []

    def fit(self, X, y):
        n_samples = X.shape[0]
        weights = np.ones(n_samples) / n_samples

        for _ in range(self.n_estimators):
            model = DecisionTreeClassifier(max_depth=1)
            model.fit(X, y, sample_weight=weights)

            y_pred = model.predict(X)
            error = np.sum(weights * (y != y_pred))
            error = max(error, 1e-10)

            alpha = 0.5 * np.log((1 - error) / error)

            weights *= np.exp(-alpha * y * y_pred)
            weights /= np.sum(weights)

            self.models.append(model)
            self.alphas.append(alpha)

    def predict(self, X):
        final_pred = np.zeros(X.shape[0])

        for model, alpha in zip(self.models, self.alphas):
            final_pred += alpha * model.predict(X)

        return np.sign(final_pred)