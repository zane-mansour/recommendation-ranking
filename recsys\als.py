import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def generate_implicit_data(n_users=200, n_items=80, n_factors=5, seed=42):
    """Generate a binary user-item interaction matrix from latent factors."""
    rng = np.random.default_rng(seed)
    user_latent = rng.normal(0.0, 0.5, size=(n_users, n_factors))
    item_latent = rng.normal(0.0, 0.5, size=(n_items, n_factors))
    logits = user_latent @ item_latent.T + rng.normal(0.0, 0.6, size=(n_users, n_items))
    probs = _sigmoid(logits) * 0.25
    interactions = (rng.random((n_users, n_items)) < probs).astype(np.uint8)
    for user in range(n_users):
        if interactions[user].sum() < 5:
            top = np.argsort(logits[user])[-5:]
            interactions[user, top] = 1
    return interactions


def train_test_split(interactions, test_fraction=0.2, seed=7):
    """Hold out positive interactions per user for ranking evaluation."""
    rng = np.random.default_rng(seed)
    train = interactions.copy()
    test = []
    for user in range(interactions.shape[0]):
        positives = np.flatnonzero(interactions[user])
        if len(positives) < 2:
            test.append(set())
            continue
        n_test = max(1, int(round(len(positives) * test_fraction)))
        held_out = rng.choice(positives, size=n_test, replace=False)
        train[user, held_out] = 0
        test.append(set(int(item) for item in held_out))
    return train, test


class ImplicitALS:
    """Implicit-feedback ALS with confidence = 1 + alpha for observed actions."""

    def __init__(self, n_factors=10, reg=0.1, alpha=10.0, iterations=10, seed=0):
        self.n_factors = n_factors
        self.reg = reg
        self.alpha = alpha
        self.iterations = iterations
        self.seed = seed

    def fit(self, interactions):
        interactions = np.asarray(interactions, dtype=np.uint8)
        n_users, n_items = interactions.shape
        rng = np.random.default_rng(self.seed)
        self.user_factors = rng.normal(0.0, 0.01, size=(n_users, self.n_factors))
        self.item_factors = rng.normal(0.0, 0.01, size=(n_items, self.n_factors))
        reg_eye = self.reg * np.eye(self.n_factors)
        for _ in range(self.iterations):
            Y = self.item_factors
            yty = Y.T @ Y
            for user in range(n_users):
                positives = np.flatnonzero(interactions[user])
                if positives.size:
                    y_pos = Y[positives]
                    A = yty + self.alpha * (y_pos.T @ y_pos) + reg_eye
                    b = (1.0 + self.alpha) * y_pos.sum(axis=0)
                else:
                    A = yty + reg_eye
                    b = np.zeros(self.n_factors)
                self.user_factors[user] = np.linalg.solve(A, b)
            X = self.user_factors
            xtx = X.T @ X
            for item in range(n_items):
                positives = np.flatnonzero(interactions[:, item])
                if positives.size:
                    x_pos = X[positives]
                    A = xtx + self.alpha * (x_pos.T @ x_pos) + reg_eye
                    b = (1.0 + self.alpha) * x_pos.sum(axis=0)
                else:
                    A = xtx + reg_eye
                    b = np.zeros(self.n_factors)
                self.item_factors[item] = np.linalg.solve(A, b)
        return self

    def score(self):
        return self.user_factors @ self.item_factors.T


def recommend_top_k(scores, user, seen, k=10):
    masked = np.asarray(scores[user], dtype=float).copy()
    masked[list(seen)] = -np.inf
    return np.argsort(masked)[-k:][::-1]
