import unittest

import numpy as np

from recsys.als import ImplicitALS, generate_implicit_data, train_test_split


class TestALS(unittest.TestCase):
    def test_split_is_disjoint(self):
        interactions = generate_implicit_data(n_users=30, n_items=20, seed=3)
        train, test = train_test_split(interactions, seed=1)
        self.assertEqual(train.shape, interactions.shape)
        for user, positives in enumerate(test):
            self.assertTrue(positives.isdisjoint(set(np.flatnonzero(train[user]))))

    def test_model_trains_and_scores(self):
        interactions = generate_implicit_data(n_users=40, n_items=30, seed=2)
        model = ImplicitALS(n_factors=8, iterations=3, seed=0).fit(interactions)
        scores = model.score()
        self.assertEqual(scores.shape, interactions.shape)
        self.assertTrue(np.isfinite(scores).all())


if __name__ == '__main__':
    unittest.main()
