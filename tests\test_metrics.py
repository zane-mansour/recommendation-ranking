import unittest

from recsys.metrics import ndcg_at_k, precision_at_k, recall_at_k


class TestMetrics(unittest.TestCase):
    def test_perfect_ranking(self):
        recommendations = [1, 2, 3, 4]
        positives = {1, 2}
        self.assertEqual(precision_at_k(recommendations, positives, 2), 1.0)
        self.assertEqual(recall_at_k(recommendations, positives, 2), 1.0)
        self.assertAlmostEqual(ndcg_at_k(recommendations, positives, 2), 1.0)

    def test_no_hits(self):
        recommendations = [3, 4]
        positives = {1, 2}
        self.assertEqual(precision_at_k(recommendations, positives, 2), 0.0)
        self.assertEqual(ndcg_at_k(recommendations, positives, 2), 0.0)


if __name__ == '__main__':
    unittest.main()
