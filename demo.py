import numpy as np

from recsys.als import ImplicitALS, generate_implicit_data, recommend_top_k, train_test_split
from recsys.metrics import ndcg_at_k, precision_at_k, recall_at_k


def evaluate_rankings(scores, train, test, k=10):
    precision, recall, ndcg = [], [], []
    for user, positives in enumerate(test):
        if not positives:
            continue
        recs = recommend_top_k(scores, user, set(np.flatnonzero(train[user])), k=k)
        precision.append(precision_at_k(recs, positives, k))
        recall.append(recall_at_k(recs, positives, k))
        ndcg.append(ndcg_at_k(recs, positives, k))
    return {'precision@k': float(np.mean(precision)), 'recall@k': float(np.mean(recall)), 'ndcg@k': float(np.mean(ndcg))}


if __name__ == '__main__':
    interactions = generate_implicit_data(n_users=200, n_items=80, seed=42)
    train, test = train_test_split(interactions, seed=7)
    model = ImplicitALS(n_factors=10, iterations=10, seed=0).fit(train)
    als_metrics = evaluate_rankings(model.score(), train, test, k=10)
    popularity = np.asarray(train.sum(axis=0)).reshape(-1)
    popularity_scores = np.tile(popularity, (interactions.shape[0], 1))
    popularity_metrics = evaluate_rankings(popularity_scores, train, test, k=10)
    print('ALS:', {key: round(value, 4) for key, value in als_metrics.items()})
    print('Popularity baseline:', {key: round(value, 4) for key, value in popularity_metrics.items()})
