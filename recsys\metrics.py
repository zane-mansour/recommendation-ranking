import math


def precision_at_k(recommendations, positives, k):
    return len(set(recommendations[:k]) & set(positives)) / k if k else 0.0


def recall_at_k(recommendations, positives, k):
    positives = set(positives)
    return len(set(recommendations[:k]) & positives) / len(positives) if positives else 0.0


def ndcg_at_k(recommendations, positives, k):
    positives = set(positives)
    dcg = sum(1.0 / math.log2(rank + 2) for rank, item in enumerate(recommendations[:k]) if item in positives)
    ideal = sum(1.0 / math.log2(rank + 2) for rank in range(min(k, len(positives))))
    return dcg / ideal if ideal else 0.0
