def precision_at_k(predicted, relevant, k):
    predicted_k = predicted[:k]
    if not predicted_k:
        return 0.0
    return len(set(predicted_k) & set(relevant)) / len(predicted_k)


def recall_at_k(predicted, relevant, k):
    if not relevant:
        return 0.0
    return len(set(predicted[:k]) & set(relevant)) / len(relevant)


def hit_rate_at_k(predicted, relevant, k):
    return 1.0 if set(predicted[:k]) & set(relevant) else 0.0


def reciprocal_rank(predicted, relevant):
    relevant_set = set(relevant)
    for index, item in enumerate(predicted, start=1):
        if item in relevant_set:
            return 1.0 / index
    return 0.0
