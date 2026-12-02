import math
import numpy as np

def dcg_at_k(rels, k):
    # TODO: sum of rels[i] / log2(i + 2) over the first k entries
    border = min(k, len(rels))
    result = 0.0
    for i in range(border):
        result += rels[i] / np.log2(i + 2)
    return result


def ndcg_at_k(rels, k):
    # TODO: dcg / ideal dcg (rels sorted descending), 0.0 if ideal is 0, rounded to 4 decimals
    dcg = dcg_at_k(rels, k)
    ideal_dcg = dcg_at_k(sorted(rels, reverse=True), k)
    return np.round(dcg / ideal_dcg, 4) if ideal_dcg > 0 else 0.0


def mrr(ranked_lists):
    # TODO: mean over queries of 1 / (rank of first relevant), 0 if none, rounded to 4 decimals
    mrrs = [0] * len(ranked_lists)
    for rl in range(len(ranked_lists)):
        for r in range(len(ranked_lists[rl])):
            if ranked_lists[rl][r] > 0:
                mrrs[rl] = 1 / (r + 1)
                break
    return np.round(np.mean(mrrs), 4) if len(mrrs) > 0 else 0

def map_at_k(ranked_lists, k):
    # TODO: mean over queries of average precision at k (denominator min(k, R)), rounded to 4 
    aps = [0] * len(ranked_lists)
    for rl in range(len(ranked_lists)):
        rels = ranked_lists[rl]
        R = sum(1 for rel in rels if rel > 0)
        if R == 0:
            continue
        border = min(k, len(rels))
        hits = 0
        precision_sum = 0.0
        for i in range(border):
            if rels[i] > 0:
                hits += 1
                precision_sum += hits / (i + 1)
        aps[rl] = precision_sum / min(k, R)
    return np.round(np.mean(aps), 4) if len(aps) > 0 else 0

