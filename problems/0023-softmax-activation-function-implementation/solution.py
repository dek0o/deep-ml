import math
import numpy as np

def softmax(scores: list[float]) -> list[float]:
    result = []
    max_score = max(scores)
    exps_sum = sum(np.exp(score - max_score) for score in scores)
    for i in range(len(scores)):
        result.append(np.exp(scores[i] - max_score) / exps_sum)
    return result