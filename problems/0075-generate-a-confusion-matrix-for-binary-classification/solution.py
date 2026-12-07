
from collections import Counter

def confusion_matrix(data):
    # Implement the function here
    cm = Counter(map(tuple, data))
    return [
        [cm[(1, 1)], cm[(1, 0)]],  # [TP, FN]
        [cm[(0, 1)], cm[(0, 0)]],  # [FP, TN]
    ]
