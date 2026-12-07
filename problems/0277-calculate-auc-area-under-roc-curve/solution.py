import numpy as np
from collections import Counter

def confusion_matrix(y_true, y_pred) -> list[list]:
    cm = Counter(zip(y_true, y_pred))
    return [
            [cm[(1, 1)], cm[(1, 0)]], # TP, FN
            [cm[(0, 1)], cm[(0, 0)]] # FP, TN
        ]
def calculate_auc(y_true, y_scores):
    """
    Calculate the Area Under the ROC Curve (AUC).
    
    Args:
        y_true: List or array of binary ground truth labels (0 or 1)
        y_scores: List or array of predicted probabilities or confidence scores
        
    Returns:
        AUC value as a float
    """
    thresholds = sorted(set(y_scores), reverse=True)
    tpr = [0.0]
    fpr = [0.0]
    for thresh in thresholds:
        y_preds = [1 if prob >= thresh else 0 for prob in y_scores]
        cm = confusion_matrix(y_true, y_preds)
        tpr.append(cm[0][0] / (cm[0][0] + cm[0][1]))
        fpr.append(cm[1][0] / (cm[1][0] + cm[1][1]))
    
    auc = sum(0.5 * (tpr[i - 1] + tpr[i]) * (fpr[i] - fpr[i - 1]) for i in range(1, len(fpr)))

    return auc 

    