import numpy as np

def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(logits, -500, 500)
    return 1 / (1 + np.exp(-logits))

def predict_logistic(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """
    Implements binary classification prediction using Logistic Regression.

    Args:
        X: Input feature matrix (shape: N x D)
        weights: Model weights (shape: D)
        bias: Model bias

    Returns:
        Binary predictions (0 or 1)
    """
    logits = X @ weights + bias
    return np.where(sigmoid(logits) >= 0.5, 1, 0)