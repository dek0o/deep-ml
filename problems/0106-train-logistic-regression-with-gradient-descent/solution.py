import numpy as np

def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(logits, -500, 500)
    return 1 / (1 + np.exp(-logits))

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    n_samples, n_features = X.shape
    weights = np.zeros((n_features)) # (n_features + 1, )
    bias = 0
    losses = []
    eps = 1e-15
    for i in range(iterations):
        y_preds = sigmoid(X @ weights + bias) # (rows, columns) @ (columns, )
        bce = -np.sum(y * np.log(y_preds + eps) + (1 - y) * np.log(1 - y_preds + eps))
        losses.append(bce)
        weights = weights - learning_rate * X.T @ (y_preds - y)
        bias = bias - learning_rate * np.sum(y_preds - y) # X[bias_columns] is ones here
    
    return (np.hstack([bias, weights]), losses)