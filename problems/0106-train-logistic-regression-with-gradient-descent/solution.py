import numpy as np

def sigmoid(logits: np.ndarray) -> np.ndarray:
    logits = np.clip(logits, -500, 500)
    return 1 / (1 + np.exp(-logits))

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    X_bias = np.column_stack([np.ones(X.shape[0]), X])
    weights = np.zeros((X_bias.shape[1]))

    losses = []
    eps = 1e-15
    for i in range(iterations):
        y_preds = sigmoid(X_bias @ weights) # (rows, columns) @ (columns, )
        bce = -np.sum(y * np.log(y_preds + eps) + (1 - y) * np.log(1 - y_preds + eps))
        losses.append(bce)

        weights = weights - learning_rate * X_bias.T @ (y_preds - y)
    
    return (weights, losses)