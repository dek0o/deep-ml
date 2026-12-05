import numpy as np

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray):
    """
    Compute Query (Q), Key (K), and Value (V) matrices.
    """
    return np.dot(X, W_q), np.dot(X, W_k), np.dot(X, W_v)

def softmax(X: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted_X = X - np.max(X, axis=axis, keepdims=True)
    exp_X = np.exp(shifted_X)
    return exp_X / np.sum(exp_X, axis=axis, keepdims=True)

def masked_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Compute masked self-attention.
    """
    d = Q.shape[1]
    return softmax(Q @ K.T / np.sqrt(d) + mask, -1) @ V