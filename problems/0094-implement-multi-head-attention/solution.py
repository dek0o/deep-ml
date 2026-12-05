import numpy as np
from typing import Tuple

def compute_qkv(X: np.ndarray, W_q: np.ndarray, W_k: np.ndarray, W_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Query, Key, and Value matrices.
    
    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)
    
    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    return np.dot(X, W_q), np.dot(X, W_k), np.dot(X, W_v)

def softmax(X: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted_X = X - np.max(X, axis=axis, keepdims=True)
    exp_X = np.exp(shifted_X)
    return exp_X / np.sum(exp_X, axis=axis, keepdims=True)

def self_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Compute scaled dot-product self-attention.
    
    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)
    
    Returns:
        Attention output of shape (seq_len, d_k)
    """
    return softmax((Q @ K.T) / np.sqrt(Q.shape[1])) @ V

def multi_head_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray, n_heads: int) -> np.ndarray:
    """
    Compute multi-head attention.
    
    Args:
        Q, K, V: Matrices of shape (seq_len, d_model)
        n_heads: Number of attention heads
    
    Returns:
        Attention output of shape (seq_len, d_model)
    """
    Q_heads = np.split(Q, n_heads, axis=-1)
    K_heads = np.split(K, n_heads, axis=-1)
    V_heads = np.split(V, n_heads, axis=-1)
    
    head_results = []
    for q, k, v in zip(Q_heads, K_heads, V_heads):
        head_results.append(self_attention(q, k, v))
    
    return np.concatenate(head_results, axis=-1)
