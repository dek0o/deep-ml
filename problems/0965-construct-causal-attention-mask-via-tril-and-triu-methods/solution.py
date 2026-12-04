import numpy as np

def softmax(logits_matrix: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted_matrix = logits_matrix - np.max(logits_matrix, axis=axis, keepdims=True)
    exp_scores = np.exp(shifted_matrix)
    return exp_scores / np.sum(exp_scores, axis=axis, keepdims=True)

def causal_mask_attention(attn_weights: np.ndarray, method: str = 'tril') -> list:
    """Apply causal masking two ways and return the resulting attention matrix as a nested list."""
    T = attn_weights.shape[0]

    if method == 'tril':
        mask = np.tril(np.ones((T, T)))
        masked_weights = attn_weights * mask
        result = masked_weights / np.sum(masked_weights, axis=-1, keepdims=True)

    elif method == 'triu':
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.log(attn_weights)
        masked_scores = np.where(mask, -np.inf, scores)
        result = softmax(masked_scores, axis=-1)

    return result.tolist()
