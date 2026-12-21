import numpy as np

def embedding_via_one_hot(token_ids: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Compute token embeddings via one-hot encoding and matrix multiplication.

    Args:
        token_ids: list or 1D array of integer token IDs
        W: numpy array of shape (vocab_size, embed_dim)

    Returns:
        numpy array of shape (len(token_ids), embed_dim)
    """
    vocab_size = W.shape[0]
    num_tokens = len(token_ids)
    H = np.zeros((num_tokens, vocab_size), dtype=W.dtype)
    H[np.arange(num_tokens), token_ids] = 1

    return H @ W 