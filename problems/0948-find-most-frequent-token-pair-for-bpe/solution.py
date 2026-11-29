def most_frequent_pair(sequences):
    """
    Args:
        sequences: list[list[int]] - list of token ID sequences
    Returns:
        tuple(int, int) or None - the most frequent adjacent pair, with ties
        broken by first appearance. Returns None if no pair exists.
    """
    counter = {}
    for sequence in sequences:
        for i in range(len(sequence) - 1):
            pair = (sequence[i], sequence[i + 1])
            counter[pair] = counter.get(pair, 0) + 1
    if len(counter) == 0:
        return None
    result = max(counter, key=counter.get)
    return result
