def bpe_decode(ids: list[int], vocab: dict[int, str]) -> str:
    """
    Args:
        ids: list[int] - token IDs to decode
        vocab: dict[int, str] - mapping from token ID to token string
    Returns:
        str - the decoded text
    """
    if not ids: 
        return ''

    decoded = ''
    for id in ids:
        str_form = vocab[id]
        if str_form[0] == 'G':
            decoded += ' ' + str_form[1:]
            continue
        decoded += str_form
    
    return decoded
