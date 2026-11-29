def bpe_encode(text, token_to_id, merges):
    min_freq = 2

    seq = [token_to_id[c] for c in text]
    
    # 01201 -> 323 -> 43 / How to cycle it? How to build next steps? 

    while True:
        candidates = []
        for i in range(len(seq) - 1):
            pair = (seq[i], seq[i + 1])
            if pair in merges:
                candidates.append((merges[pair], pair))
        
        if not candidates:
            break

        best_id, best_pair = min(candidates)

        new_seq = []
        i = 0
        while i < len(seq):
            if i < len(seq) - 1 and (seq[i], seq[i + 1]) == best_pair:
                new_seq.append(best_id)
                i += 2
            else:
                new_seq.append(seq[i])
                i += 1
        seq = new_seq
    return seq

