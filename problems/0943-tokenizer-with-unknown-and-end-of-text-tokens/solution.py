import re

def tokenize(vocab, text, mode) -> list:
    """
    vocab: dict[str, int] containing '<|unk|>' and '<|endoftext|>'
    text: str (if mode='encode') or list[int] (if mode='decode')
    mode: 'encode' or 'decode'
    """
    if mode == 'encode':
        raw_tokens = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        tokens = [token for token in raw_tokens if token.strip()]
        
        result = []
        unk_id = vocab['<|unk|>']
        
        for w in tokens:
            result.append(vocab.get(w, unk_id))
            
        #result.append(vocab['<|endoftext|>'])
        return result
    elif mode == 'decode':
        inv_vocab = {idx: token for token, idx in vocab.items()}
        
        decoded_text = " ".join(inv_vocab[idx] for idx in text)
        
        decoded_text = re.sub(r'\s+([,.:;?_!"()\'])', r'\1', decoded_text)
        
        return decoded_text
