import json
from experiment_lstm_poc import Tokenizer

def debug_tok():
    tok = Tokenizer()
    valid_proof = "simp [add_comm, mul_one]"
    invalid_proof = "add_comm, mul_one] simp [" # Reversed junk
    
    print(f"Valid Raw: {valid_proof}")
    tokens_v = tok.encode(valid_proof)
    print(f"Valid Tokens: {tokens_v}")
    decoded_v = [list(tok.token2idx.keys())[list(tok.token2idx.values()).index(t)] if t in tok.token2idx.values() else "?" for t in tokens_v]
    # Reverse lookup map
    id2word = {v:k for k,v in tok.token2idx.items()}
    print(f"Valid Decoded: {[id2word.get(t, '?') for t in tokens_v]}")

    print("-" * 20)
    
    print(f"Invalid Raw: {invalid_proof}")
    tokens_i = tok.encode(invalid_proof)
    print(f"Invalid Tokens: {tokens_i}")
    print(f"Invalid Decoded: {[id2word.get(t, '?') for t in tokens_i]}")

    # Check if they look different
    if tokens_v == tokens_i:
        print("\nCRITICAL ERROR: Tokenizer maps both to identical sequence!")
    else:
        print("\nTokenizer is working distinctively.")

if __name__ == "__main__":
    debug_tok()
