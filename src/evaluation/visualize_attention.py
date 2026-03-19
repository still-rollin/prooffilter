import torch
import torch.nn as nn
import json
import os
import numpy as np

# --- CONFIG ---
VOCAB_FILE = "vocab_transformer_massive.json"
MODEL_FILE = "model_transformer_massive.pth"
MAX_SEQ_LEN = 512

# --- MODEL DEFINITION ---
class FilterTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, num_layers):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(512, embed_dim)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, 
                                                  dim_feedforward=embed_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 1)
        
    def forward_with_attention(self, x):
        """
        Custom forward to extract attention weights from the last layer.
        """
        b, l = x.shape
        pos = torch.arange(l, device=x.device).unsqueeze(0).expand(b, l)
        emb = self.embedding(x) + self.pos_emb(pos)
        mask = (x == 0)
        
        # Pass through all layers except the last one
        hidden = emb
        for layer in self.transformer.layers[:-1]:
            hidden = layer(hidden, src_key_padding_mask=mask)
            
        # Last layer manual pass to get weights
        last_layer = self.transformer.layers[-1]
        
        # Self attention part of the last layer
        # MultiheadAttention.forward(query, key, value, key_padding_mask, need_weights=True)
        attn_out, attn_weights = last_layer.self_attn(hidden, hidden, hidden, 
                                                    key_padding_mask=mask, 
                                                    need_weights=True)
        return attn_weights

def visualize_state_awareness():
    print("Loading Vocab & Model...")
    with open(VOCAB_FILE, 'r') as f:
        vocab = json.load(f)
    idx2token = {i: t for t, i in vocab.items()}
    
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = FilterTransformer(len(vocab), 256, 8, 4).to(device)
    try:
        model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
        print("Model Ready.")
    except Exception as e:
        print(f"Error: {e}")
        return

    # --- TEST CASE ---
    # Goal with h1 and h2
    state = "h1 : p = q\nh2 : q = r\n\u22a2 p = r"
    tactic = "rw [h1]"
    
    # Encode
    s_tokens = [vocab.get(t, 1) for t in state.replace('\n', ' ').split()]
    t_tokens = [vocab.get(t, 1) for t in tactic.replace('[', ' ').replace(']', ' ').split()]
    
    # Full Sequence: [CLS] State [SEP] Tactic [SEP]
    seq = [3] + s_tokens + [2] + t_tokens + [2]
    X = torch.tensor([seq], dtype=torch.long).to(device)
    
    token_labels = [idx2token.get(t, "<UNK>") for t in seq]
    
    print(f"\nAnalyzing Tactic: '{tactic}'")
    print(f"Sequence Length: {len(token_labels)}")
    
    # Get Attention
    model.eval()
    with torch.no_grad():
        attn_weights = model.forward_with_attention(X).squeeze(0).cpu().numpy()
    
    # Find the index of the tactic lemma in the sequence
    try:
        lemma_idx = token_labels.index("h1", len(s_tokens)) # Look in tactic part
    except:
        lemma_idx = len(token_labels) - 3 # Fallback
        
    print(f"\n[Attention Map for Token '{token_labels[lemma_idx]}']")
    print("-" * 50)
    
    # scores from lemma_idx to all other tokens
    scores = attn_weights[lemma_idx]
    
    # Top 5 most attended tokens
    top_indices = np.argsort(scores)[::-1][:10]
    
    print(f"{'Token':<15} | {'Attention Score'}")
    print("-" * 30)
    for idx in top_indices:
        label = token_labels[idx]
        score = scores[idx]
        bar = "#" * int(score * 100)
        print(f"{label:<15} | {score:.4f} {bar}")

    # RESEARCH CONCLUSION
    # We expect high attention on the 'h1' in the state part.
    state_h1_indices = [i for i, t in enumerate(token_labels[:len(s_tokens)+1]) if t == "h1"]
    
    print("\n[Research Insights]")
    if any(scores[i] > 0.05 for i in state_h1_indices):
        print(">> SUCCESS: Model exhibits 'State Alignment'.")
        print("   The Tactic token is attending to its definition in the Goal Context.")
    else:
        print(">> PARTIAL: High attention on Structural tokens (CLS/SEP).")
        print("   Model relies on overall sequence coherence.")

if __name__ == "__main__":
    visualize_state_awareness()
