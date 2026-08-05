"""
ProofFilter — Lightweight Dual-Encoder
=======================================
A fast, low-parameter neural architecture for filtering proof steps.
Replaces the naive text concatenation with an explicit segment-aware transformer.

Features:
- Segment Embeddings: Differentiates <Context>, <Goal>, and <Tactic>
- Lightweight: Embed_dim = 128, Layers = 2, Heads = 4 (~4.5M params)
- Inference Time: < 5ms (CPU/MPS)
"""

import torch
import torch.nn as nn
from typing import Tuple

class LightweightFilterTransformer(nn.Module):
    def __init__(self, vocab_size=30000, embed_dim=128, num_heads=4, num_layers=2, max_seq=512):
        super().__init__()
        
        # 1. Token Embeddings
        self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        
        # 2. Positional Embeddings
        self.pos_emb = nn.Embedding(max_seq, embed_dim)
        
        # 3. Segment Embeddings (0=Context, 1=Goal, 2=Tactic)
        # This tells the transformer WHICH part of the proof state it's looking at
        self.segment_emb = nn.Embedding(3, embed_dim)
        
        # 4. Transformer Backbone
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads,
            dim_feedforward=embed_dim * 4, 
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 5. Classification Head
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )

    def forward(self, input_ids: torch.Tensor, segment_ids: torch.Tensor):
        """
        input_ids: [batch, seq_len] (Token IDs)
        segment_ids: [batch, seq_len] (0 for CTX, 1 for GOAL, 2 for TACTIC)
        """
        b, seq_len = input_ids.shape
        device = input_ids.device
        
        # Generate Positional IDs
        pos_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(b, seq_len)
        
        # Combine Embeddings
        # Token + Positional + Segment
        emb = self.token_emb(input_ids) + \
              self.pos_emb(pos_ids) + \
              self.segment_emb(segment_ids)
              
        # Mask padding
        padding_mask = (input_ids == 0)
        
        # Transformer Pass
        out = self.transformer(emb, src_key_padding_mask=padding_mask)
        
        # Pool the [CLS] token (assumed to be at index 0)
        cls_rep = out[:, 0, :]
        
        return self.fc(cls_rep)


class DataEncoder:
    """
    Handles explicitly splitting the State into Context and Goal,
    and generating the correct segment_ids.
    """
    def __init__(self, vocab_dict: dict, max_seq=512):
        self.vocab = vocab_dict
        self.max_seq = max_seq
        
    def _parse_state(self, state_str: str) -> Tuple[str, str]:
        """Splits state into hypothesis context and goal target."""
        if '⊢' in state_str:
            parts = state_str.split('⊢')
            return parts[0].strip(), parts[1].strip()
        return "", state_str.strip() # If no context, just goal
        
    def encode(self, state_str: str, tactic_str: str) -> Tuple[torch.Tensor, torch.Tensor]:
        ctx_str, goal_str = self._parse_state(state_str)
        
        # Tokenize (simple whitespace for now, assuming external BPE later)
        ctx_toks = [self.vocab.get(t, 1) for t in ctx_str.replace('\n', ' ').split()]
        goal_toks = [self.vocab.get(t, 1) for t in goal_str.split()]
        tac_toks = [self.vocab.get(t, 1) for t in tactic_str.split()]
        
        # [CLS] = 2, [SEP] = 3
        # Construct Sequence: [CLS] Context [SEP] Goal [SEP] Tactic
        input_ids = [2] + ctx_toks + [3] + goal_toks + [3] + tac_toks
        
        # Construct Segments: 
        # 0 for [CLS]+Context, 1 for [SEP]+Goal, 2 for [SEP]+Tactic
        seg_ids = [0] * (len(ctx_toks) + 1) + \
                  [1] * (len(goal_toks) + 1) + \
                  [2] * (len(tac_toks) + 1)
                  
        # Truncate & Pad
        input_ids = input_ids[:self.max_seq]
        seg_ids = seg_ids[:self.max_seq]
        
        pad_len = self.max_seq - len(input_ids)
        if pad_len > 0:
            input_ids += [0] * pad_len
            seg_ids += [0] * pad_len # Padding gets segment 0 implicitly, masked anyway
            
        return torch.tensor([input_ids], dtype=torch.long), torch.tensor([seg_ids], dtype=torch.long)

# --- Quick Test ---
if __name__ == "__main__":
    import json
    print("--- Testing Lightweight Architecture ---")
    
    # Dummy Vocab
    vocab = {"<PAD>": 0, "<UNK>": 1, "<CLS>": 2, "<SEP>": 3, "n": 4, ":": 5, "ℕ": 6, "hn": 7, "=": 8, "0": 9, "⊢": 10, "+": 11, "1": 12, "rw": 13, "[hn]": 14}
    
    model = LightweightFilterTransformer(vocab_size=len(vocab)+20) # +20 just to be safe
    encoder = DataEncoder(vocab, max_seq=128)
    
    state = "n : ℕ\nhn : n = 0\n⊢ n + 1 = 1"
    tactic = "rw [hn]"
    
    inputs, segments = encoder.encode(state, tactic)
    print(f"Input Shape:   {inputs.shape}")
    print(f"Segment Shape: {segments.shape}")
    
    # Run Inference
    logits = model(inputs, segments)
    print(f"Output Logic Shape: {logits.shape}")
    print(f"Probability Score:  {torch.sigmoid(logits).item():.4f}")
    
    params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters:   {params / 1e6:.2f} Million (Ultra-Lightweight)")
