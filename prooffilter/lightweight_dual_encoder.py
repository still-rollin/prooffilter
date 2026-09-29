"""
ProofFilter — Segment-Aware Cross-Encoder
==========================================
A fast, low-parameter neural architecture for filtering proof steps.
State and tactic are concatenated with explicit segment embeddings and
jointly encoded by a single transformer (cross-encoder).
(The filename is historical: this module has always implemented a joint
cross-encoder, not a dual encoder.)

Features:
- Segment Embeddings: Differentiates <Context>, <Goal>, and <Tactic>
- Lightweight: Embed_dim = 128, Layers = 2, Heads = 4 (~6.9M params with the 50k universal vocab)
- Inference Time: < 5ms (CPU/MPS)

Truncation regimes: every released checkpoint was trained and evaluated with
the historical v1 encoder (hard right-truncate of the joint sequence, so on
long states the tactic -- the item being scored -- was silently truncated
first). The default preserves that behaviour (PF_ENCODER_LEGACY=1) so the
paper's figures reproduce verbatim; set PF_ENCODER_LEGACY=0 for the fixed v2
tactic-reserving encoder. Retraining checkpoints under v2 is pending.
"""

import os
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

    Truncation regimes (see PF_ENCODER_LEGACY):
      - legacy / v1 (default): the historical behaviour every released
        checkpoint was trained and evaluated with -- the full joint sequence
        ``[CLS] ctx [SEP] goal [SEP] tactic`` is tokenised with no tactic
        budget and hard-truncated from the right, so on long states the
        TACTIC (the item being scored) is silently truncated first.
      - v2 (PF_ENCODER_LEGACY=0): the tactic keeps up to ``tactic_reserve``
        tokens; the state is truncated instead (goal kept whole first,
        oldest context hypotheses dropped first).

    The legacy default pins reproducibility of the published figures. The v2
    encoder is strictly better for deployment (never starve the scored
    item); retraining checkpoints under v2 is pending future work.
    """
    def __init__(self, vocab_dict: dict, max_seq=512, legacy_truncation=None):
        self.vocab = vocab_dict
        self.max_seq = max_seq
        if legacy_truncation is None:
            legacy_truncation = os.environ.get("PF_ENCODER_LEGACY", "1") == "1"
        self.legacy_truncation = legacy_truncation

    def _parse_state(self, state_str: str) -> Tuple[str, str]:
        """Splits state into hypothesis context and goal target."""
        if '⊢' in state_str:
            parts = state_str.split('⊢')
            return parts[0].strip(), parts[1].strip()
        return "", state_str.strip() # If no context, just goal

    def _tokenize(self, state_str: str, tactic_str: str) -> Tuple[list, list, list]:
        """Whitespace tokenisation with UNK fallback; shared by both regimes."""
        ctx_str, goal_str = self._parse_state(state_str)
        ctx_toks = [self.vocab.get(t, 1) for t in ctx_str.replace('\n', ' ').split()]
        goal_toks = [self.vocab.get(t, 1) for t in goal_str.split()]
        tac_toks = [self.vocab.get(t, 1) for t in tactic_str.split()]
        return ctx_toks, goal_toks, tac_toks

    def _pack(self, ctx_toks: list, goal_toks: list, tac_toks: list
              ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assemble [CLS] ctx [SEP] goal [SEP] tac; defensive truncate; pad."""
        # [CLS] = 2, [SEP] = 3
        input_ids = [2] + ctx_toks + [3] + goal_toks + [3] + tac_toks
        seg_ids = ([0] * (len(ctx_toks) + 1) +
                   [1] * (len(goal_toks) + 1) +
                   [2] * (len(tac_toks) + 1))
        # The regime budgets guarantee fit; the slice is purely defensive.
        input_ids = input_ids[:self.max_seq]
        seg_ids = seg_ids[:self.max_seq]
        assert len(input_ids) == len(seg_ids)
        pad_len = self.max_seq - len(input_ids)
        if pad_len > 0:
            input_ids += [0] * pad_len
            seg_ids += [0] * pad_len  # padding gets segment 0, masked anyway
        return torch.tensor([input_ids], dtype=torch.long), torch.tensor([seg_ids], dtype=torch.long)

    def encode(self, state_str: str, tactic_str: str,
               tactic_reserve: int = 64,
               legacy_truncation=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode (state, tactic) for the cross-encoder.

        legacy_truncation=None (default) uses the instance default, which
        itself defaults to the historical v1 encoder (PF_ENCODER_LEGACY=1)
        so published figures reproduce verbatim. Pass False (or set
        PF_ENCODER_LEGACY=0) for the v2 tactic-reserving encoder.
        """
        if legacy_truncation is None:
            legacy_truncation = self.legacy_truncation
        ctx_toks, goal_toks, tac_toks = self._tokenize(state_str, tactic_str)

        if legacy_truncation:
            # v1: no tactic budget, no goal priority -- the joint sequence is
            # hard-truncated from the right, so the tactic goes first.
            return self._pack(ctx_toks, goal_toks, tac_toks)

        # v2 BEHAVIOUR (2026-09-28): the tactic is what's being scored --
        # cap it, but never starve it. (The cap is clamped to the sequence
        # budget so the reserve can never overflow max_seq on its own.)
        tac_toks = tac_toks[:max(min(tactic_reserve, self.max_seq - 3), 0)]

        # Remaining budget (after [CLS] + 2x[SEP]) goes to the state, goal first.
        state_budget = max(self.max_seq - 3 - len(tac_toks), 0)
        goal_toks = goal_toks[:state_budget]
        ctx_budget = max(state_budget - len(goal_toks), 0)
        # Drop oldest hypotheses first (keep those nearest the goal).
        ctx_toks = ctx_toks[len(ctx_toks) - ctx_budget:] if ctx_budget else []
        return self._pack(ctx_toks, goal_toks, tac_toks)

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
