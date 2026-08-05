import torch
import torch.nn as nn

class CrossEncoderFilterTransformer(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, num_heads=4, num_layers=4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, 256, embed_dim))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=512, 
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(embed_dim, 1)

    def forward(self, x, mask=None):
        # x: [batch, seq_len]
        b, s = x.size()
        h = self.embedding(x) + self.pos_embedding[:, :s, :]
        
        # Transformer forward
        # mask is [batch, seq_len] for padding
        h = self.transformer(h, src_key_padding_mask=mask)
        
        # Take CLS token (index 0)
        cls_feat = h[:, 0, :]
        return self.fc(cls_feat)
