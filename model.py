import torch
import torch.nn as nn
from transformers import AutoModel
from dataset import TEXT_MODEL_NAME, FEATURE_COLS

class MultimodalICUMortalityModel(nn.Module):
    def __init__(
        self,
        tabular_dim: int = len(FEATURE_COLS),
        text_model_name: str = TEXT_MODEL_NAME,
        hidden_dim: int = 64,
        num_heads: int = 4,
        dropout: float = 0.25
    ):
        super().__init__()
        
        # 1. Clinical Text Encoder
        self.text_encoder = AutoModel.from_pretrained(text_model_name)
        text_dim = self.text_encoder.config.hidden_size
        
        # Project token embeddings into shared latent dimension
        self.text_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 2. Structured Tabular Encoder
        self.tabular_encoder = nn.Sequential(
            nn.Linear(tabular_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        
        # 3. Cross-Modal Attention (Query: Tabular Vitals, Key/Value: Clinical Note Tokens)
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # 4. Final Fusion Classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, input_ids, attention_mask, tabular_x):
        # Extract full token sequence representations: (Batch, Seq_Len, Text_Dim)
        text_outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        h_text_seq = self.text_proj(text_outputs.last_hidden_state)  # (B, Seq_Len, Hidden_Dim)
        
        # Encode structured features as a single query vector: (Batch, 1, Hidden_Dim)
        h_tab = self.tabular_encoder(tabular_x).unsqueeze(1)
        
        # Mask out [PAD] tokens during cross-attention (True = ignore)
        key_padding_mask = (attention_mask == 0)
        
        # Cross-Attention: Tabular state attends to relevant words in the clinical note
        attn_out, attn_weights = self.cross_attention(
            query=h_tab,
            key=h_text_seq,
            value=h_text_seq,
            key_padding_mask=key_padding_mask
        )
        
        # Concatenate tabular representation and attended text context
        fused = torch.cat([h_tab.squeeze(1), attn_out.squeeze(1)], dim=-1)
        logits = self.classifier(fused).squeeze(-1)
        
        return logits, attn_weights.squeeze(1)