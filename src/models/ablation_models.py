import torch
import torch.nn as nn
from .History_encoder import HistoryEncoder
from .NeuralCDE import NeuralCDE
from .transformer_head import TransformerTrajectoryEncoder, PredictionHead

class LSTMVariant(nn.Module):

    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        
    def forward(self, x, mask):
        out, (h_n, c_n) = self.lstm(x)
        return out

class FlexibleAblationModel(nn.Module):
    def __init__(self, 
                 variant_type="full",  
                 embedding_dim=512,
                 hidden_dim=256, 
                 output_dim=256,
                 num_classes=3):
        super().__init__()
        self.variant_type = variant_type

        self.history_encoder = HistoryEncoder(
            embedding_dim=embedding_dim,
            cnn_feat_dim=256,
            num_transformer_layers=2,
            num_heads=8,
            pretrained_backbone=True
        )

        if variant_type == 'lstm':
            self.temporal_engine = LSTMVariant(input_dim=embedding_dim, hidden_dim=output_dim)
        else:
            self.temporal_engine = NeuralCDE(
                input_dim=embedding_dim,
                hidden_dim=hidden_dim,
                output_dim=output_dim,
                resample_steps=20
            )

        if variant_type == 'no_head':
            self.simple_pool = nn.AdaptiveAvgPool1d(1) 
        else:
            self.traj_encoder = TransformerTrajectoryEncoder(
                dim=output_dim,
                depth=3,
                heads=8,
                mlp_dim=output_dim*2,
                use_cls=True
            )

        self.horizon_embed = nn.Embedding(4, output_dim)
        self.head = PredictionHead(input_dim=output_dim, num_classes=num_classes)

    def forward(self, imgs, months, mask, horizon):

        # 1. Encode Visits
        visit_tokens = self.history_encoder(imgs, mask) # [B, T, D]

        # 2. Temporal Processing
        if self.variant_type == 'lstm':
            temporal_out = self.temporal_engine(visit_tokens, mask)
            traj_rep = temporal_out
            mask_resampled = mask 
        else:
            traj_rep, mask_resampled = self.temporal_engine(visit_tokens, months, mask, return_traj=True)

        if self.variant_type == 'no_head':
            pooled = traj_rep.transpose(1, 2)
            if mask_resampled is not None:
                 pooled = pooled * mask_resampled.unsqueeze(1)
            final_embed = pooled.sum(dim=2) / (mask_resampled.sum(dim=1, keepdim=True) + 1e-5)
        else:
            final_embed = self.traj_encoder(traj_rep, mask=mask_resampled)
        h_idx = torch.zeros_like(horizon, dtype=torch.long)
        h_idx[horizon == 6] = 1; h_idx[horizon == 12] = 2; h_idx[horizon == 24] = 3
        h_vec = self.horizon_embed(h_idx)

        logits = self.head(final_embed + h_vec)
        return logits