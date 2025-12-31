import torch
import torch.nn as nn

from .History_encoder import HistoryEncoder
from .NeuralCDE import NeuralCDE
from .transformer_head import TransformerTrajectoryEncoder, PredictionHead


class AlzheimerPredictor(nn.Module):
    def __init__(self,
                 embedding_dim=512,   
                 hidden_dim=256,
                 output_dim=256,      
                 num_classes=3,
                 num_transformer_layers=2,
                 traj_depth=3,
                 traj_heads=8,
                 dropout=0.3):
        
        super().__init__()

        self.history_encoder = HistoryEncoder(
            embedding_dim=embedding_dim,
            cnn_feat_dim=256,
            num_transformer_layers=2,
            num_heads=8,
            dropout=0.1,
            pretrained_backbone=True,
            device='cpu'  
        )

        self.neural_cde = NeuralCDE(
            input_dim=embedding_dim,   
            hidden_dim=hidden_dim,
            output_dim=output_dim,
            resample_steps=20,
            solver_method='rk4',
            use_adjoint=False
        )

        self.traj_encoder = TransformerTrajectoryEncoder(
            dim=output_dim,
            depth=traj_depth,
            heads=traj_heads,
            mlp_dim=output_dim * 2,
            dropout=dropout,
            use_cls=True,
            attn_pool=False,
            max_len=128,
            prenorm=True
        )

        self.horizon_embed = nn.Embedding(4, output_dim)  

        self.head = PredictionHead(
            input_dim=output_dim,
            num_classes=num_classes,
            dropout=dropout
        )

    def forward(self, imgs, months, mask, horizon):

        visit_tokens = self.history_encoder(imgs, mask)  
        traj_readout, mask_resampled = self.neural_cde(visit_tokens, months, mask, return_traj=True)  
        traj_refined = self.traj_encoder(traj_readout, mask=mask_resampled)  

        horizon_idx = torch.zeros_like(horizon, dtype=torch.long)
        horizon_idx[horizon == 6] = 1
        horizon_idx[horizon == 12] = 2
        horizon_idx[horizon == 24] = 3
        horizon_vec = self.horizon_embed(horizon_idx)  

        combined = traj_refined + horizon_vec  

        logits = self.head(combined)  
        return logits

if __name__ == "__main__":
    B, T = 2, 5
    imgs = torch.randn(B, T, 3, 256, 256)
    months = torch.tensor([[0., 6., 12., 24., 36.],
                           [0., 6., 12., 18., 24.]], dtype=torch.float32)
    mask = torch.tensor([[1, 1, 1, 1, 1],
                         [1, 1, 1, 1, 1]], dtype=torch.bool)
    horizon = torch.tensor([6, 24], dtype=torch.long)  

    model = AlzheimerPredictor()
    logits = model(imgs, months, mask, horizon)

    print("Input imgs :", imgs.shape)    
    print("Months     :", months.shape)   
    print("Mask       :", mask.shape)     
    print("Horizon    :", horizon)        
    print("Logits     :", logits.shape)   
