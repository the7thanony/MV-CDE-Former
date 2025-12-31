import torch
import torch.nn as nn
from .Visit_encoder import MultiViewVisitEncoder   


class HistoryEncoder(nn.Module):
    def __init__(self, embedding_dim=512, cnn_feat_dim=256,
                 num_transformer_layers=2, num_heads=8,
                 dropout=0.1, pretrained_backbone=True, device="cpu"):
        super().__init__()
        self.visit_encoder = MultiViewVisitEncoder(
            embedding_dim=embedding_dim,
            cnn_feat_dim=cnn_feat_dim,
            num_transformer_layers=num_transformer_layers,
            num_heads=num_heads,
            dropout=dropout,
            pretrained_backbone=pretrained_backbone,
            device=device
        )

    def forward(self, imgs, mask=None):

        B, T, C, H, W = imgs.shape
        assert C == 3, f"Expected 3 views per visit, got {C}"

        flat_imgs = imgs.reshape(B * T, C, H, W)

        flat_embeddings = self.visit_encoder(flat_imgs)  

        embeddings = flat_embeddings.view(B, T, -1)

        if mask is not None:
            embeddings = embeddings * mask.unsqueeze(-1)  

        return embeddings

if __name__ == "__main__":
    dummy_imgs = torch.randn(2, 4, 3, 256, 256)
    dummy_mask = torch.tensor([[1, 1, 1, 1],
                               [1, 1, 0, 0]], dtype=torch.bool)

    model = HistoryEncoder(embedding_dim=512, cnn_feat_dim=256,
                           num_transformer_layers=2, num_heads=8,
                           pretrained_backbone=False)  
    out = model(dummy_imgs, dummy_mask)

    print("Input shape :", dummy_imgs.shape)   
    print("Mask shape  :", dummy_mask.shape)   
    print("Output shape:", out.shape)          
