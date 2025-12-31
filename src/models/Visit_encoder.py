import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class TransformerBlock(nn.Module):
    def __init__(self, dim, heads=8, mlp_dim=512, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=heads,
                                          dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x

def build_cnn_backbone(out_dim=256, pretrained=True, device='cpu'):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    base = models.resnet18(weights=weights)

    old_conv = base.conv1  
    in_channels = 1
    new_conv = nn.Conv2d(in_channels=in_channels,
                         out_channels=old_conv.out_channels,
                         kernel_size=old_conv.kernel_size,
                         stride=old_conv.stride,
                         padding=old_conv.padding,
                         bias=(old_conv.bias is not None))

    if pretrained:
        with torch.no_grad():
            w = old_conv.weight.data  
            w_mean = w.mean(dim=1, keepdim=True)  
            new_conv.weight.data.copy_(w_mean)
            if old_conv.bias is not None:
                new_conv.bias.data.copy_(old_conv.bias.data)

    base.conv1 = new_conv
    modules = list(base.children())[:-2]  
    cnn = nn.Sequential(*modules)
    proj = nn.Conv2d(512, out_dim, kernel_size=1, bias=False)

    model = nn.Sequential(cnn, proj)

class MultiViewVisitEncoder(nn.Module):
    def __init__(self, embedding_dim=512, cnn_feat_dim=256,
                 num_transformer_layers=2, num_heads=8, dropout=0.1,
                 pretrained_backbone=True, device='cpu'):
        super().__init__()
        self.device = device

        self.cnn = build_cnn_backbone(out_dim=cnn_feat_dim, pretrained=pretrained_backbone, device=device)

        self.transformer = nn.ModuleList([
            TransformerBlock(dim=cnn_feat_dim, heads=max(1, num_heads//2),
                             mlp_dim=cnn_feat_dim*2, dropout=dropout)
            for _ in range(num_transformer_layers)
        ])

        self.view_fusion = nn.MultiheadAttention(embed_dim=cnn_feat_dim,
                                                 num_heads=max(1, num_heads//2),
                                                 batch_first=True)

        self.fc = nn.Sequential(
            nn.Linear(cnn_feat_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.GELU()
        )


    def forward_single_view(self, x):

        feats = self.cnn(x)                     
        B, C, Hf, Wf = feats.shape
        tokens = feats.flatten(2).permute(0, 2, 1)  

        for layer in self.transformer:
            tokens = layer(tokens)  

        pooled = tokens.mean(dim=1)  
        return pooled

    def forward(self, x):

        assert x.ndim == 4 and x.size(1) == 3, f"Expected input [B,3,H,W], got {x.shape}"

        views = []
        for i in range(3):
            view_i = x[:, i:i+1, :, :].contiguous()  
            emb_i = self.forward_single_view(view_i)  
            views.append(emb_i)
        views_stack = torch.stack(views, dim=1)

        fused, _ = self.view_fusion(views_stack, views_stack, views_stack)  
        fused = fused.mean(dim=1)  

        out = self.fc(fused)  
        return out

if __name__ == "__main__":
    
    dummy = torch.randn(2, 3, 256, 256)
    encoder = MultiViewVisitEncoder(embedding_dim=512, cnn_feat_dim=256,
                                    num_transformer_layers=2, num_heads=8,
                                    pretrained_backbone=True)
    out = encoder(dummy)
    print("Input shape:", dummy.shape)
    print("Output shape:", out.shape)  
