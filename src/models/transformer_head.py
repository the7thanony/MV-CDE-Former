import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class AddPositionalEmbedding(nn.Module):
    def __init__(self, dim, max_len=256):
        super().__init__()
        self.dim = dim
        self.max_len = max_len
        self.pos_emb = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)

    def forward(self, x):
        S = x.size(1)
        if S > self.max_len:
            pos = F.interpolate(self.pos_emb.permute(0, 2, 1), size=S, mode='linear', align_corners=False)
            pos = pos.permute(0, 2, 1)
        else:
            pos = self.pos_emb[:, :S, :]
        return x + pos


class TransformerTrajectoryEncoder(nn.Module):
    def __init__(self,
                 dim=256,
                 depth=3,
                 heads=8,
                 mlp_dim=512,
                 dropout=0.1,
                 use_cls=True,
                 attn_pool=False,
                 max_len=128,
                 prenorm=True):
        
        super().__init__()
        self.dim = dim
        self.use_cls = use_cls
        self.attn_pool = attn_pool
        self.prenorm = prenorm

        self.pos_emb = AddPositionalEmbedding(dim, max_len=max_len)

        if use_cls:
            self.cls_token = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

        encoder_layers = []
        for _ in range(depth):

            layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=mlp_dim,
                dropout=dropout,
                activation='gelu',
                batch_first=True
            )
            encoder_layers.append(layer)
        self.transformer = nn.TransformerEncoder(nn.ModuleList(encoder_layers)[0], num_layers=depth) \
            if depth == 1 else nn.TransformerEncoder(nn.ModuleList(encoder_layers)[0], num_layers=depth)

        if attn_pool:
            self.pool_q = nn.Parameter(torch.randn(1, 1, dim) * 0.02)  # global query
            self.pool_proj = nn.Linear(dim, dim)

        self.ln_out = nn.LayerNorm(dim)

    def forward(self, x, mask=None):

        if x.ndim == 2:
            x = x.unsqueeze(1)  

        B, S, D = x.shape
        assert D == self.dim, f"Expected dim={self.dim}, got {D}"

        device = x.device

        x = self.pos_emb(x)  
        if self.use_cls:
            cls = self.cls_token.expand(B, -1, -1)  
            x = torch.cat([cls, x], dim=1)          
            if mask is not None:
                mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=device), mask], dim=1)

        src_key_padding_mask = None
        if mask is not None:
            src_key_padding_mask = ~mask  

        out = self.transformer(x, src_key_padding_mask=src_key_padding_mask) 

        if self.use_cls:
            emb = out[:, 0, :]  
        elif self.attn_pool:
            q = self.pool_q.expand(B, -1, -1)  
            scores = (q @ out.transpose(1, 2)) / math.sqrt(self.dim)  
            if src_key_padding_mask is not None:
                mask_float = (~src_key_padding_mask).to(out.dtype)  
                scores = scores.masked_fill((1 - mask_float).bool().unsqueeze(1), float('-inf'))
            attn = torch.softmax(scores, dim=-1)  
            pooled = attn @ out  
            emb = self.pool_proj(pooled[:, 0, :])  
        else:
            if mask is not None:
                valid = mask.to(out.dtype).unsqueeze(-1)  
                summed = (out * valid).sum(dim=1)
                denom = valid.sum(dim=1).clamp(min=1.0)
                emb = summed / denom
            else:
                emb = out.mean(dim=1)

        emb = self.ln_out(emb)
        return emb


class PredictionHead(nn.Module):
    def __init__(self, input_dim=256, num_classes=3, dropout=0.3):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, max(128, input_dim // 2)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(128, input_dim // 2), max(64, input_dim // 4)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(64, input_dim // 4), num_classes)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.norm(x)
        return self.mlp(x)

if __name__ == "__main__":
    B, S, D = 4, 20, 256
    x = torch.randn(B, S, D)
    mask = torch.ones(B, S, dtype=torch.bool)
    transformer = TransformerTrajectoryEncoder(dim=D, depth=3, heads=8, mlp_dim=512, dropout=0.1, use_cls=True, attn_pool=False, max_len=128)
    head = PredictionHead(input_dim=D, num_classes=3, dropout=0.3)

    emb = transformer(x, mask=mask)  
    logits = head(emb)               

    print("Input:", x.shape)
    print("Embedding:", emb.shape)
    print("Logits:", logits.shape)

    y = torch.randn(B, D)
    emb2 = transformer(y)            
    print("Single-vector embedding:", emb2.shape)
