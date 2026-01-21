import torch
import torch.nn as nn


# ==========================================
# 1. Core Utils & Transforms (DOST)
# ==========================================

from ..common import ModuleWrapper, FastDOST2D

# ==========================================
# 2. Complex Neural Modules
# ==========================================

from ..common import ComplexLayerNorm, ComplexLinear

# ==========================================
# 3. 2D Complex Mamba Block
# ==========================================

from ..common import ComplexMambaBlock2D

# ==========================================
# 4. Main Architecture: StockwellMamba
# ==========================================

class StockwellMambaV1Core(nn.Module):
    def __init__(self, img_size: tuple[int, int] = (224, 224), in_chans: int = 3, embed_dim: int = 64, depth: int = 4, state_dim: int = 16):
        super().__init__()
        self.img_size = img_size
                
        # 1. Embedding (Project channels -> embed_dim)
        # DOST output is (B, in_chans, H, W). We treat (H, W) as spatial grid
        self.embedding = ComplexLinear(in_chans, embed_dim)
        
        # 2. Positional Encoding (Complex learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, embed_dim, img_size[0], img_size[1], dtype=torch.complex64))
        
        # 3. Backbone (SFB)
        self.layers = nn.ModuleList()

        for _ in range(depth):
            self.layers.append(ComplexMambaBlock2D(embed_dim, state_dim))
        
        # 4. Output Projection
        self.output_proj = ComplexLinear(embed_dim, in_chans)
        
        # Final Norm
        self.final_norm = ComplexLayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        """
        Input: x (B, C, H, W) Complex
        Output: out (B, C, H, W) Complex
        """
                
        # B. Embedding
        # Permute to (B, H, W, C) for Linear layer. then project to (B, H, W, D)
        x_compl_emb: torch.Tensor = self.embedding(x.permute(0, 2, 3, 1))
        
        # Add Positional Embedding (permute pos_embed to match), then reshape back to (B, D, H, W) for blocks
        x_emb: torch.Tensor = (x_compl_emb + self.pos_embed.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        
        # C. Processing Layers
        for layer in self.layers:
            x_emb = layer(x_emb)
        
        # D. Output Projection
        x_emb = x_emb.permute(0, 2, 3, 1) # (B, H, W, D)
        x_emb = self.final_norm(x_emb)
        x_out: torch.Tensor = self.output_proj(x_emb)   # (B, H, W, C)
        x_out = x_out.permute(0, 3, 1, 2) # (B, C, H, W)
        
        return x_out

class StockwellMambaV1(ModuleWrapper[FastDOST2D, StockwellMambaV1Core]):
    def __init__(self, img_size: tuple[int, int] = (224, 224), in_chans: int = 3, embed_dim: int = 64, depth: int = 4, state_dim: int = 16):
        super().__init__(FastDOST2D(img_size), StockwellMambaV1Core(img_size,in_chans,embed_dim,depth,state_dim))
    """
    Input: x (B, C, H, W) Real Image
    Output: out (B, C, H, W) Real Reconstructed/Modified Image
    """