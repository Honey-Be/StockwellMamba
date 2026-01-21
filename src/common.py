from typing import Generic, Literal, TypedDict, Union, final, override
import torch
import torch.nn as nn
import math
import torch.nn.functional as F
from abc import ABC, abstractmethod

# ==========================================
# 1. Core Utils & Transforms (DOST)
# ==========================================

class Band(TypedDict):
    start: int
    end: int
    beta: int
    nu: int

class Partition(TypedDict):
    h_slice: slice
    w_slice: slice
    h_beta: int
    w_beta: int
    h_start: int
    w_start: int

class DyadicIndexGenerator:
    """
    Generate indices and bandwidths for Dyadic partitioning of the frequency spectrum.
    Assumes N is a power of 2.
    """
    def __init__(self, N):
        self.N = N
        self.bands = self._generate_bands(N)

    def _generate_bands(self, N: int) -> list[Band]:
        # DOST Dyadic Partitioning Strategy
        bands: list[Band] = []
        center = N // 2
        
        # 1. DC & Low Freqs
        bands.append({'start': center, 'end': center+1, 'beta': 1}) # DC
        bands.append({'start': center+1, 'end': center+2, 'beta': 1}) # +1
        bands.append({'start': center-1, 'end': center, 'beta': 1}) # -1
        
        # 2. Positive Frequencies
        # Partition pattern: 1, 2, 4, 8,...
        # p ranges from 1 to log2(N/2) - 1
        num_levels = int(math.log2(N)) - 1
        
        # Positive
        curr = center + 2
        for p in range(1, num_levels):
            beta = 2 ** p
            bands.append({'start': curr, 'end': curr + beta, 'beta': beta})
            curr += beta
            
        # Negative
        curr = center - 1
        for p in range(1, num_levels):
            beta = 2 ** p
            bands.append({'start': curr - beta, 'end': curr, 'beta': beta})
            curr -= beta
            
        return bands

    def get_2d_partitions(self, H, W) -> list[Partition]:
        """
        Generates 2D partitions by taking the Cartesian product of 1D bands.
        Returns a list of dictionaries defining rectangular regions in Frequency domain.
        """
        h_bands = self._generate_bands(H)
        w_bands = self._generate_bands(W)
        
        partitions: list[Partition] = []
        for hb in h_bands:
            for wb in w_bands:
                partitions.append({
                    'h_slice': slice(hb['start'], hb['end']),
                    'w_slice': slice(wb['start'], wb['end']),
                    'h_beta': hb['beta'],
                    'w_beta': wb['beta'],
                    # Phase correction depends on relative indices
                    'h_start': hb['start'],
                    'w_start': wb['start']
                })
        return partitions

class BijectiveTensorMorphism(nn.Module, ABC):
    @abstractmethod
    def transform(self, x: torch.Tensor) -> torch.Tensor:
        pass

    @abstractmethod
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        pass

    @final
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.transform(x)

class ModuleWrapper[M: BijectiveTensorMorphism, C: nn.Module](nn.Module):
    def __init__(self, morphism: M, core: C):
        super().__init__()
        self.morphism: M = morphism
        self.core: C = core
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_freq: torch.Tensor = self.morphism(x)
        x_out: torch.Tensor = self.core(x_freq)
        x_recon: torch.Tensor = self.morphism.inverse(x_out)

        return x + x_recon

class FastDOST2D(BijectiveTensorMorphism):
    def __init__(self, img_size: tuple[int, int]):
        super().__init__()
        self.H, self.W = img_size
        self.indexer = DyadicIndexGenerator(self.H) # Assuming square or H for simplicity
        # Pre-compute partitions to save time during forward pass
        self.partitions = self.indexer.get_2d_partitions(self.H, self.W)
        
        # Pre-compute phase correction maps could be optimized further, 
        # but we compute on-the-fly or cache properly in a full implementation.
    
    @final
    @override
    def transform(self, x: torch.Tensor) -> torch.Tensor:
        """
        [Forward Pass]
        Image (Real) -> Global FFT -> Partition -> Local IFFT -> Phase Corr -> DOST Coeffs
        """
        # 1. Global 2D FFT & Shift
        X_f: torch.Tensor = torch.fft.fft2(x)
        X_f_shifted: torch.Tensor = torch.fft.fftshift(X_f, dim=(-2, -1))
        
        dost_coeffs = torch.zeros_like(X_f_shifted, dtype=torch.complex64)
        
        for p in self.partitions:
            # Extract Frequency Block
            block: torch.Tensor = X_f_shifted[..., p['h_slice'], p['w_slice']]
            
            # Local IFFT (Transformation to Space-Frequency Time domain)
            # norm='ortho' ensures unitarity
            time_block: torch.Tensor = torch.fft.ifft2(block, norm="ortho")
            
            # Phase Correction generation
            h_beta, w_beta = p['h_beta'], p['w_beta']
            # Create relative tau indices
            tau_y = torch.arange(h_beta, device=x.device).view(-1, 1)
            tau_x = torch.arange(w_beta, device=x.device).view(1, -1)
            
            # e^(-i * pi * (tau_x + tau_y)) pattern for phase alignment
            phase_corr = torch.exp(-1j * math.pi * (tau_y + tau_x))
            
            # Apply Correction
            dost_block: torch.Tensor = time_block * phase_corr
            
            # Store
            dost_coeffs[..., p['h_slice'], p['w_slice']] = dost_block
            
        return dost_coeffs
    
    @final
    @override
    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        """
        [Inverse Pass]
        DOST Coeffs -> Inverse Phase Corr -> Local FFT -> Spectrum Assembly -> Global IFFT -> Image
        """
        # Initialize empty spectrum container
        X_f_recon = torch.zeros_like(y)
        
        for p in self.partitions:
            # Extract DOST coefficients
            dost_block = y[..., p['h_slice'], p['w_slice']]
            
            # Generate Inverse Phase Correction (Conjugate)
            h_beta, w_beta = p['h_beta'], p['w_beta']
            tau_y = torch.arange(h_beta, device=y.device).view(-1, 1)
            tau_x = torch.arange(w_beta, device=y.device).view(1, -1)
            
            # e^(+i * pi *...) : Conjugate of forward phase term
            phase_corr_inv = torch.exp(1j * math.pi * (tau_y + tau_x))
            
            # Remove phase shift
            time_block = dost_block * phase_corr_inv
            
            # Local FFT to return to frequency domain
            # Pair with forward's ifft(norm='ortho')
            freq_block: torch.Tensor = torch.fft.fft2(time_block, norm="ortho")
            
            # Assemble into global spectrum
            X_f_recon[..., p['h_slice'], p['w_slice']] = freq_block
            
        # Global Inverse Shift & IFFT
        X_f_unshifted: torch.Tensor = torch.fft.ifftshift(X_f_recon, dim=(-2, -1))
        x_recon: torch.Tensor = torch.fft.ifft2(X_f_unshifted)
        
        # Return real part (assuming input was real image)
        return x_recon.real
    
# ==========================================
# 2. Complex Neural Modules
# ==========================================

class ComplexLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias=True):
        super().__init__()
        self.fc_real = nn.Linear(in_features, out_features, bias=bias)
        self.fc_imag = nn.Linear(in_features, out_features, bias=bias)
        
    def forward(self, z: torch.Tensor):
        # z: (..., in_features) complex
        xr, xi = z.real, z.imag
        # (A+iB)(x+iy) = (Ax - By) + i(Ay + Bx)
        real_out: torch.Tensor = self.fc_real(xr) - self.fc_imag(xi)
        imag_out: torch.Tensor = self.fc_real(xi) + self.fc_imag(xr)
        return torch.complex(real_out, imag_out)

class ComplexLayerNorm(nn.Module):
    """
    Complex Layer Normalization.
    Normalizes a complex tensor to have zero mean and unit variance magnitude.
    """
    def __init__(self, *normalized_shape: int, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(normalized_shape, dtype=torch.complex64))
        self.beta = nn.Parameter(torch.zeros(normalized_shape, dtype=torch.complex64))

    def forward(self, z: torch.Tensor):
        # z shape: (B,..., D)
        # Mean across feature dim
        mean = z.mean(dim=-1, keepdim=True)
        z_centered = z - mean
        
        # Variance = E[|z - mean|^2] = E[real^2 + imag^2]
        var = (z_centered.real.square() + z_centered.imag.square()).mean(dim=-1, keepdim=True)
        std = torch.sqrt(var + self.eps)
        
        z_norm = z_centered / std
        return z_norm * self.gamma + self.beta

class ComplexGGLU(nn.Module):
    """
    Complex Gaussian-Gated Linear Unit
    f(z) = z * (1 - exp(-(alpha * |z|^2 + beta)))
    """
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, 1, 1, channels)) # (B, H, W, C) layout support
        self.beta_param = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, z: torch.Tensor):
        # z: (B, H, W, C)
        mag_sq = z.real.square() + z.imag.square()
        alpha = F.softplus(self.alpha)
        beta = F.softplus(self.beta_param)
        
        gate = 1 - torch.exp(-(alpha * mag_sq + beta))
        return z * gate
    
# ==========================================
# 3. 2D Complex Mamba Block
# ==========================================
class ComplexSelectiveScan2D(nn.Module):
    def __init__(self, d_model: int, d_state: int =16, dt_rank: Union[int, Literal["auto"]]="auto"):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.dt_rank: int = math.ceil(d_model / 16) if dt_rank == "auto" else dt_rank

        # Learnable Parameters (Complex)
        # A: (D, N)
        A_real = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_model, 1)
        self.A_log = nn.Parameter(torch.log(A_real)) # Real decay part
        self.A_imag = nn.Parameter(torch.randn(d_model, d_state)) # Imaginary rotation part
        
        self.D = nn.Parameter(torch.ones(d_model, dtype=torch.complex64))

        # Projections for dt, B, C
        # Input to these is [x.real, x.imag] -> 2*D
        self.x_proj = nn.Linear(d_model * 2, self.dt_rank + d_state * 4, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_model, bias=True)

    def forward(self, x: torch.Tensor):
        """
        x: (B, L, D) Complex input sequence
        """
        B, L, D = x.shape
        device = x.device
        
        # 1. Parameter Projection
        x_dbl: torch.Tensor = torch.cat([x.real, x.imag], dim=-1) # (B, L, 2D)
        
        proj_out: torch.Tensor = self.x_proj(x_dbl)
        dt_in, B_re, B_im, C_re, C_im = torch.split(
            proj_out, 
            [self.dt_rank, self.d_state, self.d_state, self.d_state, self.d_state], 
            dim=-1
        )
        
        dt: torch.Tensor = F.softplus(self.dt_proj(dt_in)) # (B, L, D) real timescale
        
        # Construct complex B, C, A
        Bc: torch.Tensor = torch.complex(B_re, B_im) # (B, L, N)
        Cc: torch.Tensor = torch.complex(C_re, C_im) # (B, L, N)
        
        # A = -exp(A_log) + i*A_imag
        # Negative real part ensures stability
        Ac: torch.Tensor = -torch.exp(self.A_log) + 1j * self.A_imag # (D, N)
        
        # 2. Sequential Scan (Prototype)
        # In production, use associative_scan kernel
        h: torch.Tensor = torch.zeros(B, D, self.d_state, dtype=torch.complex64, device=device)
        ys: list[torch.Tensor] = []
        
        # This loop is the bottleneck. 
        # Optimized version requires CUDA kernel or torch.func.associative_scan
        for t in range(L):
            xt = x[:, t, :] # (B, D)
            dt_t = dt[:, t, :].unsqueeze(-1) # (B, D, 1)
            
            # Discretization: ZOH
            # dA = exp(A * dt)
            dA = torch.exp(Ac * dt_t) # (B, D, N)
            # dB = (1/A)*(exp(A*dt)-1) * B  ~= dt * B for small dt
            dB = dt_t * Bc[:, t, :].unsqueeze(1) # (B, D, N)
            
            # Update: h = dA * h + dB * x
            h = dA * h + dB * xt.unsqueeze(-1)
            
            # Output: y = C * h
            # Sum over state dimension N
            Ct: torch.Tensor = Cc[:, t, :].unsqueeze(1) # (B, 1, N)
            yt: torch.Tensor = (h * Ct).sum(dim=-1) # (B, D)
            ys.append(yt)
            
        y = torch.stack(ys, dim=1) # (B, L, D)
        
        # 3. Residual D
        y = y + x * self.D
        return y

class ComplexMambaBlock2D(nn.Module):
    def __init__(self, dim: int, d_state: int =16):
        super().__init__()
        self.norm = ComplexLayerNorm(dim)
        self.scan = ComplexSelectiveScan2D(dim, d_state)
        self.proj = ComplexLinear(dim, dim)
        self.act = ComplexGGLU(dim)

    def forward(self, x: torch.Tensor):
        # x: (B, C, H, W) from embedding
        B, C, H, W = x.shape
        residual = x
        
        # 1. Permute to (B, H, W, C) for scanning
        x = x.permute(0, 2, 3, 1) 
        x = self.norm(x)
        
        # 2. 4-Directional Scan
        # Flatten differently for each direction
        # Direction 1: Forward
        scan_1 = x.reshape(B, H*W, C)
        out_1: torch.Tensor = self.scan(scan_1).reshape(B, H, W, C)
        
        # Direction 2: Backward
        scan_2 = x.reshape(B, H*W, C).flip([1])
        out_2: torch.Tensor = self.scan(scan_2).flip([1]).reshape(B, H, W, C)
        
        # Direction 3: Transpose Forward
        scan_3 = x.transpose(1, 2).reshape(B, H*W, C)
        out_3: torch.Tensor = self.scan(scan_3).reshape(B, W, H, C).transpose(1, 2)
        
        # Direction 4: Transpose Backward
        scan_4 = x.transpose(1, 2).reshape(B, H*W, C).flip([1])
        out_4: torch.Tensor = self.scan(scan_4).flip([1]).reshape(B, W, H, C).transpose(1, 2)
        
        # Merge
        out_sum = out_1 + out_2 + out_3 + out_4
        
        # 3. Activation & Projection, then Permute back & Residual
        y: torch.Tensor = self.proj(self.act(out_sum)).permute(0, 3, 1, 2)
        return y + residual