"""HeuristicEnhancer extracted from SigAgent/TEST.py.
Standalone operator and original analytical FLOP estimate.
No classifier or dataset is included.
"""
import math
import torch
import torch.nn as nn


class HeuristicEnhancer(nn.Module):
    def __init__(self):
        super().__init__()

        # Non-trainable constants for frozen-CNN inference
        self.register_buffer("fft_cutoff", torch.tensor(0.18))
        self.register_buffer("fft_slope", torch.tensor(20.0))
        self.register_buffer("fft_scale", torch.tensor(0.20))
        self.register_buffer("white_scale", torch.tensor(0.10))
        self.register_buffer("res_scale", torch.tensor(0.20))
        self.register_buffer("eps", torch.tensor(1e-4))

    def robust_normalize(self, x):
        x = x.float()
        mean = x.mean(dim=(-2, -1), keepdim=True)
        centered = x - mean
        power = torch.mean(centered * centered, dim=(-2, -1), keepdim=True)
        std = torch.sqrt(power + 1e-6)
        return torch.tanh(centered / std)

    def temporal_hanning_window(self, x):
        B, C, H, W = x.shape
        win = torch.hann_window(W, device=x.device, dtype=x.dtype)
        win = win.view(1, 1, 1, W)
        return x * win

    def build_frequency_mask(self, H, W, device, dtype):
        fy = torch.linspace(-1.0, 1.0, H, device=device, dtype=dtype)
        fx = torch.linspace(0.0, 1.0, W // 2 + 1, device=device, dtype=dtype)

        fy = fy.view(1, 1, H, 1)
        fx = fx.view(1, 1, 1, W // 2 + 1)

        radius = torch.sqrt(fx * fx + fy * fy)

        cutoff = torch.clamp(self.fft_cutoff.float(), 0.05, 0.45)
        slope = torch.clamp(self.fft_slope.float(), 5.0, 40.0)

        mask = torch.sigmoid((radius - cutoff) * slope)
        return mask

    def fft_highpass_filter(self, x):
        x = x.float()
        B, C, H, W = x.shape

        Xf = torch.fft.rfft2(x, norm="ortho")
        mask = self.build_frequency_mask(H, W, x.device, x.dtype)

        Xf = Xf * mask

        out = torch.fft.irfft2(
            Xf,
            s=(H, W),
            norm="ortho"
        )

        return out

    def covariance_whiten(self, x):
        x = x.float()
        B, C, H, W = x.shape

        flat = x.view(B, C, H * W)

        mean = flat.mean(dim=-1, keepdim=True)
        centered = flat - mean

        cov = torch.matmul(centered, centered.transpose(1, 2))
        cov = cov / float(max(H * W - 1, 1))

        eye = torch.eye(C, device=x.device, dtype=x.dtype).unsqueeze(0)
        cov = cov + self.eps.float() * eye

        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = torch.clamp(eigvals, min=1e-4)

        inv_sqrt = eigvecs @ torch.diag_embed(torch.rsqrt(eigvals)) @ eigvecs.transpose(1, 2)

        white = torch.matmul(inv_sqrt, centered)
        white = white.view(B, C, H, W)
        white = torch.tanh(white)

        return white

    def residual_fusion(self, residual, x_norm, x_fft, x_white):
        fft_correction = x_fft - x_norm
        white_correction = x_white - x_norm

        correction = (
            self.fft_scale.float() * fft_correction
            + self.white_scale.float() * white_correction
        )

        out = residual.float() + self.res_scale.float() * correction
        return out

    def forward(self, x):
        x = x.float()

        x_norm = self.robust_normalize(x)
        x_win = self.temporal_hanning_window(x_norm)

        x_fft = self.fft_highpass_filter(x_win)
        x_white = self.covariance_whiten(x_norm)

        out = self.residual_fusion(
            residual=x,
            x_norm=x_norm,
            x_fft=x_fft,
            x_white=x_white
        )

        return out.float()


def count_params_and_buffers(model):
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    buffers = sum(b.numel() for b in model.buffers())

    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "buffers": buffers,
    }


def estimate_heuristic_flops(B=1, C=3, H=224, W=224):
    """
    Manual FLOPs estimate for HeuristicEnhancer.

    This is an estimate because torch.fft and torch.linalg.eigh are not
    reliably counted by common FLOP profilers.

    Convention:
    - 1 multiply/add/sub/div/sqrt/tanh/sigmoid roughly counted as 1 FLOP each.
    - 2D real FFT is approximated as 5 * N * log2(N) per channel.
    - rfft2 + irfft2 = two FFT-like transforms.
    - 3x3 eigendecomposition cost is tiny compared with FFT and is approximated.
    """
    N = H * W
    Nf = H * (W // 2 + 1)  # rfft2 frequency bins

    # --------------------------------------------------------
    # robust_normalize:
    # mean, subtract, square, mean, sqrt, divide, tanh
    # rough estimate around 7 ops per element
    # --------------------------------------------------------
    flops_robust_norm = B * C * N * 7

    # --------------------------------------------------------
    # temporal_hanning_window:
    # x * window
    # --------------------------------------------------------
    flops_hanning = B * C * N

    # --------------------------------------------------------
    # build_frequency_mask:
    # radius = sqrt(fx^2 + fy^2), sigmoid((radius-cutoff)*slope)
    # only H x (W/2+1), broadcast to channels later
    # rough estimate around 8 ops per frequency bin
    # --------------------------------------------------------
    flops_mask = H * (W // 2 + 1) * 8

    # --------------------------------------------------------
    # FFT high-pass:
    # rfft2 + irfft2 approximate
    # FFT complexity rough: 5 * N * log2(N)
    # Do it for B*C maps and twice.
    # Frequency mask multiply: complex multiply approx 6 FLOPs per bin.
    # --------------------------------------------------------
    fft_one = 5 * N * math.log2(N)
    flops_fft = B * C * 2 * fft_one
    flops_complex_mask = B * C * Nf * 6
    flops_fft_branch = flops_fft + flops_complex_mask + flops_mask

    # --------------------------------------------------------
    # covariance_whiten:
    # flat = (B, C, N), C=3
    # mean/subtract/square-like stats: approx 3 ops per element
    # cov = centered @ centered.T: B * C * C * N multiply-add
    # apply whitening = inv_sqrt @ centered: B * C * C * N multiply-add
    # eig 3x3 is tiny; approximate constant 200 FLOPs per batch
    # tanh: B*C*N
    # --------------------------------------------------------
    flops_cov_stats = B * C * N * 3
    flops_cov_matmul = B * C * C * N * 2
    flops_eigh_3x3 = B * 200
    flops_apply_white = B * C * C * N * 2
    flops_white_tanh = B * C * N
    flops_whitening = (
        flops_cov_stats
        + flops_cov_matmul
        + flops_eigh_3x3
        + flops_apply_white
        + flops_white_tanh
    )

    # --------------------------------------------------------
    # residual_fusion:
    # two corrections, weighted sum, residual add
    # approx 7 ops per element
    # --------------------------------------------------------
    flops_residual = B * C * N * 7

    total_flops = (
        flops_robust_norm
        + flops_hanning
        + flops_fft_branch
        + flops_whitening
        + flops_residual
    )

    return {
        "robust_normalize": flops_robust_norm,
        "hanning_window": flops_hanning,
        "fft_branch": flops_fft_branch,
        "covariance_whitening": flops_whitening,
        "residual_fusion": flops_residual,
        "total_flops": total_flops,
        "total_mflops": total_flops / 1e6,
        "total_gflops": total_flops / 1e9,
    }


if __name__ == "__main__":
    model = HeuristicEnhancer().eval()
    with torch.no_grad():
        x = torch.randn(1, 3, 224, 224)
        y = model(x)
    assert y.shape == x.shape
    assert torch.isfinite(y).all()
    print("Output shape:", tuple(y.shape))
    print(count_params_and_buffers(model))
    print(estimate_heuristic_flops())
