"""Surrogates and the shared synchronous-machine right-hand side."""
import torch
from torch import nn
from torch.nn import functional as F


def rhs(x, omega_base=314.159):
    theta, omega, ed, eq, rf, vr, efd, pm, psv = x.unbind(-1)
    sin, cos = theta.sin(), theta.cos()
    id_ = (eq - cos) / (0.232 + 0.1)
    iq = (sin - ed) / (0.715 + 0.1)
    pe = ed * id_ + eq * iq + (0.715 - 0.232) * id_ * iq
    vt = ((sin - 0.1 * iq).square() + (cos + 0.1 * id_).square()).sqrt()
    feedback = (0.063 / 0.35) * efd
    return torch.stack((
        omega,
        (omega_base / (2 * 5.06)) * (pm - pe - 2 * omega),
        (-ed + (1.22 - 0.715) * iq) / 1.6,
        (-eq - (1.25 - 0.232) * id_ + efd) / 4.75,
        (-rf + feedback) / 0.35,
        (-vr + 20 * (rf - feedback + 1.095 - vt)) / 0.2,
        (-(1 + 0.098 * (0.55 * efd).exp()) * efd + vr) / 0.314,
        (-pm + psv) / 0.4,
        (-psv + 0.7 - omega / (0.05 * omega_base)) / 0.2,
    ), dim=-1)


class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.ModuleList([nn.Linear(10, 64)] + [nn.Linear(64, 64) for _ in range(3)])
        self.output = nn.Linear(64, 9)

    def forward(self, x, derivative=False):
        if derivative:
            # Only the normalized time input changes along a trajectory.
            first, *rest = self.hidden
            x = first(x).tanh()
            dx = (1 - x.square()) * first.weight[:, 0]
            for layer in rest:
                x = layer(x).tanh()
                dx = (1 - x.square()) * F.linear(dx, layer.weight)
            return self.output(x), F.linear(dx, self.output.weight)
        for layer in self.hidden:
            x = layer(x).tanh()
        return self.output(x)


class SpectralConv1d(nn.Module):
    """Fourier convolution for channel-last inputs shaped [batch, time, channels]."""
    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes, dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B,T,C] -> [B,C,T], then operate on positive-frequency Fourier modes.
        x = x.permute(0, 2, 1)
        x_ft = torch.fft.rfft(x, dim=-1)
        n_freq = x_ft.shape[-1]
        m = min(self.modes, n_freq)
        out_ft = torch.zeros(
            x.shape[0], self.out_channels, n_freq,
            dtype=torch.cfloat, device=x.device
        )
        out_ft[:, :, :m] = torch.einsum(
            "bim,iom->bom", x_ft[:, :, :m], self.weight[:, :, :m]
        )
        out = torch.fft.irfft(out_ft, n=x.shape[-1], dim=-1)
        return out.permute(0, 2, 1)


class FNO1d(nn.Module):
    def __init__(self, in_channels=10, out_channels=9, width=32, modes=32, layers=4, padding=0):
        super().__init__()
        self.padding = padding
        self.lift = nn.Linear(in_channels, width)
        self.spectral = nn.ModuleList(
            [SpectralConv1d(width, width, modes) for _ in range(layers)]
        )
        self.local = nn.ModuleList([nn.Linear(width, width) for _ in range(layers)])
        self.project = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.lift(x)
        if self.padding:
            x = F.pad(x, (0, 0, self.padding, self.padding))
        for spectral, local in zip(self.spectral, self.local):
            x = F.gelu(spectral(x) + local(x))
        if self.padding:
            x = x[:, self.padding:-self.padding]
        return self.project(x)
