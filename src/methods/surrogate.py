import warnings

import torch
import torch.nn as nn


class FiLM(nn.Module):
    """Условная модуляция по (доза, дефокус)."""
    def __init__(self, ch, cond=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond, 32), nn.SiLU(), nn.Linear(32, 2 * ch))

    def forward(self, x, c):
        g, b = self.net(c).chunk(2, dim=1)
        return x * (1 + g[..., None, None]) + b[..., None, None]


class GrayBoxLitho(nn.Module):
    """physics_core — дифференцируемая SOCS (заморожена или нет);
    residual — CNN, обучается на невязке физики."""
    def __init__(self, physics_core, ch=32, freeze_physics=True):
        super().__init__()
        self.core = physics_core
        if freeze_physics:
            for p in self.core.parameters():
                p.requires_grad_(False)
        self.enc = nn.Sequential(nn.Conv2d(2, ch, 3, padding=1), nn.SiLU(),
                                 nn.Conv2d(ch, ch, 3, padding=1), nn.SiLU())
        self.film = FiLM(ch)
        self.dec = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, mask, dose, defocus):
        with torch.set_grad_enabled(
            not all(not p.requires_grad for p in self.core.parameters())):
            I = self.core(mask, defocus)
        I = I * dose[..., None, None]
        h = self.enc(torch.cat([mask, I], dim=1))
        h = self.film(h, torch.stack([dose, defocus], dim=1))
        return self.dec(h)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    num = 2 * (p * target).sum(dim=(1, 2, 3)) + eps
    den = p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps
    return (1 - num / den).mean()


def loss_fn(logits, target, w_dice=0.5):
    return (1 - w_dice) * nn.functional.binary_cross_entropy_with_logits(
        logits, target) + w_dice * dice_loss(logits, target)


def ood_split(mask_types):
    """Обязательный протокол: обучение на OPC-масках, тест на не-OPC и обратно."""
    return {"train": [i for i, t in enumerate(mask_types) if t.startswith("OPC")],
            "test_ood": [i for i, t in enumerate(mask_types) if not t.startswith("OPC")]}


class SocsCore(torch.nn.Module):
    """Обёртка SOCS под интерфейс GrayBoxLitho: (mask, defocus) -> (B,1,H,W).

    Явные ограничения: ядра зафиксированы при расчётном фокусе, defocus
    игнорируется с однократным предупреждением; dtype по умолчанию
    float64/complex128, как в оптическом ядре; интенсивность НЕ нормируется
    на сумму kappa (как в optics.aerial_socs)."""
    def __init__(self, J, P0, Q=11, dtype="float64"):
        super().__init__()
        from core.optics import socs_kernels
        k, p = socs_kernels(J, P0, Q)
        if dtype == "float64":
            self.register_buffer("kappa", k.real().to(torch.float64))
            self.register_buffer("phi", p.to(torch.complex128))
        elif dtype == "float32":
            self.register_buffer("kappa", k.real().to(torch.float32))
            self.register_buffer("phi", p.to(torch.complex64))
        else:
            raise ValueError(f"dtype: 'float64' | 'float32', не {dtype!r}")
        self._defocus_warned = False

    def forward(self, mask, defocus=None):
        if defocus is not None and not self._defocus_warned:
            warnings.warn("SocsCore: ядра зафиксированы при расчётном фокусе, "
                          "defocus игнорируется; кондиционирование по фокусу "
                          "для этого ядра бессмысленно",
                          UserWarning, stacklevel=2)
            self._defocus_warned = True
        O = torch.fft.fftshift(torch.fft.fft2(mask.to(self.phi.dtype)))
        I = 0
        for q in range(self.kappa.shape[0]):
            fld = torch.fft.ifft2(torch.fft.ifftshift(self.phi[q] * O))
            I = I + self.kappa[q] * fld.abs() ** 2
        return I