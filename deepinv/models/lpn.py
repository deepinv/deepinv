# Code adapted from:
# https://github.com/johertrich/LearnedRegularizers
# "Learning Regularization Functionals for Inverse Problems: A Comparative Study"
# https://github.com/ZhenghanFang/learned-proximal-networks
# "What's in a Prior? Learned Proximal Networks for Inverse Problems"
from __future__ import annotations

import warnings
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .base import Denoiser
from .utils import load_state_dict_from_url


class LPN(Denoiser):
    r"""Learned proximal network (LPN).

    This model is from :footcite:t:`fang2024whats`. Its network architecture is guaranteed
    to parameterize a proximal operator :math:`\operatorname{prox}_{R_\theta}`,
    and allows evaluation of the learned prior :math:`R_\theta`
    at arbitrary inputs via :meth:`prior`. Specifically, it computes the gradient of an
    input-convex neural network (ICNN).

    The network operates on 64x64 patches; other image sizes are processed
    using overlapping patches.
    Two pretrained checkpoints are available through ``pretrained``: one
    trained on grayscale natural images (BSD) and one on CT images (LoDoPaB).
    Both were trained with Gaussian noise of standard deviation 0.1.
    See :footcite:t:`hertrich2026learning` for more details of the pretrained checkpoints.

    :param int in_channels: Input channels. Default: 1.
    :param int hidden_channels: Hidden channels. Default: 256.
    :param float beta: Beta value in :class:`torch.nn.Softplus`.
        Default: 100.
    :param float alpha: Positive coefficient of the potential's quadratic
        term :math:`\alpha\|x\|^2`. See :footcite:p:`fang2024whats` for details.
        Default: 1e-6.
    :param int stride: Stride between overlapping patches, ignored for exact
        64x64 inputs. Must be a positive divisor of 64. Default: 32.
    :param str, pathlib.Path, None pretrained: ``"bsd"`` for natural images,
        ``"ct"`` for LoDoPaB CT, a local checkpoint path,
        or ``None`` for random initialization.
    :param torch.device, str device: Device on which to place the model.

    .. note::

        LPN expects inputs on the ``[0,1]`` intensity scale, consistent with
        DeepInverse's :class:`denoiser convention <deepinv.models.Denoiser>`.
        Internally, it converts the input to ``[-1,1]`` to match the pretrained
        checkpoint.

        ``sigma`` in :meth:`forward` is ignored: the checkpoints provide a
        fixed proximal map, not arbitrary ``prox_{gamma R}``. Use
        ``deepinv.optim.PnP(denoiser=model)`` in reconstruction algorithms.

    .. warning::

        Call :meth:`zero_clip_weights` after each optimizer step when training,
        to preserve convexity of the potential and the proximal-operator guarantee.
    """

    _revision = "a0ad372f063df2dd6aa8a5487904e7ab6d20a785"
    _weights: ClassVar[dict[str, tuple[str, str]]] = {
        "bsd": (
            "BSD",
            "b779a5e8406087847161dc565940396400553ad4d4c4ba4703ec4634147a3305",
        ),
        "ct": (
            "LoDoPaB",
            "1cee9ccf16a011153a6f4a3daf5bf6eeb07982289404b7e9c9352444f336b1e9",
        ),
    }

    def __init__(
        self,
        in_channels: int = 1,
        hidden_channels: int = 256,
        beta: float = 100.0,
        alpha: float = 1e-6,
        stride: int = 32,
        pretrained: str | Path | None = "bsd",
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        name = str(pretrained)
        if name in self._weights:
            if (in_channels, hidden_channels, beta, alpha) != (1, 256, 100.0, 1e-6):
                warnings.warn(
                    f"Pretrained LPN '{name}' overrides architecture parameters: "
                    "in_channels=1, hidden_channels=256, beta=100.0, alpha=1e-6.",
                    stacklevel=2,
                )
            in_channels, hidden_channels, beta, alpha = 1, 256, 100.0, 1e-6
        if not (beta > 0 and alpha > 0):
            raise ValueError("beta and alpha must be positive.")
        if not isinstance(stride, int) or stride <= 0 or 64 % stride:
            raise ValueError("stride must be a positive divisor of 64.")
        self.stride = stride
        self.in_channels = in_channels
        self.alpha = alpha
        hidden = hidden_channels
        self.lin = nn.ModuleList(
            [
                nn.Conv2d(in_channels, hidden, 3, padding=1),
                *[
                    nn.Conv2d(hidden, hidden, 3, stride=s, padding=1, bias=False)
                    for s in (2, 1, 2, 1, 2)
                ],
                nn.Conv2d(hidden, 64, 8, bias=False),
                nn.Conv2d(64, 1, 1),
            ]
        )
        self.res = nn.ModuleList(
            [
                nn.Conv2d(in_channels, hidden, 3, stride=s, padding=1)
                for s in (2, 1, 2, 1, 2)
            ]
            + [nn.Conv2d(in_channels, 64, 8)]
        )
        self.act = nn.Softplus(beta=beta)
        with torch.no_grad():
            for layer in self.lin[1:]:
                layer.weight.normal_(-10, 0.1).exp_()

        if pretrained is not None:
            if name in self._weights:
                dataset, digest = self._weights[name]
                url = (
                    "https://raw.githubusercontent.com/johertrich/LearnedRegularizers/"
                    f"{self._revision}/weights/lpn_64_{dataset}_noise_0.1/LPN.pt"
                )
                state = load_state_dict_from_url(
                    url,
                    map_location="cpu",
                    file_name=f"lpn_{name}-{digest}.pt",
                    check_hash=True,
                    weights_only=True,
                )
            else:
                state = torch.load(
                    Path(pretrained), map_location="cpu", weights_only=True
                )
            self.load_state_dict({k.removeprefix("lpn."): v for k, v in state.items()})
            if any((layer.weight < 0).any() for layer in self.lin[1:]):
                raise ValueError("LPN checkpoint has negative constrained weights.")
            self.eval()
        self.to(device)

    def zero_clip_weights(self) -> None:
        """Project the weights to nonnegative values after each training step."""
        with torch.no_grad():
            for layer in self.lin[1:]:
                layer.weight.clamp_(min=0)

    def _scalar(self, x: torch.Tensor) -> torch.Tensor:
        """Convex potential on internal [-1, 1] 64x64 patches."""
        y = self.act(self.lin[0](x))
        for layer, skip, size in zip(
            self.lin[1:-2], self.res[:-1], (64, 32, 32, 16, 16), strict=True
        ):
            scaled = F.interpolate(
                x, (size, size), mode="bilinear", align_corners=False
            )
            y = self.act(layer(y) + skip(scaled))
        scaled = F.interpolate(x, (8, 8), mode="bilinear", align_corners=False)
        y = self.lin[-1](self.act(self.lin[-2](y) + self.res[-1](scaled)))
        return y.flatten(1).sum(1) + self.alpha * x.square().flatten(1).sum(1)

    def _evaluate(
        self, x: torch.Tensor, gradient: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Stream patch potentials/gradients, keeping inference memory bounded."""
        if x.ndim != 4 or x.shape[1] != self.in_channels or min(x.shape) < 1:
            raise ValueError(
                f"LPN expects a nonempty (B, {self.in_channels}, H, W) tensor."
            )
        h, w = x.shape[-2:]
        border = 0 if (h, w) == (64, 64) else 64 - self.stride
        pad = (border, border + (-w) % self.stride, border, border + (-h) % self.stride)
        padded = F.pad(x, pad)
        coverage = 1 if (h, w) == (64, 64) else (64 // self.stride) ** 2
        potential = x.new_zeros(x.shape[0])
        output = torch.zeros_like(padded) if gradient else None
        create_graph = torch.is_grad_enabled()
        for i in range(0, padded.shape[-2] - 63, self.stride):
            for j in range(0, padded.shape[-1] - 63, self.stride):
                patch = padded[..., i : i + 64, j : j + 64]
                if gradient:
                    with torch.enable_grad():
                        if not create_graph or not patch.requires_grad:
                            patch = patch.detach().requires_grad_(True)
                        value = self._scalar(patch)
                        grad = torch.autograd.grad(
                            value.sum(), patch, create_graph=create_graph
                        )[0]
                    if not create_graph:
                        value = value.detach()
                    output[..., i : i + 64, j : j + 64] += grad
                else:
                    value = self._scalar(patch)
                potential = potential + value
        if gradient:
            output = output[..., border : border + h, border : border + w] / coverage
        return potential / coverage, output

    def forward(
        self, x: torch.Tensor, sigma: float | torch.Tensor | None = None
    ) -> torch.Tensor:
        """Denoise images of arbitrary spatial size.

        :param torch.Tensor x: Images of shape ``(B, C, H, W)``.
        :param float, torch.Tensor, None sigma: Noise level, accepted but ignored.
        :return: Denoised images with the same shape as ``x``, without clipping.
        """
        return (self._evaluate(2 * x - 1, gradient=True)[1] + 1) / 2

    def convex_potential(self, x: torch.Tensor) -> torch.Tensor:
        r"""Return the convex potential, shape ``(B,)``, whose gradient is LPN.

        :param torch.Tensor x: Images of shape ``(B, C, H, W)``.
        :return: One value per image, shape ``(B,)``.
        """
        return self._evaluate(2 * x - 1)[0] / 4 + x.flatten(1).sum(1) / 2

    def prior(
        self, x: torch.Tensor, max_iter: int | None = None, tol: float = 1e-5
    ) -> torch.Tensor:
        r"""Numerically evaluate the learned regularizer (prior), shape ``(B,)``.

        This involves solving a convex optimization problem via nonlinear
        conjugate gradient. Requires SciPy.

        :param torch.Tensor x: Images of shape ``(B, C, H, W)``.
        :param int, None max_iter: Maximum optimization iterations per image.
            Default: ``None`` (SciPy's default).
        :param float tol: Maximum absolute inverse residual before warning.
            Default: 1e-5. Also used as the solver's gradient tolerance.
        :return: Prior value for each image, on the input device.
        :rtype: torch.Tensor
        """
        try:
            from scipy.optimize import fmin_cg
        except ImportError as error:
            raise ImportError(
                "LPN.prior() requires scipy: pip install scipy"
            ) from error
        if (max_iter is not None and max_iter < 1) or tol <= 0:
            raise ValueError("max_iter and tol must be positive.")
        values = []
        for target in (2 * x - 1).detach().split(1):

            def objective(
                vector: np.ndarray, gradient: bool = False
            ) -> float | np.ndarray:
                u = torch.as_tensor(vector, device=x.device, dtype=x.dtype).reshape_as(
                    target
                )
                u.requires_grad_(gradient)
                with torch.set_grad_enabled(gradient):
                    potential = self._evaluate(u)[0]
                    value = (potential - (u * target).flatten(1).sum(1)).sum()
                    if gradient:
                        return torch.autograd.grad(value, u)[0].flatten().cpu().numpy()
                    return value.item()

            solution = fmin_cg(
                objective,
                target.flatten().cpu().numpy(),
                fprime=lambda vector: objective(vector, gradient=True),
                gtol=tol,
                maxiter=max_iter,
                disp=False,
            )
            u = torch.as_tensor(solution, device=x.device, dtype=x.dtype).reshape_as(
                target
            )
            with torch.no_grad():
                potential, prox = self._evaluate(u, gradient=True)
                residual = (prox - target).abs().max().item()
                if (
                    not torch.isfinite(prox).all()
                    or not torch.isfinite(potential).all()
                    or residual > tol
                ):
                    warnings.warn(
                        f"LPN prior inversion did not reach tol={tol:g} "
                        f"(maximum residual {residual:g}); increase max_iter "
                        "or use float64 for more accurate values.",
                        stacklevel=2,
                    )
                values.append(
                    ((u * target - target.square() / 2).flatten(1).sum(1) - potential)
                    / 4
                )
        return torch.cat(values)
