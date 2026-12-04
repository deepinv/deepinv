from __future__ import annotations
import torch
from torch import Tensor

from .utils import get_weights_url, load_state_dict_from_url
from .base import Denoiser


class GSPnP(Denoiser):
    r"""
    Gradient Step module to use a denoiser architecture as a Gradient Step Denoiser.

    See :footcite:t:`hurault2021gradient`. Code from https://github.com/samuro95/GSPnP.

    :param torch.nn.Module denoiser: Denoiser model.
    :param float alpha: Relaxation parameter
    :param bool detach: If `True`, the denoiser output will be detached from the computation graph.
        Setting this to `False` allows one to compute the gradient of the denoiser output with respect to the input, it is necessary in training.
        Default is `True`.
    """

    def __init__(self, denoiser, alpha: float = 1.0, detach: bool = True):
        super().__init__()
        self.denoiser = denoiser
        self.alpha = alpha
        self.detach = detach

    def potential(
        self, x: Tensor, sigma: float | torch.Tensor, *args, **kwargs
    ) -> Tensor:
        N = self.denoiser(x, sigma)
        return (
            0.5
            * self.alpha
            * torch.linalg.vector_norm(x - N, dim=tuple(range(1, x.dim())), ord=2) ** 2
        )

    def potential_grad(
        self, x: Tensor, sigma: float | torch.Tensor, *args, **kwargs
    ) -> Tensor:
        r"""
        Calculate :math:`\nabla g` the gradient of the regularizer :math:`g` at input :math:`x`.

        :param torch.Tensor x: Input image
        :param float sigma: Denoiser level :math:`\sigma` (std)
        """
        with torch.enable_grad():
            if self.detach or not x.requires_grad:
                # new leaf tensor, so that the input of the caller is not modified
                x = x.detach().requires_grad_()
            N = self.denoiser(x, sigma)
            JN = torch.autograd.grad(
                N, x, grad_outputs=x - N, create_graph=not self.detach
            )[0]
        if self.detach:
            x = x.detach()
            N = N.detach()
            JN = JN.detach()

        Dg = x - N - JN
        return self.alpha * Dg

    def forward(self, x: Tensor, sigma: float | torch.Tensor) -> Tensor:
        r"""
        Denoising with Gradient Step Denoiser

        :param torch.Tensor x: Input image
        :param float sigma: Denoiser level (std)
        """
        Dg = self.potential_grad(x, sigma)
        x_hat = x - Dg
        return x_hat


class GSDRUNet(GSPnP):
    r"""
    Gradient Step Denoiser with DRUNet architecture.

    Based on the GSPnP method from :footcite:t:`hurault2021gradient`.

    The denoiser is a gradient step on a learned potential :math:`g_\sigma(x) = \frac{\alpha}{2} \|x - N_\sigma(x)\|^2`,
    where :math:`N_\sigma` is a DRUNet, i.e.

    .. math::

        D_\sigma(x) = x - \nabla g_\sigma(x).

    See :class:`deepinv.models.ProxDRUNet` for the proximal version of this denoiser from :footcite:t:`hurault2022proximal`.

    :param float alpha: Relaxation parameter
    :param int in_channels: Number of input channels
    :param int out_channels: Number of output channels
    :param int nb: Number of blocks in the DRUNet
    :param Sequence[int,int,int,int] nc: number of channels per convolutional layer in the DRUNet. The network has a fixed number of 4 scales with ``nb`` blocks per scale (default: ``[64,128,256,512]``).
    :param str act_mode: activation mode, "R" for ReLU, "L" for LeakyReLU, "E" for ELU (default) and "s" for Softplus.
    :param str pretrained: use a pretrained network. If ``pretrained=None``, the weights will be initialized at random
        using Pytorch's default initialization. If ``pretrained='download'``, the weights will be downloaded from an
        online repository (only available for the default architecture with 3 or 1 input/output channels and ELU activations).
        Finally, ``pretrained`` can also be set as a path to the user's own pretrained weights.
        See :ref:`pretrained-weights <pretrained-weights>` for more details.
    :param str device: gpu or cpu.
    :param bool detach: If `True`, the denoiser output will be detached from the computation graph.
        Setting this to `False` allows one to compute the gradient of the denoiser output with respect to the input, it is necessary in training.
        Default is `True`.
    """

    # pretrained weights files, by number of channels, and activation used to train them
    _weights_files = {3: "GSDRUNet_torch.ckpt", 1: "GSDRUNet_grayscale_torch.ckpt"}
    _weights_act_mode = "E"

    def __init__(
        self,
        alpha: float = 1.0,
        in_channels: int = 3,
        out_channels: int = 3,
        nb: int = 2,
        nc=(64, 128, 256, 512),
        act_mode: str = "E",
        pretrained: str | None = None,
        device=torch.device("cpu"),
        detach: bool = True,
    ):
        from deepinv.models.drunet import DRUNet

        if pretrained == "download" and (
            in_channels not in self._weights_files
            or out_channels != in_channels
            or act_mode != self._weights_act_mode
        ):
            raise ValueError(
                f"The pretrained weights of {type(self).__name__} are only available for "
                f"in_channels=out_channels in {sorted(self._weights_files)} and act_mode='{self._weights_act_mode}'."
            )

        denoiser = DRUNet(
            in_channels=in_channels,
            out_channels=out_channels,
            nb=nb,
            nc=nc,
            act_mode=act_mode,
            pretrained=None,
            device=device,
        )
        super().__init__(denoiser, alpha=alpha, detach=detach)

        if pretrained:
            if pretrained == "download":
                file_name = self._weights_files[in_channels]
                url = get_weights_url(model_name="gradientstep", file_name=file_name)
                ckpt = load_state_dict_from_url(
                    url,
                    map_location=lambda storage, loc: storage,
                    file_name=file_name,
                )
            else:
                ckpt = torch.load(pretrained, map_location=lambda storage, loc: storage)

            if "state_dict" in ckpt:
                ckpt = ckpt["state_dict"]

            # weights saved with the former key layout ``student_grad.model.*``
            ckpt = {
                k.replace("student_grad.model.", "denoiser."): v
                for k, v in ckpt.items()
            }
            self.load_state_dict(ckpt, strict=True)
            self.eval()


class ProxDRUNet(GSDRUNet):
    r"""
    Proximal Denoiser with DRUNet architecture.

    Proximal version of the Gradient Step Denoiser :class:`deepinv.models.GSDRUNet`, from :footcite:t:`hurault2022proximal`.
    Code from https://github.com/samuro95/Prox-PnP.

    The denoiser is a gradient step on a learned potential :math:`g_\sigma(x) = \frac{\alpha}{2} \|x - N_\sigma(x)\|^2`,
    where :math:`N_\sigma` is a DRUNet with Softplus activations, i.e.

    .. math::

        D_\sigma(x) = x - \nabla g_\sigma(x).

    The network is trained so that :math:`\nabla g_\sigma` has a Lipschitz constant smaller than 1, which makes
    :math:`D_\sigma` the proximal operator of a (weakly convex) regularization function, see :footcite:t:`hurault2022proximal`.
    The smooth Softplus activations make :math:`g_\sigma` twice differentiable, which is required for this property.

    :param float alpha: Relaxation parameter
    :param int in_channels: Number of input channels
    :param int out_channels: Number of output channels
    :param int nb: Number of blocks in the DRUNet
    :param Sequence[int,int,int,int] nc: number of channels per convolutional layer in the DRUNet. The network has a fixed number of 4 scales with ``nb`` blocks per scale (default: ``[64,128,256,512]``).
    :param str act_mode: activation mode, "R" for ReLU, "L" for LeakyReLU, "E" for ELU and "s" for Softplus (default).
    :param str pretrained: use a pretrained network. If ``pretrained=None``, the weights will be initialized at random
        using Pytorch's default initialization. If ``pretrained='download'``, the Prox-DRUNet weights will be downloaded from an
        online repository (only available for the default architecture with 3 input/output channels and Softplus activations).
        Finally, ``pretrained`` can also be set as a path to the user's own pretrained weights.
        See :ref:`pretrained-weights <pretrained-weights>` for more details.
    :param str device: gpu or cpu.
    :param bool detach: If `True`, the denoiser output will be detached from the computation graph.
        Setting this to `False` allows one to compute the gradient of the denoiser output with respect to the input, it is necessary in training.
        Default is `True`.
    """

    _weights_files = {3: "ProxDRUNet_torch.pth"}
    _weights_act_mode = "s"

    def __init__(
        self,
        alpha: float = 1.0,
        in_channels: int = 3,
        out_channels: int = 3,
        nb: int = 2,
        nc=(64, 128, 256, 512),
        act_mode: str = "s",
        pretrained: str | None = None,
        device=torch.device("cpu"),
        detach: bool = True,
    ):
        super().__init__(
            alpha=alpha,
            in_channels=in_channels,
            out_channels=out_channels,
            nb=nb,
            nc=nc,
            act_mode=act_mode,
            pretrained=pretrained,
            device=device,
            detach=detach,
        )
