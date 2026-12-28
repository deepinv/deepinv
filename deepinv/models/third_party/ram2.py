from __future__ import annotations
from typing import TYPE_CHECKING

import torch

from deepinv.models.base import Denoiser, Reconstructor

try:
    from blurlabs.models.ram2 import RAM2 as _BlurlabsRAM2
except ImportError:

    class _BlurlabsRAM2(Reconstructor, Denoiser):
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "to use RAM2, blurlabs is required. Install it using `pip install blurlabs`."
            )


if TYPE_CHECKING:
    from deepinv.physics import LinearPhysics


class RAM2(_BlurlabsRAM2):
    r"""
    Reconstruct Anything Model 2 (RAM 2) foundation model.

    RAM 2 is a physics-conditioned neural network trained on a large variety of linear image
    reconstruction tasks (deblurring, inpainting, denoising, tomography, MRI, etc.) and noise models. It is the
    successor of :class:`deepinv.models.RAM` :footcite:p:`terris2025reconstruct`, with an improved architecture and
    training, and more parameters. See the `blog post <https://www.blurlabs.ai/ram2/>`_ for a
    summary of results.

    The model solves problems of the form :math:`y = N(Ax)`, where :math:`A` is a linear operator and :math:`N` is
    a mixture of Gaussian, Poisson and/or Gamma noise. It works both as a reconstructor or denoiser:

    * Reconstructor: RAM 2 takes a linear :ref:`physics operator <physics>` `model(y, physics)` with an optional noise model defined in the physics.
    * Denoiser: RAM 2 takes optional Gaussian, Poisson and/or Gamma noise levels `model(y, sigma=sigma, gain=gain, l=l)`.

    .. note::

        This model requires the `blurlabs <https://github.com/BlurLabsAI/blurlabs>`_ package, which can be installed
        with ``pip install blurlabs`` or ``pip install deepinv[ram2]``. The package is distributed under the
        GPL-3.0 license, which differs from the BSD-3-Clause license of deepinv.

    .. note::

        The pretrained weights are gated. To download them, request access on
        `HuggingFace <https://huggingface.co/blurlabs/ram2>`_, then run ``hf auth login`` or set the ``HF_TOKEN``
        environment variable.

    .. tip::

        The model performs best when the reconstructed image is approximately in :math:`[0, 1]`, and degrades strongly if the values
        are much smaller or larger (e.g. attenuation coefficients in tomography). Use the ``rescale_inputs`` argument of the forward
        method if this is not the case, for example with the approximate maximum value of a linear reconstruction. The physics operator does not need to be normalized.

    .. important::

        **Phase convention for complex images** (2 channels, real and imaginary parts). RAM 2 was trained on phase-demodulated
        MRI images, i.e. images whose low-frequency phase has been removed, so that they are approximately real and positive:

        * With :class:`deepinv.physics.MultiCoilMRI`, the coil maps should absorb the low-frequency phase of the image. This is not
          the case of maps estimated with ESPIRiT, whose phase is arbitrary: use
          :meth:`phase_correct_maps <deepinv.physics.MultiCoilMRI.phase_correct_maps>` with the zero-filled reconstruction
          to correct them, i.e. ``physics.phase_correct_maps(physics.A_adjoint(y))``.
        * With single-coil :class:`deepinv.physics.MRI`, there are no coil maps to absorb the phase, so the image itself
          should have a phase close to zero.

        The network operates on images rotated by :math:`e^{\mathrm{i}\pi/4}`, such that both the real and imaginary parts are mostly
        positive. For the two physics above (and their subclasses), this rotation is applied to the measurements and undone on the output
        by the model automatically.

    :param str, None pretrained: If ``"download"`` (default), the pretrained weights are downloaded from HuggingFace. If another `str`,
        the weights are loaded from this path. If `None`, the weights are initialized at random.
        The model is set in evaluation mode if weights are loaded.
    :param str, torch.device device: Device to which the model should be moved. If `None`, the model is created on the default device.

    |sep|

    :Examples:

        >>> import deepinv as dinv
        >>> x = dinv.utils.load_example("butterfly.png")
        >>> physics = dinv.physics.Downsampling(filter="bicubic", noise_model=dinv.physics.GaussianNoise(0.01))
        >>> y = physics(x)
        >>> model = dinv.models.RAM2()  # doctest: +SKIP
        >>> x_hat = model(y, physics)  # doctest: +SKIP

    """

    def __init__(
        self,
        pretrained: str | None = "download",
        device: str | torch.device | None = None,
    ):
        super().__init__(pretrained=pretrained)
        if device is not None:
            self.to(device)

    def forward(
        self,
        y: torch.Tensor,
        physics: LinearPhysics | None = None,
        sigma: float | torch.Tensor | None = None,
        gain: float | torch.Tensor | None = None,
        l: float | torch.Tensor | None = None,
        rescale_inputs: float | None = None,
        max_iter: int | None = None,
        verbose: bool = False,
    ) -> torch.Tensor:
        r"""
        Reconstructs a signal estimate from measurements y

        .. note::

            The noise levels `sigma`, `gain` and `l` can be kept as `None` if they are specified by the noise model of the physics,
            e.g. :class:`GaussianNoise <deepinv.physics.GaussianNoise>`, :class:`PoissonNoise <deepinv.physics.PoissonNoise>`,
            :class:`PoissonGaussianNoise <deepinv.physics.PoissonGaussianNoise>` or :class:`GammaNoise <deepinv.physics.GammaNoise>`.
            If both are provided, the values provided to the model will be used.

        :param torch.Tensor y: measurements of shape `(B, C, ...)`. The reconstructed image must have 1, 2 or 3 channels.
        :param deepinv.physics.LinearPhysics physics: linear forward operator. If `None`, the model is used as a denoiser.
        :param float, torch.Tensor sigma: standard deviation of the Gaussian noise, or noise level map of the same shape as `y`
            (in this case, `gain` and `l` should be `None`).
        :param float, torch.Tensor gain: gain :math:`\gamma` of the normalized Poisson noise :math:`\gamma \mathcal{P}(x / \gamma)`.
        :param float, torch.Tensor l: shape parameter :math:`\ell` of the multiplicative Gamma noise :math:`\mathcal{G}(\ell, x/\ell)`.
        :param float rescale_inputs: the inputs are divided by this factor and the output is multiplied by it. It should be chosen
            such that the rescaled image is approximately in :math:`[0, 1]`.
            If `None`, no rescaling is applied.
        :param int max_iter: maximum number of iterations of the internal least-squares solver. If `None`, use the default of the model.
            It can be lowered if the operator is not well calibrated.
        :param bool verbose: if `True`, print the operator norm, noise levels and input range, and warn if the inputs are outside
            the training range.
        :return: torch.Tensor: reconstructed signal estimate
        """
        return super().forward(
            y,
            physics=physics,
            sigma=sigma,
            gain=gain,
            l=l,
            rescale_inputs=rescale_inputs,
            max_iter=max_iter,
            verbose=verbose,
        )
