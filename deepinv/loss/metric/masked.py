from __future__ import annotations

import torch
from torch import Tensor

from deepinv.loss.metric.metric import Metric


class MaskedMetric(Metric):
    r"""
    Base class for metrics that are computed over a masked region of the input.

    Masked metrics receive their mask(s) at call time as keyword arguments (e.g. ``mask``, ``roi_mask``,
    ``bg_mask``), so that a different mask can be used for each sample in a batch. Masks are binary
    tensors broadcastable to the shape of the input, e.g. ``(B, 1, H, W)`` or ``(1, H, W)`` for
    ``(B, C, H, W)`` images.

    When used with :class:`deepinv.Trainer`, masks can be provided by the dataset: return a dict with an
    additional ``"mask"`` (or ``"roi_mask"`` / ``"bg_mask"``) key, e.g. ``{"x": x, "y": y, "mask": mask}``,
    and the trainer will pass it to the metric automatically.

    To create a new masked metric, inherit from this class and override
    :func:`metric <deepinv.loss.metric.Metric.metric>`, using the :meth:`masked_mean` and
    :meth:`masked_std` helpers to compute statistics inside the mask.

    :param bool complex_abs: perform complex magnitude before passing data to metric function.
    :param bool train_loss: if higher is better, invert metric.
    :param str reduction: a method to reduce metric score over individual batch scores.
    :param str norm_inputs: normalize images before passing to metric.
    :param int, tuple[int], None center_crop: center crop the tensor(s) and mask(s) before computing the metric.
    """

    @staticmethod
    def _broadcast_mask(mask: Tensor, x: Tensor) -> Tensor:
        """Cast mask to the input dtype and broadcast it to the input shape."""
        mask = mask.to(x.dtype)
        try:
            return torch.broadcast_to(mask, x.shape)
        except RuntimeError:
            raise ValueError(
                f"mask of shape {tuple(mask.shape)} is not broadcastable to input of shape {tuple(x.shape)}."
            )

    @classmethod
    def masked_mean(cls, x: Tensor, mask: Tensor) -> Tensor:
        r"""Mean of ``x`` over the masked voxels, per batch element.

        :param torch.Tensor x: input tensor of shape ``(B, ...)``.
        :param torch.Tensor mask: binary mask broadcastable to ``x``.
        :return torch.Tensor: masked mean of shape ``(B,)``.
        """
        mask = cls._broadcast_mask(mask, x)
        dims = tuple(range(1, x.ndim))
        denom = mask.sum(dim=dims).clamp(min=torch.finfo(x.dtype).eps)
        return (x * mask).sum(dim=dims) / denom

    @classmethod
    def masked_std(cls, x: Tensor, mask: Tensor) -> Tensor:
        r"""Population standard deviation of ``x`` over the masked voxels, per batch element.

        :param torch.Tensor x: input tensor of shape ``(B, ...)``.
        :param torch.Tensor mask: binary mask broadcastable to ``x``.
        :return torch.Tensor: masked standard deviation of shape ``(B,)``.
        """
        mask = cls._broadcast_mask(mask, x)
        dims = tuple(range(1, x.ndim))
        mean = cls.masked_mean(x, mask)
        var = (((x - mean.view(-1, *([1] * (x.ndim - 1)))) ** 2) * mask).sum(
            dim=dims
        ) / mask.sum(dim=dims).clamp(min=torch.finfo(x.dtype).eps)
        return var.clamp(min=0).sqrt()


class CNR(MaskedMetric):
    r"""
    Contrast-to-Noise Ratio (CNR) metric, widely used in emission tomography.

    The CNR measures the contrast in a reconstruction :math:`\hat{x}` between a region of interest (ROI)
    and the background:

    .. math::

        \mathrm{CNR}(\hat{x}) = \frac{\mu_{roi} - \mu_{bg}}{\sigma_{bg}},

    where :math:`\mu` is the mean and :math:`\sigma` the (population) standard deviation of the
    reconstruction inside the respective mask.

    This is a no-reference metric: it only requires the reconstruction ``x_net``. The masks are passed
    at call time, e.g. ``CNR()(x_net, roi_mask=roi, bg_mask=bg)``. If ``bg_mask`` is not provided, the
    background is taken as the complement of the ROI mask.

    .. note::

        Higher values are better, so ``lower_better=False``.

    :Example:

    >>> import torch
    >>> from deepinv.loss.metric import CNR
    >>> m = CNR()
    >>> x_net = torch.zeros(2, 1, 4, 4)
    >>> x_net[:, :, :2, :] = 2.0  # ROI with high signal, background is zero
    >>> roi_mask = torch.zeros(2, 1, 4, 4)
    >>> roi_mask[:, :, :2, :] = 1.0
    >>> m(x_net, roi_mask=roi_mask)  # bg = complement of ROI, sigma_bg = 0 -> large CNR
    tensor([20000000., 20000000.])

    :param float eps: small constant added to the denominator for numerical stability (when the background
        is constant, the CNR is unbounded). If ``None``, a dtype-dependent epsilon is used.
    :param kwargs: additional keyword arguments passed to :class:`deepinv.loss.metric.MaskedMetric`.
    """

    def __init__(self, eps: float = None, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps
        self.lower_better = False

    def _eps(self, dtype: torch.dtype) -> float:
        eps_per_dtype = {torch.float16: 1e-4, torch.float32: 1e-7, torch.float64: 1e-12}
        return self.eps if self.eps is not None else eps_per_dtype.get(dtype, 1e-7)

    def metric(
        self,
        x_net: Tensor = None,
        x: Tensor = None,
        roi_mask: Tensor = None,
        bg_mask: Tensor = None,
        *args,
        **kwargs,
    ) -> Tensor:
        if roi_mask is None:
            raise ValueError("CNR requires a `roi_mask` argument.")
        if bg_mask is None:
            bg_mask = 1.0 - roi_mask.to(x_net.dtype)
        mu_roi = self.masked_mean(x_net, roi_mask)
        mu_bg = self.masked_mean(x_net, bg_mask)
        sigma_bg = self.masked_std(x_net, bg_mask)
        return (mu_roi - mu_bg) / (sigma_bg + self._eps(x_net.dtype))

    def invert_metric(self, m: Tensor) -> Tensor:
        return -m


class ContrastRecovery(MaskedMetric):
    r"""
    Contrast-Recovery (CR) metric, widely used in emission tomography.

    The CR measures how much of the ground-truth contrast is recovered in the reconstruction
    :math:`\hat{x}`:

    .. math::

        \mathrm{CR}(\hat{x}, x) = \frac{\frac{\mu_{roi}}{\mu_{bg}} - 1}{\frac{a_{roi}}{a_{bg}} - 1} \times 100,

    where :math:`\mu` are means of the reconstruction in the ROI and background masks, and :math:`a`
    are the means of the ground-truth ``x`` in the same masks. A value of ``100`` indicates perfect
    contrast recovery.

    This is a full-reference metric: it requires the reconstruction ``x_net`` and the ground truth ``x``,
    as well as the masks passed at call time, e.g.
    ``ContrastRecovery()(x_net, x, roi_mask=roi, bg_mask=bg)``. If ``bg_mask`` is not provided, the
    background is taken as the complement of the ROI mask.

    .. note::

        Values closer to ``100`` are better, so ``lower_better=False`` and the inverted metric (for use as
        a training loss) is :math:`|\mathrm{CR} - 100|`.

    :Example:

    >>> import torch
    >>> from deepinv.loss.metric import ContrastRecovery
    >>> m = ContrastRecovery()
    >>> x = torch.ones(2, 1, 4, 4)
    >>> x[:, :, :2, :] = 2.0  # ROI with higher activity than background
    >>> x_net = x.clone()
    >>> roi_mask = torch.zeros(2, 1, 4, 4)
    >>> roi_mask[:, :, :2, :] = 1.0
    >>> bg_mask = 1.0 - roi_mask
    >>> m(x_net, x, roi_mask=roi_mask, bg_mask=bg_mask)
    tensor([100.0000, 100.0000])

    :param float eps: small constant added to the denominators for numerical stability. If ``None``, a
        dtype-dependent epsilon is used.
    :param kwargs: additional keyword arguments passed to :class:`deepinv.loss.metric.MaskedMetric`.
    """

    def __init__(self, eps: float = None, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps
        self.lower_better = False

    def _eps(self, dtype: torch.dtype) -> float:
        eps_per_dtype = {torch.float16: 1e-4, torch.float32: 1e-7, torch.float64: 1e-12}
        return self.eps if self.eps is not None else eps_per_dtype.get(dtype, 1e-7)

    def metric(
        self,
        x_net: Tensor = None,
        x: Tensor = None,
        roi_mask: Tensor = None,
        bg_mask: Tensor = None,
        *args,
        **kwargs,
    ) -> Tensor:
        if x is None:
            raise ValueError("ContrastRecovery is a full-reference metric and requires `x`.")
        if roi_mask is None:
            raise ValueError("ContrastRecovery requires a `roi_mask` argument.")
        if bg_mask is None:
            bg_mask = 1.0 - roi_mask.to(x_net.dtype)
        eps = self._eps(x_net.dtype)

        mu_roi = self.masked_mean(x_net, roi_mask)
        mu_bg = self.masked_mean(x_net, bg_mask)
        a_roi = self.masked_mean(x, roi_mask)
        a_bg = self.masked_mean(x, bg_mask)

        recon_contrast = mu_roi / (mu_bg + eps) - 1.0
        gt_contrast = a_roi / (a_bg + eps) - 1.0
        return recon_contrast / (gt_contrast + eps) * 100.0

    def invert_metric(self, m: Tensor) -> Tensor:
        return (m - 100.0).abs()
