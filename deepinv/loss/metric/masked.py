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
