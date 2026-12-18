import functools
import torch
from torch import nn


def no_grad_unless_unfold(forward):
    r"""Run ``forward`` under :func:`torch.no_grad` unless ``self.unfold`` is ``True``."""

    @functools.wraps(forward)
    def wrapper(self, *args, **kwargs):
        with torch.set_grad_enabled(self.unfold and torch.is_grad_enabled()):
            return forward(self, *args, **kwargs)

    return wrapper


def stack_history(values, batch_size):
    r"""
    Stack a history of per-iteration values into a tensor of shape ``(batch_size, len(values))`` on CPU.

    Each value is either a scalar, broadcast to the whole batch, or a tensor with one value per batch
    element.

    :param list values: one value per iteration.
    :param int batch_size: batch size :math:`B`.
    :return: (:class:`torch.Tensor`) history of shape ``(batch_size, len(values))``, on CPU.
    """
    if not values:
        return torch.empty(batch_size, 0)
    return torch.stack(
        [torch.as_tensor(v).flatten().expand(batch_size) for v in values], dim=1
    ).cpu()


def objective(x, y, physics, data_fidelity, prior, prior_weight, prior_param=None):
    r"""
    Objective :math:`F(x) = \datafid{x}{y} + \lambda \reg{x}`.

    :param torch.Tensor x: current iterate, with shape ``(batch_size, *image_shape)``.
    :param torch.Tensor y: measurements, with shape ``(batch_size, *measurement_shape)``.
    :param deepinv.physics.Physics physics: forward model.
    :param deepinv.optim.DataFidelity data_fidelity: data-fidelity term.
    :param deepinv.optim.Prior prior: prior term.
    :param float prior_weight: prior weight :math:`\lambda`.
    :param float prior_param: optional parameter to pass to the prior, e.g. noise level for a denoiser.
    :return: objective function value, with shape ``(batch_size,)``, or ``None`` if the prior is not explicit.
    """
    if not prior.explicit_prior:
        raise ValueError(
            f"The objective cannot be computed: the prior {type(prior).__name__} is not explicit "
            "(e.g. a denoiser), so its value g(x) is not available."
        )
    return data_fidelity(x, y, physics) + prior_weight * prior(x, prior_param)


def relative_residual(x_prev, x):
    r"""
    Relative residual :math:`\|x_k - x_{k-1}\| / \|x_k\|` for each element of the batch.

    :param torch.Tensor x_prev: previous iterate :math:`x_{k-1}`.
    :param torch.Tensor x: current iterate :math:`x_k`.
    :return: (:class:`torch.Tensor`) residual of shape ``(batch_size,)``.
    """
    return (x_prev - x).flatten(1).norm(dim=1) / (x.flatten(1).norm(dim=1) + 1e-06)


def get_iteration_param(param, iteration):
    r"""
    Return the value of an iteration-dependent parameter or module at a given iteration.

    :param float, torch.Tensor, Callable, torch.nn.Module param: parameter or schedule.
        A :class:`torch.nn.ModuleList` is indexed by ``iteration`` (or its single element is used at every
        iteration), other modules are returned as is, callables are evaluated at ``iteration``,
        tensors with at least one dimension are indexed by ``iteration``, and scalars are returned as is.
    :param int iteration: zero-based iteration index.
    :return: the parameter value at ``iteration``.
    """
    if isinstance(param, nn.ModuleList):
        return param[0] if len(param) == 1 else param[iteration]
    if isinstance(param, nn.Module):
        return param
    if callable(param):
        return param(iteration)
    if isinstance(param, torch.Tensor) and param.ndim > 0:
        # clone: on MPS, multiplying by a 0-d CPU view ignores its storage offset and reads param[0].
        return (param[0] if len(param) == 1 else param[iteration]).clone()
    return param


def _is_constant(param):
    r"""
    Whether an iteration-dependent parameter takes the same value at every iteration.

    :param param: schedule, data-fidelity term or prior.
    :return: (bool) whether ``param`` is constant along the iterations.
    """
    if isinstance(param, nn.ModuleList):
        return len(param) == 1
    if isinstance(param, nn.Module):
        return True
    return (
        param is None
        or isinstance(param, (int, float))
        or (isinstance(param, torch.Tensor) and param.numel() == 1)
    )
