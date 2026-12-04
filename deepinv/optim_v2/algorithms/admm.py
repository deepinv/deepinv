from collections.abc import Callable, Iterable
from typing import Literal, Sequence

import torch

from deepinv.loss.metric import Metric
from deepinv.optim.data_fidelity import DataFidelity
from deepinv.optim.prior import Prior
from deepinv.optim_v2.algorithms.base import BaseOptim
from deepinv.utils.decorators import _deprecated_alias


def augmented_lagrangian(
    u,
    x,
    z,
    y,
    physics,
    data_fidelity,
    prior,
    prior_weight,
    stepsize,
    prior_param=None,
    first_step="data_fidelity",
):
    r"""
    Augmented Lagrangian for the problem :math:`\min_{u, x} f(u) + \lambda \regname(x)` s.t. :math:`u - x = 0`.

    With penalty :math:`1/\gamma` and scaled dual variable :math:`z`, it reads

    .. math::

        \mathcal{L}_\gamma(u, x, z) = f(u) + \lambda \regname(x) + \frac{1}{\gamma}\langle z, u - x\rangle
        + \frac{1}{2\gamma}\|u - x\|^2
        = f(u) + \lambda \regname(x) + \frac{1}{2\gamma}\|u - x + z\|^2 - \frac{1}{2\gamma}\|z\|^2.

    If ``first_step`` is ``"prior"``, the roles of :math:`f` and :math:`\lambda \regname` are swapped, i.e.
    :math:`\lambda \regname` is applied to :math:`u` and :math:`f` to :math:`x`. The constraint is always
    :math:`u - x = 0`, where :math:`u` is the variable updated first.

    At :math:`u = x`, the augmented Lagrangian equals the objective :math:`F(x) = \datafid{x}{y} + \lambda \reg{x}`.

    :param torch.Tensor u: variable updated first, with shape ``(batch_size, *image_shape)``.
    :param torch.Tensor x: variable updated second, with shape ``(batch_size, *image_shape)``.
    :param torch.Tensor z: scaled dual variable, with shape ``(batch_size, *image_shape)``.
    :param torch.Tensor y: measurements.
    :param deepinv.physics.Physics physics: forward model.
    :param deepinv.optim.DataFidelity data_fidelity: data-fidelity term :math:`f`.
    :param deepinv.optim.Prior prior: prior term :math:`\regname`.
    :param float prior_weight: prior weight :math:`\lambda`.
    :param float stepsize: stepsize :math:`\gamma`, inverse of the penalty parameter.
    :param float prior_param: optional parameter to pass to the prior, e.g. noise level for a denoiser.
    :param str first_step: ``"data_fidelity"`` or ``"prior"``, which term is applied to :math:`u`.
    :return: (:class:`torch.Tensor`) augmented Lagrangian, with shape ``(batch_size,)``.
    """
    if not prior.explicit_prior:
        raise ValueError(
            f"The augmented Lagrangian cannot be computed: the prior {type(prior).__name__} is not explicit "
            "(e.g. a denoiser), so its value g(x) is not available."
        )
    x_f, x_g = (u, x) if first_step == "data_fidelity" else (x, u)
    penalty = (
        (u - x + z).flatten(1).square().sum(1) - z.flatten(1).square().sum(1)
    ) / (2 * stepsize)
    return (
        data_fidelity(x_f, y, physics)
        + prior_weight * prior(x_g, prior_param)
        + penalty
    )


class ADMM(BaseOptim):
    r"""
    Alternating direction method of multipliers for minimizing :math:`\datafid{x}{y} + \lambda \reg{x}` where
    :math:`\datafid{x}{y}` is the data-fidelity term, :math:`\reg{x}` is the regularization term.

    ADMM solves the equivalent constrained problem

    .. math::

        \min_{u, x} \datafid{u}{y} + \lambda \reg{x} \quad \text{s.t.} \quad u - x = 0.

    If the attribute ``first_step`` is set to ``"data_fidelity"`` (by default), the ADMM iterations are given by
    (see :footcite:t:`boyd2011distributed`)

    .. math::

        u_{k+1} &= \operatorname{prox}_{\gamma f}(x_k - z_k) \\
        x_{k+1} &= \operatorname{prox}_{\gamma \lambda \regname}(u_{k+1} + z_k) \\
        z_{k+1} &= z_k + \beta (u_{k+1} - x_{k+1})

    where :math:`\gamma>0` is the stepsize, :math:`z` is the dual
    variable and :math:`\beta>0` is a relaxation parameter of the dual update. The output is :math:`x_K`.

    If the attribute ``first_step`` is set to ``"prior"``, the functions :math:`\datafid` and :math:`\lambda\reg` are
    inverted in the previous iterations.

    The iterations correspond to an alternating minimization of the scaled augmented Lagrangian
    :math:`\mathcal{L}_\gamma(u, x, z)` in :math:`u` and :math:`x`, followed by a dual ascent step in :math:`z`, where

    .. math::

        \mathcal{L}_\gamma(u, x, z) = \datafid{u}{y} + \lambda \reg{x} + \frac{1}{2\gamma}\|u - x + z\|^2
        - \frac{1}{2\gamma}\|z\|^2.

    .. note::
        The data-fidelity terms and priors are registered as submodules (sequences are stored in a
        :class:`torch.nn.ModuleList`). Their parameters, e.g. the weights of a denoiser, are therefore moved
        with the model and trained along with it, independently of ``unfold`` and ``trainable_params``.
        To keep them fixed, freeze them before building the algorithm, e.g. ``prior.requires_grad_(False)``.
        Passing the same instance several times in a sequence shares its parameters across iterations.

    .. note::
        By default (``unfold=False``), the iterations run under :func:`torch.no_grad`: no computational graph
        is kept and the output does not require gradients, which saves memory at inference time.
        Set ``unfold=True`` to keep the gradients through the iterations, e.g. to train the algorithm
        parameters or a learned prior, or to differentiate the output with respect to the inputs.

    .. note::
        The objective :math:`F(x_k)` and the augmented Lagrangian :math:`\mathcal{L}_\gamma(u_k, x_k, z_k)` are only
        computed if the prior is explicit. They are evaluated with the stepsize, prior weight, prior parameter and terms
        of the iteration that produced the iterate.

    .. note::
        For backward compatibility with :class:`deepinv.optim.ADMM`, the legacy arguments ``lambda_reg``, ``g_param``,
        ``g_first`` and ``sigma_denoiser`` are accepted, and ``init`` can be given as a tuple :math:`(x_0, z_0)`.
        Unlike :class:`deepinv.optim.ADMM`, which initializes the dual variable with :math:`z_0 = A^{\top}y`, the dual
        variable is initialized with :math:`z_0 = 0` by default.

    :param deepinv.optim.DataFidelity | Sequence[deepinv.optim.DataFidelity] data_fidelity: data-fidelity term :math:`\datafid`,
        or a sequence of data-fidelity terms, one per iteration. A sequence must contain either a single element,
        used at every iteration, or at least ``max_iter`` elements. If ``None``, the data-fidelity term is set to
        :class:`deepinv.optim.ZeroFidelity`, which is equivalent to no data-fidelity term. Default: ``None``.
    :param deepinv.optim.Prior | Sequence[deepinv.optim.Prior] prior: prior term :math:`\reg`,
        or a sequence of prior terms, one per iteration. A sequence must contain either a single element, used at every iteration,
        or at least ``max_iter`` elements. If ``None``, the prior term is set to :class:`deepinv.optim.ZeroPrior`, which is equivalent to
        no prior term. Default: ``None``.
    :param str first_step: ``"data_fidelity"`` or ``"prior"``, indicating which term is used for the first proximal step.
        Default: ``"data_fidelity"``.
    :param float, torch.Tensor, Iterable, Callable stepsize: stepsize :math:`\gamma`, inverse of the penalty parameter,
        as a constant, one value per iteration, or a callable receiving the zero-based iteration index. Default: ``1.0``.
    :param float, torch.Tensor, Iterable, Callable prior_weight: prior weight :math:`\lambda`, with the same forms as ``stepsize``.
        ``lambda_reg`` is accepted as a deprecated alias. Default: ``1.0``.
    :param float, torch.Tensor, Iterable, Callable beta: relaxation parameter :math:`\beta` of the dual update,
        with the same forms as ``stepsize``. Default: ``1.0``.
    :param float, torch.Tensor, Iterable, Callable prior_param: optional parameter to pass to the prior, e.g. noise level for a denoiser.
        ``g_param`` is accepted as a deprecated alias. Default: ``None``.
    :param float, torch.Tensor, Iterable, Callable sigma_denoiser: alias of ``prior_param`` for denoiser priors.
        Cannot be used together with ``prior_param``. Default: ``None``.
    :param int max_iter: number of iterations. Default: ``100``.
    :param bool show_progress_bar: display iteration progress. Default: ``False``.
    :param Sequence metrics: DeepInv metrics to evaluate after each iteration. By default, PSNR is computed. Metrics must have distinct class names. Default: ``None``.
    :param bool unfold: whether to unfold the algorithm. If ``True``, the computational graph is kept through the
        iterations, so that gradients can be backpropagated through the algorithm, and the parameters listed in
        ``trainable_params`` are registered as learnable :class:`torch.nn.Parameter`. If ``False``, the iterations
        run under :func:`torch.no_grad` and the output does not require gradients. Default: ``False``.
    :param Sequence[str] trainable_params: when ``unfold`` is ``True``, this is the list of parameter names to register as learnable parameters,
        between ``"stepsize"``, ``"prior_weight"``, ``"prior_param"`` and ``"beta"``.
        Default: ``["stepsize", "prior_weight", "prior_param", "beta"]``. For no trainable parameters, set to an empty list ``[]``.
        This does not affect the parameters of ``data_fidelity`` and ``prior``.
    :param bool early_stop: whether to stop the algorithm early if the solution has converged. Default: ``False``.
    :param str crit_conv: convergence criterion to be used for claiming convergence, either ``"residual"`` (residual
        of the iterate norm) or ``"cost"`` (relative change of the objective :math:`F(x_k)`). Default: ``"residual"``.
    :param float thres_conv: convergence threshold for the chosen convergence criterion. Default: ``1e-5``.
    :param bool verbose: whether to print convergence information. Default: ``False``.
    """

    @_deprecated_alias(lambda_reg="prior_weight", g_param="prior_param")
    def __init__(
        self,
        data_fidelity: DataFidelity | Sequence[DataFidelity] = None,
        prior: Prior | Sequence[Prior] = None,
        first_step: Literal["data_fidelity", "prior"] = "data_fidelity",
        stepsize: (
            float
            | torch.Tensor
            | Iterable[float | torch.Tensor]
            | Callable[[int], float | torch.Tensor]
        ) = 1.0,
        prior_weight: (
            float
            | torch.Tensor
            | Iterable[float | torch.Tensor]
            | Callable[[int], float | torch.Tensor]
        ) = 1.0,
        beta: (
            float
            | torch.Tensor
            | Iterable[float | torch.Tensor]
            | Callable[[int], float | torch.Tensor]
        ) = 1.0,
        prior_param: (
            float
            | torch.Tensor
            | Iterable[float | torch.Tensor]
            | Callable[[int], float | torch.Tensor]
        ) = None,
        sigma_denoiser: (
            float
            | torch.Tensor
            | Iterable[float | torch.Tensor]
            | Callable[[int], float | torch.Tensor]
        ) = None,
        max_iter: int = 100,
        show_progress_bar: bool = False,
        metrics: Sequence[Metric] = None,
        unfold: bool = False,
        trainable_params: Sequence[str] = (
            "stepsize",
            "prior_weight",
            "prior_param",
            "beta",
        ),
        early_stop: bool = False,
        crit_conv: str = "residual",
        thres_conv: float = 1e-5,
        g_first: bool | None = None,  # backward compatibility
        verbose: bool = False,
    ):
        super().__init__(
            data_fidelity=data_fidelity,
            prior=prior,
            first_step=first_step,
            params={
                "stepsize": stepsize,
                "prior_weight": prior_weight,
                "beta": beta,
                "prior_param": prior_param,
            },
            max_iter=max_iter,
            show_progress_bar=show_progress_bar,
            metrics=metrics,
            unfold=unfold,
            trainable_params=trainable_params,
            early_stop=early_stop,
            crit_conv=crit_conv,
            thres_conv=thres_conv,
            g_first=g_first,
            sigma_denoiser=sigma_denoiser,
            verbose=verbose,
        )

    def init_state(self, y, physics, init=None):
        r"""
        Initial primal and scaled dual iterates.

        :param torch.Tensor y: measurements.
        :param deepinv.physics.Physics physics: forward model.
        :param torch.Tensor, tuple init: ``None`` for :math:`x_0 = A^{\top}y`, a tensor :math:`x_0`, or a tuple
            :math:`(x_0, z_0)`. If :math:`z_0` is not given, it is set to zero.
        :return: (dict) state ``{"x": x_0, "z": z_0, "u": x_0}``, with :math:`u_0 = x_0` so that
            :math:`\mathcal{L}_\gamma(u_0, x_0, z_0) = F(x_0)`.
        """
        if init is None:
            x = physics.A_adjoint(y)
            z = torch.zeros_like(x)
        elif isinstance(init, (tuple, list)):
            if len(init) != 2:
                raise ValueError(
                    f"init must be a tensor x_0 or a tuple (x_0, z_0), got a sequence of length {len(init)}."
                )
            x, z = init
        else:
            x, z = init, torch.zeros_like(init)
        return {"x": x, "z": z, "u": x}

    def step(self, state, terms, y, physics, objective=None):
        r"""
        One ADMM iteration.

        :return: (dict) the new state ``{"u": u_{k+1}, "x": x_{k+1}, "z": z_{k+1}}``.
        """
        x, z = state["x"], state["z"]
        stepsize, prior_weight, prior_param = (
            terms["stepsize"],
            terms["prior_weight"],
            terms["prior_param"],
        )
        data_fidelity, prior = terms["data_fidelity"], terms["prior"]
        if self.first_step == "data_fidelity":
            u = data_fidelity.prox(x - z, y, physics, gamma=stepsize)
            x = prior.prox(u + z, prior_param, gamma=stepsize * prior_weight)
        else:
            u = prior.prox(x - z, prior_param, gamma=stepsize * prior_weight)
            x = data_fidelity.prox(u + z, y, physics, gamma=stepsize)
        z = z + terms["beta"] * (u - x)
        return {"u": u, "x": x, "z": z}

    def extra_diagnostics(self, state, terms, y, physics):
        r"""Augmented Lagrangian :math:`\mathcal{L}_\gamma(u_k, x_k, z_k)`, if the prior is explicit."""
        if not self.has_objective:
            return {}
        return {
            "augmented_lagrangian": augmented_lagrangian(
                state["u"],
                state["x"],
                state["z"],
                y,
                physics,
                terms["data_fidelity"],
                terms["prior"],
                terms["prior_weight"],
                terms["stepsize"],
                terms["prior_param"],
                self.first_step,
            )
        }
