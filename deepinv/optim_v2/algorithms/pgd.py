import warnings
from collections.abc import Callable, Iterable
from typing import Literal, Sequence

import torch

from deepinv.loss.metric import Metric
from deepinv.optim.data_fidelity import DataFidelity
from deepinv.optim.prior import Prior
from deepinv.optim_v2.algorithms.base import BaseOptim
from deepinv.optim_v2.backtracking import Backtracking
from deepinv.utils.decorators import _deprecated_alias


class PGD(BaseOptim):
    r"""
    Proximal gradient descent for minimizing :math:`\datafid{x}{y} + \lambda \reg{x}` where :math:`\datafid{x}{y}` is the data-fidelity term, :math:`\reg{x}` is the regularization term.

    If the attribute ``first_step`` is set to ``"data_fidelity"`` (by default), the PGD iterations are given by

    .. math::

        x_{k+1} = \operatorname{prox}_{\gamma\lambda g}
        (x_k - \gamma\nabla f(x_k)).

    If the attribute ``first_step`` is set to ``"prior"``, the functions :math:`\datafid` and :math:`\reg` are inverted in the previous iteration.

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

    Backtracking can be used to adapt the stepsize at each iteration. Backtracking consists in choosing
    the largest stepsize :math:`\gamma` such that, at each iteration, sufficient decrease of the cost function :math:`F` is achieved.
    For example, for Armijo backtracking, set ``backtracking=Armijo()``. See :class:`deepinv.optim_v2.Armijo` for details.

    .. note::
        To use backtracking, the optimized function (i.e., both the data-fidelity and prior) must be explicit and provide a computable cost for the current iterate.
        If the prior is not explicit (e.g. a denoiser) i.e. its attribute ``has_objective`` is set to ``False``, backtracking is automatically disabled.

    .. note::
        The objective is only computed if the data-fidelity and the prior are explicit. It may change along the
        iterations if ``prior_weight`` or ``prior_param`` is given as a callable or as a sequence of several values,
        or if ``prior`` or ``data_fidelity`` is given as a sequence of several distinct instances (repeating the same
        instance, e.g. ``[prior] * max_iter``, is not considered a change). In this case, the objective of iteration
        :math:`k` is used at iteration :math:`k`, so that backtracking compares values of the same objective.

    :param deepinv.optim.DataFidelity | Sequence[deepinv.optim.DataFidelity] data_fidelity: data-fidelity term :math:`\datafid`,
        or a sequence of data-fidelity terms, one per iteration. A sequence must contain either a single element,
        used at every iteration, or at least ``max_iter`` elements. A sequence of distinct instances makes the objective
        iteration-dependent (see the notes above). If ``None``, the data-fidelity term is set to
        :class:`deepinv.optim.ZeroFidelity`, which is equivalent to no data-fidelity term. Default: ``None``.
    :param deepinv.optim.Prior | Sequence[deepinv.optim.Prior] prior: prior term :math:`\reg`,
        or a sequence of prior terms, one per iteration. A sequence must contain either a single element, used at every iteration,
        or at least ``max_iter`` elements. A sequence of distinct instances makes the objective iteration-dependent
        (see the notes above). If ``None``, the prior term is set to :class:`deepinv.optim.ZeroPrior`, which is equivalent to
        no prior term. Default: ``None``.
    :param str first_step: ``"data_fidelity"`` or ``"prior"``, indicating which term is used for the first gradient step.
        if ``"data_fidelity"``, the gradient step is on the data-fidelity term and the proximal step is on the prior.
        If ``"prior"``, the gradient step is on the prior and the proximal step is on the data-fidelity term.
        Default: ``"data_fidelity"``.
    :param float, torch.Tensor, Iterable, Callable stepsize: gradient stepsize
        :math:`\gamma`, as a constant, one value per iteration, or a callable
        receiving the zero-based iteration index. Default: ``1.0``.
    :param float, torch.Tensor, Iterable, Callable prior_weight: prior weight :math:`\lambda`, with the same forms as ``stepsize``.
        ``lambda_reg`` is accepted as a deprecated alias. Default: ``1.0``.
    :param float, torch.Tensor, Iterable, Callable prior_param: optional parameter to pass to the prior, e.g. noise level for a denoiser.
        ``g_param`` is accepted as a deprecated alias. Default: ``None``.
    :param float, torch.Tensor, Iterable, Callable sigma_denoiser: alias of ``prior_param`` for denoiser priors.
        Cannot be used together with ``prior_param``. Default: ``None``.
    :param int max_iter: number of iterations. Default: ``100``.
    :param bool show_progress_bar: display iteration progress. Default: ``False``.
    :param Sequence metrics: DeepInv metrics to evaluate after each iteration. By default, PSNR is computed. Metrics must have distinct class names. Default: ``None``.
    :param Backtracking | None backtracking: Backtracking algorithm to use for stepsize adaptation,
        or ``None`` for a fixed stepsize. Default: ``None``.
    :param bool unfold: whether to unfold the algorithm. If ``True``, the computational graph is kept through the
        iterations, so that gradients can be backpropagated through the algorithm, and the parameters listed in
        ``trainable_params`` are registered as learnable :class:`torch.nn.Parameter`. If ``False``, the iterations
        run under :func:`torch.no_grad` and the output does not require gradients. Default: ``False``.
    :param Sequence[str] trainable_params: when ``unfold`` is ``True``, this is the list of parameter names to register as learnable parameters, between ``"stepsize"``,``"prior_weight"`` and ``"prior_param"``.
        Default: ``["stepsize", "prior_weight", "prior_param"]``. For no trainable parameters, set to an empty list ``[]``.
        This does not affect the parameters of ``data_fidelity`` and ``prior``.
    :param bool early_stop: whether to stop the algorithm early if the solution has converged. Default: ``False``.
    :param str crit_conv: convergence criterion to be used for claiming convergence, either ``"residual"`` (residual
        of the iterate norm) or ``"cost"`` (on the cost function). Default: ``"residual"``.
    :param float thres_conv: convergence threshold for the chosen convergence criterion. Default: ``1e-5``.
    :param bool verbose: whether to print convergence information at each iteration. Default: ``False``.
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
        backtracking: Backtracking | None = None,
        unfold: bool = False,
        trainable_params: Sequence[str] = ("stepsize", "prior_weight", "prior_param"),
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
        self.backtracking = backtracking
        if not self.has_objective and self.backtracking is not None:
            warnings.warn("The prior is not explicit. Backtracking is disabled.")
            self.backtracking = None

    @property
    def requires_objective(self):
        r"""Backtracking needs the objective at the current iterate."""
        return self.backtracking is not None

    def _prox_grad(self, x, grad, terms, y, physics):
        r"""Proximal gradient update from ``x`` with the gradient ``grad`` of the smooth term."""
        stepsize, prior_weight = terms["stepsize"], terms["prior_weight"]
        if self.first_step == "data_fidelity":
            return terms["prior"].prox(
                x - stepsize * grad, terms["prior_param"], gamma=stepsize * prior_weight
            )
        return terms["data_fidelity"].prox(
            x - stepsize * prior_weight * grad, y, physics, gamma=stepsize
        )

    def step(self, state, terms, y, physics, objective=None):
        r"""
        One proximal gradient iteration, with backtracking on the stepsize if ``backtracking`` is set.

        The accepted stepsize is written in ``terms["stepsize"]``. If no candidate is accepted, a warning is raised
        and the algorithm stops.
        """
        x = state["x"]
        grad = (
            terms["data_fidelity"].grad(x, y, physics)
            if self.first_step == "data_fidelity"
            else terms["prior"].grad(x, terms["prior_param"])
        )
        if self.backtracking is None:
            return {"x": self._prox_grad(x, grad, terms, y, physics)}

        for _ in range(self.backtracking.max_steps):
            x_next = self._prox_grad(x, grad, terms, y, physics)
            with torch.no_grad():
                objective_next = self._objective(x_next, terms, y, physics)
                accepted = self.backtracking.accept(
                    x,
                    x_next,
                    terms["stepsize"],
                    objective_x=objective,
                    objective_candidate=objective_next,
                )
            if accepted:
                return {"x": x_next, "objective": objective_next}
            terms["stepsize"] = self.backtracking.update(terms["stepsize"])
            if self.verbose:
                print(
                    f"Backtracking: stepsize reduced to {float(terms['stepsize']):.3e}"
                )
        warnings.warn(
            f"Backtracking failed after {self.backtracking.max_steps} trials. Stopping."
        )
        return None
