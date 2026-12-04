from collections.abc import Callable, Iterable
from typing import Literal, Sequence
import torch
from tqdm import tqdm
from deepinv.loss.metric import Metric
from deepinv.models import Reconstructor
from deepinv.physics import Physics
import warnings
import torch.nn as nn
from deepinv.utils.decorators import _deprecated_alias
from deepinv.optim.prior import ZeroPrior, Prior
from deepinv.optim.data_fidelity import (
    DataFidelity,
    ZeroFidelity,
)
from deepinv.optim_v2.algorithms.base import (
    no_grad_unless_unfold,
    get_iteration_param,
    relative_residual,
    objective as objective_fn,
    stack_history,
)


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


class ADMM(Reconstructor):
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
        super().__init__()
        if g_first is not None:
            warnings.warn(
                "Argument 'g_first' is deprecated and will be removed in a future version. "
                "Use 'first_step' instead.",
                DeprecationWarning,
                stacklevel=3,
            )
            first_step = "prior" if g_first else "data_fidelity"
        if first_step not in ("data_fidelity", "prior"):
            raise ValueError(
                f"first_step must be 'data_fidelity' or 'prior', got {first_step!r}."
            )
        self.first_step = first_step
        self.max_iter = max_iter
        self.show_progress_bar = show_progress_bar
        if metrics is None:
            from deepinv.loss.metric import PSNR

            metrics = (PSNR(),)
        self.metrics = metrics
        # check that metrics have distinct class names
        names = [type(metric).__name__ for metric in metrics]
        if len(set(names)) != len(names):
            raise ValueError(f"Metrics must have distinct class names, got {names}.")
        self.unfold = unfold
        self._init_schedule(
            "stepsize", stepsize, trainable="stepsize" in trainable_params
        )
        self._init_schedule(
            "prior_weight", prior_weight, trainable="prior_weight" in trainable_params
        )
        self._init_schedule("beta", beta, trainable="beta" in trainable_params)
        if sigma_denoiser is not None:
            if prior_param is not None:
                raise TypeError(
                    "Cannot specify both 'prior_param' and 'sigma_denoiser'."
                )
            prior_param = sigma_denoiser
        self._init_schedule(
            "prior_param", prior_param, trainable="prior_param" in trainable_params
        )
        if data_fidelity is None:
            data_fidelity = ZeroFidelity()
        if prior is None:
            prior = ZeroPrior()
        self.data_fidelity = self._init_modules("data_fidelity", data_fidelity)
        self.prior = self._init_modules("prior", prior)
        priors = self.prior if isinstance(self.prior, nn.ModuleList) else [self.prior]
        self.has_objective = all(prior.explicit_prior for prior in priors)

        self.early_stop = early_stop
        self.crit_conv = crit_conv
        self.thres_conv = thres_conv
        if self.crit_conv not in ("residual", "cost"):
            raise ValueError(
                f"crit_conv must be 'residual' or 'cost', got {self.crit_conv!r}."
            )
        if self.crit_conv == "cost" and not self.has_objective:
            raise ValueError("crit_conv='cost' requires an explicit objective.")
        self.verbose = verbose

    def _init_schedule(self, name, param, trainable=False):
        r"""
        Store an iteration-dependent schedule (stepsize, prior weight, ...) as an attribute.

        Iterables (lists, tuples, generators) are converted once into a tensor with
        one value per iteration. If ``trainable`` is ``True``, non-callable values are wrapped
        in a :class:`torch.nn.Parameter` that keeps their shape.
        Callables and existing :class:`torch.nn.Parameter` objects are stored unchanged.

        :param str name: attribute name, e.g. ``"stepsize"``.
        :param float, torch.Tensor, Iterable, Callable param: schedule value.
        :param bool trainable: whether to register the value as a learnable parameter. Default: ``False``.
        """
        if isinstance(param, Iterable) and not isinstance(param, torch.Tensor):
            param = torch.stack([torch.as_tensor(p) for p in param])
        if (
            isinstance(param, torch.Tensor)
            and param.ndim > 0
            and 1 < len(param) < self.max_iter
        ):
            raise ValueError(
                f"The number of elements in the parameter {name} is inferior to max_iter."
            )
        if (
            trainable
            and self.unfold
            and param is not None
            and not callable(param)
            and not isinstance(param, nn.Parameter)
        ):
            param = nn.Parameter(torch.as_tensor(param))
        setattr(self, name, param)

    def _init_modules(self, name, modules):
        r"""
        Store a data-fidelity term or prior, possibly changing at each iteration.

        Sequences are converted into a :class:`torch.nn.ModuleList` with one element per iteration,
        or a single element used at every iteration. Single modules are returned unchanged.
        """
        if not isinstance(modules, (list, tuple, nn.ModuleList)):
            return modules
        if 1 < len(modules) < self.max_iter or len(modules) == 0:
            raise ValueError(
                f"The number of elements in {name} must be 1 or at least max_iter."
            )
        return nn.ModuleList(modules)

    def _get_iteration_terms(self, iteration):
        r"""Return the stepsize, prior weight, beta, prior parameter, data fidelity and prior used at ``iteration``."""
        return (
            get_iteration_param(self.stepsize, iteration),
            get_iteration_param(self.prior_weight, iteration),
            get_iteration_param(self.beta, iteration),
            get_iteration_param(self.prior_param, iteration),
            get_iteration_param(self.data_fidelity, iteration),
            get_iteration_param(self.prior, iteration),
        )

    def _check_conv(self, residual, objective_prev, objective):
        r"""
        Check the convergence criterion.

        :param torch.Tensor residual: relative residual of the last step, shape ``(batch_size,)``.
        :param torch.Tensor objective_prev: objective at the previous iterate.
        :param torch.Tensor objective: objective at the current iterate.
        :return: (bool) ``True`` if the criterion is below ``thres_conv`` for all elements of the batch.
        """
        if self.crit_conv == "residual":
            crit = residual.max()
        else:
            crit = (
                (objective_prev - objective).abs() / (objective_prev.abs() + 1e-06)
            ).max()
        return bool(crit < self.thres_conv)

    @staticmethod
    def _init_iterates(y, physics, init):
        r"""
        Initial primal and scaled dual iterates :math:`(x_0, z_0)`.

        :param torch.Tensor y: measurements.
        :param deepinv.physics.Physics physics: forward model.
        :param torch.Tensor, tuple init: ``None`` for :math:`x_0 = A^{\top}y`, a tensor :math:`x_0`, or a tuple
            :math:`(x_0, z_0)`. If :math:`z_0` is not given, it is set to zero.
        :return: tuple ``(x_0, z_0)``.
        """
        if init is None:
            x = physics.A_adjoint(y)
            return x, torch.zeros_like(x)
        if isinstance(init, (tuple, list)):
            if len(init) != 2:
                raise ValueError(
                    f"init must be a tensor x_0 or a tuple (x_0, z_0), got a sequence of length {len(init)}."
                )
            return init[0], init[1]
        return init, torch.zeros_like(init)

    def step(
        self,
        x,
        z,
        data_fidelity,
        prior,
        stepsize,
        prior_weight,
        beta,
        prior_param,
        y,
        physics,
    ):
        r"""
        One ADMM iteration.

        :return: tuple ``(u, x, z)`` with the updated variables :math:`u_{k+1}, x_{k+1}, z_{k+1}`.
        """
        if self.first_step == "data_fidelity":
            u = data_fidelity.prox(x - z, y, physics, gamma=stepsize)
            x = prior.prox(u + z, prior_param, gamma=stepsize * prior_weight)
        else:
            u = prior.prox(x - z, prior_param, gamma=stepsize * prior_weight)
            x = data_fidelity.prox(u + z, y, physics, gamma=stepsize)
        z = z + beta * (u - x)
        return u, x, z

    @no_grad_unless_unfold
    def forward(
        self,
        y: torch.Tensor,
        physics: Physics,
        init: torch.Tensor | tuple[torch.Tensor, torch.Tensor] = None,
        x_gt: torch.Tensor = None,
        get_diagnostic: bool = False,
        get_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        r"""
        Run ADMM for minimizing :math:`\datafid{x}{y} + \lambda \reg{x}`.

        If ``unfold`` is ``False`` (default), this method runs under :func:`torch.no_grad`: the returned
        reconstruction does not require gradients. Set ``unfold=True`` at initialization to backpropagate
        through the algorithm.

        :param torch.Tensor y: measurements.
        :param deepinv.physics.Physics physics: forward model.
        :param torch.Tensor, tuple init: initial iterate, either a tensor :math:`x_0` (with :math:`z_0 = 0`) or a tuple
            :math:`(x_0, z_0)`. If ``None``, :math:`x_0 = A^{\top}y` and :math:`z_0 = 0`. Default: ``None``.
        :param torch.Tensor x_gt: reference image for metrics. Default: ``None``.
        :param bool get_diagnostic: whether to return the metrics and parameters along iterations. Default: ``False``.
        :param bool get_trajectory: whether to store and return the trajectory in the diagnostic dictionary.
                Implies ``get_diagnostic=True``. Default: ``False``.
        :return: the reconstruction :math:`\hat{x}`. If ``get_diagnostic`` or ``get_trajectory`` is ``True``,
            returns ``(x, diagnostic)`` where ``diagnostic`` is a dictionary with keys:

            - ``"stepsize"``, ``"prior_weight"``, ``"beta"``: values used at each iteration, shape ``(B, K)``,
            - ``"residual"``: :math:`\|x_k - x_{k-1}\| / \|x_k\|`, shape ``(B, K)``,
            - ``"objective"``: :math:`F(x_k)` for :math:`k = 0, \dots, K`, shape ``(B, K + 1)``, if the prior is explicit,
            - ``"augmented_lagrangian"``: :math:`\mathcal{L}_\gamma(u_k, x_k, z_k)` for :math:`k = 0, \dots, K`,
              shape ``(B, K + 1)``, if the prior is explicit, with :math:`u_0 = x_0` so that
              :math:`\mathcal{L}_\gamma(u_0, x_0, z_0) = F(x_0)`,
            - ``"metrics"``: ``{name: values}`` of shape ``(B, K + 1)``, if ``x_gt`` is given,
            - ``"trajectory"``: list of iterates :math:`x_0, \dots, x_K` if ``get_trajectory`` is ``True``, else ``None``.

            :math:`K` is the number of iterations performed.
        """
        x, z = self._init_iterates(y, physics, init)

        get_diagnostic = get_trajectory or get_diagnostic
        trajectory = [x.detach().clone()] if get_trajectory else None

        compute_objective = self.has_objective and (
            get_diagnostic or (self.early_stop and self.crit_conv == "cost")
        )
        compute_lagrangian = self.has_objective and get_diagnostic

        if get_diagnostic:
            stepsize_values = []
            prior_weight_values = []
            beta_values = []
            prior_param_values = []
            objective_values = []
            lagrangian_values = []
            residual_values = []
            if x_gt is None:
                if self.metrics:
                    warnings.warn(
                        "No ground truth provided. Metrics will not be computed.",
                    )
                metric_values = {}
            else:
                metric_values = {type(metric).__name__: [] for metric in self.metrics}

            # fill metrics values for the initial iterate
            with torch.no_grad():
                if x_gt is not None:
                    for metric in self.metrics:
                        metric_values[type(metric).__name__].append(
                            metric(x, x_gt).detach()
                        )

        objective, lagrangian = None, None
        u = x  # u_0 = x_0, so that L(u_0, x_0, z_0) = F(x_0)

        for iteration in tqdm(range(self.max_iter), disable=not self.show_progress_bar):

            stepsize, prior_weight, beta, prior_param, data_fidelity, prior = (
                self._get_iteration_terms(iteration)
            )

            def lagrangian_fn(u, x, z):
                return augmented_lagrangian(
                    u,
                    x,
                    z,
                    y,
                    physics,
                    data_fidelity,
                    prior,
                    prior_weight,
                    stepsize,
                    prior_param,
                    self.first_step,
                )

            # F(x_0). Afterwards, the objective of the previous iteration is reused by the cost criterion.
            if compute_objective and iteration == 0:
                with torch.no_grad():
                    objective = objective_fn(
                        x, y, physics, data_fidelity, prior, prior_weight, prior_param
                    )
                    if get_diagnostic and iteration == 0:
                        objective_values.append(objective)
                        lagrangian_values.append(
                            augmented_lagrangian(
                                u,
                                x,
                                z,
                                y,
                                physics,
                                data_fidelity,
                                prior,
                                prior_weight,
                                stepsize,
                                prior_param,
                                self.first_step,
                            )
                        )

            x_prev, objective_prev = x, objective

            u, x, z = self.step(
                x,
                z,
                data_fidelity,
                prior,
                stepsize,
                prior_weight,
                beta,
                prior_param,
                y,
                physics,
            )

            with torch.no_grad():
                if compute_objective:
                    objective = objective_fn(
                        x, y, physics, data_fidelity, prior, prior_weight, prior_param
                    )
                if compute_lagrangian:
                    lagrangian = augmented_lagrangian(
                        u,
                        x,
                        z,
                        y,
                        physics,
                        data_fidelity,
                        prior,
                        prior_weight,
                        stepsize,
                        prior_param,
                        self.first_step,
                    )

            residual = None
            if get_diagnostic or (self.early_stop and self.crit_conv == "residual"):
                with torch.no_grad():
                    residual = relative_residual(x_prev, x)

            if get_diagnostic:
                with torch.no_grad():
                    residual_values.append(residual)
                    if x_gt is not None:
                        for metric in self.metrics:
                            metric_values[type(metric).__name__].append(
                                metric(x, x_gt).detach()
                            )
                    if objective is not None:
                        objective_values.append(objective.detach())
                    if lagrangian is not None:
                        lagrangian_values.append(lagrangian.detach())

                stepsize_values.append(torch.as_tensor(stepsize).detach().clone())
                prior_weight_values.append(
                    torch.as_tensor(prior_weight).detach().clone()
                )
                beta_values.append(torch.as_tensor(beta).detach().clone())
                if prior_param is not None:
                    prior_param_values.append(
                        torch.as_tensor(prior_param).detach().clone()
                    )

            if get_trajectory:
                trajectory.append(x.detach().clone())

            if self.early_stop and self._check_conv(
                residual, objective_prev, objective
            ):
                if self.verbose:
                    print(
                        f"Iteration {iteration}, convergence criterion reached. Stopping early."
                    )
                break

        batch_size = x.shape[0]

        if not get_diagnostic:
            return x
        diagnostic = {
            "residual": stack_history(residual_values, batch_size),
            "metrics": {
                n: stack_history(v, batch_size) for n, v in metric_values.items()
            },
            "stepsize": stack_history(stepsize_values, batch_size),
            "prior_weight": stack_history(prior_weight_values, batch_size),
            "beta": stack_history(beta_values, batch_size),
            "trajectory": trajectory,
        }
        if objective_values:
            diagnostic["objective"] = stack_history(objective_values, batch_size)
        if lagrangian_values:
            diagnostic["augmented_lagrangian"] = stack_history(
                lagrangian_values, batch_size
            )
        if prior_param_values:
            diagnostic["prior_param"] = stack_history(prior_param_values, batch_size)
        return x, diagnostic
