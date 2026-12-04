import functools
import warnings
from collections.abc import Iterable
from typing import Literal, Sequence

import torch
from torch import nn
from tqdm import tqdm

from deepinv.loss.metric import Metric
from deepinv.models import Reconstructor
from deepinv.physics import Physics
from deepinv.optim.prior import ZeroPrior, Prior
from deepinv.optim.data_fidelity import DataFidelity, ZeroFidelity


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


class BaseOptim(Reconstructor):
    r"""
    Base class for iterative algorithms minimizing :math:`\datafid{x}{y} + \lambda \reg{x}`.

    This class implements what is common to all algorithms: the iteration-dependent parameters and terms, the
    main loop, the objective, the metrics and diagnostics, the trajectory and early stopping. An algorithm is
    defined by its state and by one iteration:

    - :meth:`init_state` returns the initial state, a dictionary of tensors that contains at least the current
      estimate ``"x"`` (e.g. ``{"x": x, "z": z}`` for a primal-dual algorithm). By default, :math:`x_0 = A^{\top}y`.
    - :meth:`step` performs one iteration and returns the new state. It must be implemented by subclasses.

    Optionally, subclasses can override :attr:`requires_objective` if :meth:`step` needs the objective at the
    current iterate (e.g. for backtracking), and :meth:`extra_diagnostics` to record algorithm-specific quantities
    (e.g. an augmented Lagrangian) along the iterations.

    The iteration-dependent parameters (stepsize, prior weight, ...) are given as a dictionary ``params``. Each one is
    stored as an attribute and can be a constant, one value per iteration, or a callable receiving the zero-based
    iteration index. At each iteration, the parameters and the data-fidelity and prior terms of the iteration are
    passed to :meth:`step` in the dictionary ``terms``.

    :param deepinv.optim.DataFidelity | Sequence[deepinv.optim.DataFidelity] data_fidelity: data-fidelity term,
        or a sequence of data-fidelity terms, one per iteration. If ``None``, :class:`deepinv.optim.ZeroFidelity`.
    :param deepinv.optim.Prior | Sequence[deepinv.optim.Prior] prior: prior term, or a sequence of prior terms,
        one per iteration. If ``None``, :class:`deepinv.optim.ZeroPrior`.
    :param str first_step: ``"data_fidelity"`` or ``"prior"``, which term is used first in an iteration.
    :param dict params: iteration-dependent parameters ``{name: value}``, e.g. ``{"stepsize": 1.0, "prior_weight": 1.0,
        "prior_param": None}``. A ``"prior_param"`` entry can also be given with ``sigma_denoiser``.
    :param int max_iter: number of iterations. Default: ``100``.
    :param bool show_progress_bar: display iteration progress. Default: ``False``.
    :param Sequence metrics: DeepInv metrics to evaluate after each iteration. By default, PSNR is computed.
    :param bool unfold: whether to keep the computational graph through the iterations and register the
        ``trainable_params`` as :class:`torch.nn.Parameter`. Default: ``False``.
    :param Sequence[str] trainable_params: names of the parameters to register as learnable when ``unfold`` is ``True``.
        If ``None``, all the parameters in ``params``. Default: ``None``.
    :param bool early_stop: whether to stop the algorithm early if the solution has converged. Default: ``False``.
    :param str crit_conv: ``"residual"`` or ``"cost"``. Default: ``"residual"``.
    :param float thres_conv: convergence threshold. Default: ``1e-5``.
    :param bool g_first: deprecated, use ``first_step``. Default: ``None``.
    :param sigma_denoiser: alias of the ``"prior_param"`` parameter. Default: ``None``.
    :param bool verbose: whether to print convergence information. Default: ``False``.
    """

    def __init__(
        self,
        data_fidelity: DataFidelity | Sequence[DataFidelity] = None,
        prior: Prior | Sequence[Prior] = None,
        first_step: Literal["data_fidelity", "prior"] = "data_fidelity",
        params: dict | None = None,
        max_iter: int = 100,
        show_progress_bar: bool = False,
        metrics: Sequence[Metric] = None,
        unfold: bool = False,
        trainable_params: Sequence[str] | None = None,
        early_stop: bool = False,
        crit_conv: str = "residual",
        thres_conv: float = 1e-5,
        g_first: bool | None = None,
        sigma_denoiser=None,
        verbose: bool = False,
    ):
        super().__init__()
        if g_first is not None:
            warnings.warn(
                "Argument 'g_first' is deprecated and will be removed in a future version. "
                "Use 'first_step' instead.",
                DeprecationWarning,
                stacklevel=4,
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
        names = [type(metric).__name__ for metric in metrics]
        if len(set(names)) != len(names):
            raise ValueError(f"Metrics must have distinct class names, got {names}.")
        self.unfold = unfold

        params = dict(params or {})
        if sigma_denoiser is not None:
            if params.get("prior_param") is not None:
                raise TypeError(
                    "Cannot specify both 'prior_param' and 'sigma_denoiser'."
                )
            params["prior_param"] = sigma_denoiser
        if trainable_params is None:
            trainable_params = tuple(params)
        self.param_names = tuple(params)
        for name, value in params.items():
            self._init_schedule(name, value, trainable=name in trainable_params)

        if data_fidelity is None:
            data_fidelity = ZeroFidelity()
        if prior is None:
            prior = ZeroPrior()
        self.data_fidelity = self._init_modules("data_fidelity", data_fidelity)
        self.prior = self._init_modules("prior", prior)
        priors = self.prior if isinstance(self.prior, nn.ModuleList) else [self.prior]
        self.has_objective = all(prior.explicit_prior for prior in priors)
        self.varying_objective = not all(
            _is_constant(getattr(self, name, None))
            for name in ("prior_weight", "prior_param", "data_fidelity", "prior")
        )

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

    # ------------------------------------------------------------------ #
    # Algorithm-specific: to be implemented / overridden by subclasses.   #
    # ------------------------------------------------------------------ #

    def init_state(self, y, physics, init=None):
        r"""
        Initial state of the algorithm.

        :param torch.Tensor y: measurements.
        :param deepinv.physics.Physics physics: forward model.
        :param torch.Tensor init: initial iterate :math:`x_0`. If ``None``, :math:`x_0 = A^{\top}y`.
        :return: (dict) state, containing at least the current estimate ``"x"``.
        """
        return {"x": physics.A_adjoint(y) if init is None else init}

    def step(self, state, terms, y, physics, objective=None):
        r"""
        One iteration of the algorithm.

        :param dict state: current state, e.g. ``{"x": x_k}``.
        :param dict terms: parameters of the iteration (e.g. ``terms["stepsize"]``) and its ``"data_fidelity"`` and
            ``"prior"`` terms. If the parameters actually used differ from the scheduled ones (e.g. a stepsize reduced
            by backtracking), update ``terms`` in place so that the diagnostics record the values used.
        :param torch.Tensor y: measurements.
        :param deepinv.physics.Physics physics: forward model.
        :param torch.Tensor objective: objective at ``state["x"]`` with the terms of this iteration if
            :attr:`requires_objective` is ``True``, else the objective of the previous iteration or ``None``.
        :return: (dict) the new state, or ``None`` to stop the algorithm and keep the current state. If the step
            already computed the objective at the new iterate, it can be returned in the ``"objective"`` key of the
            new state to avoid computing it again.
        """
        raise NotImplementedError("Subclasses of BaseOptim must implement step().")

    @property
    def requires_objective(self):
        r"""Whether :meth:`step` needs the objective at the current iterate, e.g. for backtracking."""
        return False

    def extra_diagnostics(self, state, terms, y, physics):
        r"""
        Algorithm-specific quantities recorded in the diagnostics at each iterate.

        :return: (dict) ``{name: values}`` with values of shape ``(batch_size,)``. Default: no extra quantity.
        """
        return {}

    # ------------------------------------------------------------------ #
    # Common to all algorithms.                                          #
    # ------------------------------------------------------------------ #

    def _init_schedule(self, name, param, trainable=False):
        r"""
        Store an iteration-dependent parameter (stepsize, prior weight, ...) as an attribute.

        Iterables (lists, tuples, generators) are converted once into a tensor with
        one value per iteration. If ``trainable`` is ``True`` and ``unfold`` is ``True``, non-callable values are
        wrapped in a :class:`torch.nn.Parameter` that keeps their shape.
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
        r"""Return the parameters, data fidelity and prior used at ``iteration``, as a dictionary."""
        terms = {
            name: get_iteration_param(getattr(self, name), iteration)
            for name in self.param_names
        }
        terms["data_fidelity"] = get_iteration_param(self.data_fidelity, iteration)
        terms["prior"] = get_iteration_param(self.prior, iteration)
        return terms

    def _objective(self, x, terms, y, physics):
        r"""Objective :math:`F(x)` with the terms of an iteration."""
        return objective(
            x,
            y,
            physics,
            terms["data_fidelity"],
            terms["prior"],
            terms.get("prior_weight", 1.0),
            terms.get("prior_param"),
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

    @no_grad_unless_unfold
    def forward(
        self,
        y: torch.Tensor,
        physics: Physics,
        init=None,
        x_gt: torch.Tensor = None,
        get_diagnostic: bool = False,
        get_trajectory: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict]:
        r"""
        Run the algorithm.

        If ``unfold`` is ``False`` (default), this method runs under :func:`torch.no_grad`: the returned
        reconstruction does not require gradients. Set ``unfold=True`` at initialization to backpropagate
        through the algorithm.

        :param torch.Tensor y: measurements.
        :param deepinv.physics.Physics physics: forward model.
        :param init: initialization, see :meth:`init_state`. Default: ``None``.
        :param torch.Tensor x_gt: reference image for metrics. Default: ``None``.
        :param bool get_diagnostic: whether to return the metrics and parameters along iterations. Default: ``False``.
        :param bool get_trajectory: whether to store and return the trajectory in the diagnostic dictionary.
                Implies ``get_diagnostic=True``. Default: ``False``.
        :return: the reconstruction :math:`\hat{x}`. If ``get_diagnostic`` or ``get_trajectory`` is ``True``,
            returns ``(x, diagnostic)`` where ``diagnostic`` is a dictionary with keys:

            - one key per parameter (e.g. ``"stepsize"``, ``"prior_weight"``) with the values used, shape ``(B, K)``,
              except for parameters set to ``None``,
            - ``"residual"``: :math:`\|x_k - x_{k-1}\| / \|x_k\|`, shape ``(B, K)``,
            - ``"objective"``: :math:`F(x_k)` for :math:`k = 0, \dots, K`, shape ``(B, K + 1)``, if the objective is
              explicit, where :math:`x_k` is evaluated with the parameters and terms of the iteration that produced it,
            - the keys of :meth:`extra_diagnostics`, shape ``(B, K + 1)``,
            - ``"metrics"``: ``{name: values}`` of shape ``(B, K + 1)``, if ``x_gt`` is given,
            - ``"trajectory"``: list of iterates :math:`x_0, \dots, x_K` if ``get_trajectory`` is ``True``, else ``None``.

            :math:`K` is the number of iterations performed.
        """
        state = self.init_state(y, physics, init)

        get_diagnostic = get_trajectory or get_diagnostic
        trajectory = [state["x"].detach().clone()] if get_trajectory else None

        compute_objective = self.has_objective and (
            get_diagnostic
            or self.requires_objective
            or (self.early_stop and self.crit_conv == "cost")
        )

        if get_diagnostic:
            param_values = {name: [] for name in self.param_names}
            objective_values = []
            extra_values = {}
            residual_values = []
            if x_gt is None:
                if self.metrics:
                    warnings.warn(
                        "No ground truth provided. Metrics will not be computed.",
                    )
                metric_values = {}
            else:
                metric_values = {type(metric).__name__: [] for metric in self.metrics}
                with torch.no_grad():
                    for metric in self.metrics:
                        metric_values[type(metric).__name__].append(
                            metric(state["x"], x_gt).detach()
                        )

        objective = None

        for iteration in tqdm(range(self.max_iter), disable=not self.show_progress_bar):
            terms = self._get_iteration_terms(iteration)

            # F(x_0). If the objective varies along the iterations and the step needs it (e.g. backtracking),
            # F_{k+1}(x_k) is computed to compare values of the same function. Otherwise, F_k(x_k) is reused.
            if compute_objective and (
                iteration == 0 or (self.varying_objective and self.requires_objective)
            ):
                with torch.no_grad():
                    objective = self._objective(state["x"], terms, y, physics)
            if get_diagnostic and iteration == 0:
                with torch.no_grad():
                    if objective is not None:
                        objective_values.append(objective)
                    for name, value in self.extra_diagnostics(
                        state, terms, y, physics
                    ).items():
                        extra_values[name] = [value.detach()]

            x_prev, objective_prev = state["x"], objective

            new_state = self.step(state, terms, y, physics, objective)
            if new_state is None:
                break
            objective = new_state.pop("objective", None)
            state = new_state

            if compute_objective and objective is None:
                with torch.no_grad():
                    objective = self._objective(state["x"], terms, y, physics)

            residual = None
            if get_diagnostic or (self.early_stop and self.crit_conv == "residual"):
                with torch.no_grad():
                    residual = relative_residual(x_prev, state["x"])

            if get_diagnostic:
                with torch.no_grad():
                    residual_values.append(residual)
                    for metric in self.metrics if x_gt is not None else ():
                        metric_values[type(metric).__name__].append(
                            metric(state["x"], x_gt).detach()
                        )
                    if objective is not None:
                        objective_values.append(objective.detach())
                    for name, value in self.extra_diagnostics(
                        state, terms, y, physics
                    ).items():
                        extra_values[name].append(value.detach())
                for name in self.param_names:
                    if terms[name] is not None:
                        param_values[name].append(
                            torch.as_tensor(terms[name]).detach().clone()
                        )

            if get_trajectory:
                trajectory.append(state["x"].detach().clone())

            if self.early_stop and self._check_conv(
                residual, objective_prev, objective
            ):
                if self.verbose:
                    print(
                        f"Iteration {iteration}, convergence criterion reached. Stopping early."
                    )
                break

        x = state["x"]
        if not get_diagnostic:
            return x
        batch_size = x.shape[0]
        diagnostic = {
            "residual": stack_history(residual_values, batch_size),
            "metrics": {
                n: stack_history(v, batch_size) for n, v in metric_values.items()
            },
            "trajectory": trajectory,
        }
        for name in self.param_names:
            if getattr(self, name) is not None:
                diagnostic[name] = stack_history(param_values[name], batch_size)
        if objective_values:
            diagnostic["objective"] = stack_history(objective_values, batch_size)
        for name, values in extra_values.items():
            diagnostic[name] = stack_history(values, batch_size)
        return x, diagnostic
