from __future__ import annotations
from deepinv.utils.tensorlist import zeros_like
import torch
from torch.autograd.function import once_differentiable
from deepinv.utils.tensorlist import TensorList

import warnings
from typing import Callable
from .bicgstab import bicgstab
from .conjugate_gradient import conjugate_gradient
from .lsqr import lsqr
from .minres import minres
from .lsmr import lsmr
from .utils import _as_dim_list, _resolve_stagtol, _batched_dot

# Solver registries: rectangular solvers take (A, AT, ...) and return (x, cond);
# square solvers take (A=H, b, ...) and return x. See least_squares for dispatch.
RECTANGULAR_SOLVERS = {"lsqr": lsqr, "lsmr": lsmr}
SQUARE_SOLVERS = {
    "CG": conjugate_gradient,
    "BiCGStab": bicgstab,
    "minres": minres,
}


def least_squares(
    A: Callable,
    AT: Callable,
    y: torch.Tensor,
    z: torch.Tensor | float | None = 0.0,
    init: torch.Tensor | None = None,
    gamma: float | torch.Tensor | None = None,
    parallel_dim: int = 0,
    AAT: Callable | None = None,
    ATA: Callable | None = None,
    solver: str = "CG",
    max_iter: int = 100,
    tol: float = 1e-6,
    stagtol: float | None = None,
    Aty: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    r"""
    Solves :math:`\min_x \|Ax-y\|^2 + \frac{1}{\gamma}\|x-z\|^2` using the specified solver.

    The solvers are stopped either when :math:`\|Ax-y\| \leq \text{tol} \times \|y\|` or
    when the maximum number of iterations is reached.

    The solution depends on the regularization parameter :math:`\gamma`:

    - If `gamma=None` (:math:`\gamma = \infty`), it solves the unregularized least squares problem :math:`\min_x \|Ax-y\|^2`.
        - If :math:`A` is overcomplete (rows>=columns), it computes the least squares solution :math:`x = (A^{\top}A)^{-1}A^{\top}y`.
        - If :math:`A` is undercomplete (columns>rows), it computes the minimum norm solution :math:`x = A^{\top}(AA^{\top})^{-1}y`.
    - If :math:`0 < \gamma < \infty`, it computes the least squares solution :math:`x = (A^{\top}A + \frac{1}{\gamma}I)^{-1}(A^{\top}y + \frac{1}{\gamma}z)`.

    .. warning::

        If :math:`\gamma \leq 0`, the problem can become non-convex and the solvers are not designed for that.
        A warning is raised, but solvers continue anyway (except for LSQR, which cannot be used for negative :math:`\gamma`).

    .. note::

            If ``gamma`` is a multi-dimensional tensor, then its shape must match that of :math:`A^{\top} y`.
            Spatially varying (multi-dimensional) ``gamma`` is **not supported** by the ``'lsqr'`` and ``'lsmr'`` solvers,
            which only accept a scalar or a per-sample value (one value per batch element).

    Available solvers are:

    - `'CG'`: `Conjugate Gradient <https://en.wikipedia.org/wiki/Conjugate_gradient_method>`_.
    - `'BiCGStab'`: `Biconjugate Gradient Stabilized method <https://en.wikipedia.org/wiki/Biconjugate_gradient_stabilized_method>`_
    - `'lsqr'`: `Least Squares QR <https://www-leland.stanford.edu/group/SOL/software/lsqr/lsqr-toms82a.pdf>`_
    - `'minres'`: `Minimal Residual Method <https://en.wikipedia.org/wiki/Minimal_residual_method>`_
    - `'lsmr'`: `Least Squares Minimal Residual Method <https://web.stanford.edu/group/SOL/software/lsmr/LSMR-SISC-2011.pdf>`_


    .. note::

        `'CG'`, `'minres'`,  and `'BiCGStab'` are used for squared linear systems, while `'lsqr'` and `'lsmr'` are used for rectangular systems.

        If the chosen solver requires a squared system, we map to the problem to the normal equations:
        If the size of :math:`y` is larger than :math:`x` (overcomplete problem), it computes :math:`(A^{\top} A)^{-1} A^{\top} y`,
        otherwise (incomplete problem) it computes :math:`A^{\top} (A A^{\top})^{-1} y`.

    .. note::
        A stagnation eps (configured via ``stagtol``) is used to prevent the algorithm from entering an infinite loop when numerical precision limits prevent further progress.
        This condition is verified via the norm of the search update: :math:`\frac{\|x_{k+1} - x_k\|_2}{\|x_k\|_2} \leq \text{stagtol}`.

    :param Callable A: Linear operator :math:`A` as a callable function.
    :param Callable AT: Adjoint operator :math:`A^{\top}` as a callable function.
    :param torch.Tensor y: input tensor of shape (B, ...)
    :param torch.Tensor z: input tensor of shape (B, ...) or scalar.
    :param torch.Tensor init: (Optional) initial guess for the solver. If None, it is set to a tensor of zeros.
    :param None, float, torch.Tensor gamma: (Optional) inverse regularization parameter. Can be batched (shape (B, ...)) or a scalar.
        If None, it is set to :math:`\infty` (no regularization).
    :param None, int, list[int] parallel_dim: dimensions to be considered as batch dimensions. If None, all dimensions are considered as batch dimensions.
    :param Callable AAT: (Optional) Efficient implementation of :math:`A(A^{\top}(x))`. If not provided, it is computed as :math:`A(A^{\top}(x))`.
    :param Callable ATA: (Optional) Efficient implementation of :math:`A^{\top}(A(x))`. If not provided, it is computed as :math:`A^{\top}(A(x))`.
    :param str solver: solver to be used, options are `'CG'`, `'BiCGStab'`, `'lsqr'`, `'lsmr'` and `'minres'`.
    :param int max_iter: maximum number of iterations.
    :param float tol: relative tolerance for stopping the algorithm based on the size of the residual: :math:`\frac{\|b - Ax_k\|_2}{\|b\|_2} \leq \text{tol}`.
    :param float stagtol: absolute tolerance for stopping the algorithm if iterates stagnate, default via dtype precision.
    :param torch.Tensor Aty: (Optional) precomputed :math:`A^{\top}y`. Only supported by the square solvers (`'CG'`, `'BiCGStab'`, `'minres'`) together with `gamma`. If None, it is computed as ``AT(y)``
    :param kwargs: Keyword arguments to be passed to the solver.
    :return: (:class:`torch.Tensor`) :math:`x` of shape (B, ...).
    """

    stagtol = _resolve_stagtol(stagtol, y)

    parallel_dim = _as_dim_list(parallel_dim)

    if gamma is None:
        gamma = torch.tensor(0.0, device=y.device)
        gamma_provided = False
    else:
        gamma_provided = True

        if not isinstance(gamma, torch.Tensor):
            gamma = torch.tensor(gamma, device=y.device)

        if torch.any(gamma <= 0):
            warnings.warn(
                "Regularization parameter of least squares problem (gamma) should be positive."
                "Otherwise, the problem can become non-convex and the solvers are not designed for that."
                "Continuing anyway..."
            )

    if solver in RECTANGULAR_SOLVERS:  # rectangular solvers (lsqr, lsmr)
        if Aty is not None:
            raise ValueError("`Aty` is only supported by the square solvers.")
        eta = 1 / gamma if gamma_provided else None
        x, _ = RECTANGULAR_SOLVERS[solver](
            A,
            AT,
            y,
            x0=z,
            eta=eta,
            max_iter=max_iter,
            tol=tol,
            stagtol=stagtol,
            parallel_dim=parallel_dim,
            **kwargs,
        )

    elif solver in SQUARE_SOLVERS:  # square solvers (CG, BiCGStab, minres)

        if Aty is None:
            Aty = AT(y)
        elif not gamma_provided:
            raise ValueError("`Aty` can only be provided together with `gamma`.")

        if gamma.ndim > 0:  # if batched gamma
            if isinstance(Aty, TensorList):
                batch_size, ndim = Aty[0].size(0), Aty[0].ndim
            else:
                batch_size, ndim = Aty.size(0), Aty.ndim

            if gamma.size(0) != batch_size:
                raise ValueError(
                    "If gamma is batched, its batch size must match the one of y."
                )
            elif gamma.ndim == 1:  # expand gamma to ATy
                gamma = gamma.view([gamma.size(0)] + [1] * (ndim - 1))
            elif gamma.ndim != ndim:
                raise ValueError(
                    f"gamma should either be 0D, 1D, or match same number of dimensions as ATy, but got ndims {gamma.ndim} and {ndim}"
                )

        complete = Aty.shape == y.shape
        overcomplete = Aty.numel() < y.numel()

        if complete and not gamma_provided:
            H = lambda x: A(x)
            b = y
        else:
            if AAT is None:
                AAT = lambda x: A(AT(x))
            if ATA is None:
                ATA = lambda x: AT(A(x))

            if gamma_provided:
                b = Aty + 1 / gamma * z
                H = lambda x: ATA(x) + 1 / gamma * x
                overcomplete = False
            else:
                if solver == "CG":
                    warnings.warn(
                        "A is not regularized and solver is CG."
                        "Division by zero may occur."
                        "Continuing anyway..."
                    )
                if not overcomplete:
                    warnings.warn(
                        "A is undercomplete."
                        "This will determine the least-norm solution instead of the least squares solution."
                        "Continuing anyway..."
                    )
                    H = lambda x: AAT(x)
                    b = y
                else:
                    H = lambda x: ATA(x)
                    b = Aty

        x = SQUARE_SOLVERS[solver](
            A=H,
            b=b,
            init=init,
            max_iter=max_iter,
            tol=tol,
            stagtol=stagtol,
            parallel_dim=parallel_dim,
            **kwargs,
        )

        if not gamma_provided and not overcomplete and not complete:
            x = AT(x)

    else:
        raise ValueError(
            f"Solver {solver} not recognized. Choose between 'CG', 'minres', 'lsqr', 'lsmr', and 'BiCGStab'."
        )
    return x


class LeastSquaresSolver(torch.autograd.Function):
    r"""
    Custom autograd function for the least squares solver to enable O(1) memory backward propagation using implicit differentiation.

    The forward pass solves the following problem using :func:`deepinv.optim.linear.least_squares`:

    .. math::

        \min_x \|A_\theta x - y \|^2 + \frac{1}{\gamma} \|x - z\|^2

    where :math:`A_\theta` is a linear operator :class:`deepinv.physics.LinearPhysics` parameterized by :math:`\theta`.

    .. note::

        This function uses a :func:`least squares <deepinv.optim.linear.least_squares>` solver under the hood, which supports various solvers such as Conjugate Gradient (CG), BiCGStab, LSQR, and MinRes (see :func:`deepinv.optim.linear.least_squares` for more details).

    The backward pass computes the gradients with respect to the inputs using implicit differentiation.
    """

    # NOTE: the physics parameters are handled as side-effects (not inputs/outputs of the autograd function)
    # we add a dummy input tensor `trigger` to trigger backward when needed (i.e. when physics parameters require grad)
    @staticmethod
    def forward(
        ctx,
        physics,
        y: torch.Tensor,
        z: torch.Tensor,
        init: torch.Tensor,
        gamma: float | torch.Tensor,
        trigger: torch.Tensor = None,
        extra_kwargs: dict = None,
    ):

        kwargs = extra_kwargs if extra_kwargs is not None else {}

        with torch.no_grad():
            solution = least_squares(
                A=physics.A,
                AT=physics.A_adjoint,
                y=y,
                z=z,
                init=init,
                gamma=gamma,
                AAT=physics.A_A_adjoint,
                ATA=physics.A_adjoint_A,
                **kwargs,
            )

        # Save tensors only
        gamma_orig_shape = gamma.shape
        # For broadcasting with other tensors. Note we already have checked gamma shapes
        # in forward, so the following is just for gamma batched but not shaped.
        if gamma.ndim == 1:
            if isinstance(solution, TensorList):
                ndim = solution[0].ndim
            else:
                ndim = solution.ndim
            gamma = gamma.view([gamma.size(0)] + [1] * (ndim - 1))

        ctx.save_for_backward(solution, y, z, gamma)
        # Save other non-tensor contexts
        ctx.physics = physics
        ctx.kwargs = {k: v for k, v in kwargs.items() if k != "Aty"}
        # Aty is a forward-only precomputed A^T y
        ctx.gamma_orig_shape = gamma_orig_shape

        return solution

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h, y, z, gamma = ctx.saved_tensors
        physics = ctx.physics
        solver = ctx.kwargs.get("solver", "CG")

        # Solve (A^T A + I/gamma) mv = grad_output
        with torch.no_grad():
            if solver in SQUARE_SOLVERS:
                # The normal-equations RHS is grad_output itself: pass it as A^T y with z=0.
                # `y` is only used for shape/dtype/device here, its values are never read.
                mv = least_squares(
                    A=physics.A,
                    AT=physics.A_adjoint,
                    y=y,
                    Aty=grad_output,
                    z=0.0,
                    gamma=gamma,
                    AAT=physics.A_A_adjoint,
                    ATA=physics.A_adjoint_A,
                    **ctx.kwargs,
                )
            else:  # lsqr / lsmr need a measurement-space y
                mv = least_squares(
                    A=physics.A,
                    AT=physics.A_adjoint,
                    y=torch.zeros_like(y),
                    z=grad_output * gamma,
                    gamma=gamma,
                    AAT=physics.A_A_adjoint,
                    ATA=physics.A_adjoint_A,
                    **ctx.kwargs,
                )

        # Build grads aligned with inputs: (physics, y, z, gamma, solver, max_iter, tol, ..., **kwargs)
        needs = ctx.needs_input_grad
        grads = [None] * len(needs)

        # dL/dy = A mv
        if needs[1]:
            grads[1] = physics.A(mv)

        # dL/dz = (1/gamma) mv
        if needs[2]:
            grads[2] = mv / gamma

        # dL/dgamma = <mv, h - z> / gamma^2
        if needs[4]:
            grad_gamma = (_batched_dot(mv, h, [0]) - _batched_dot(mv, z, [0])).real
            grad_gamma = grad_gamma.view(-1, *[1] * (mv.ndim - 1)) / (
                gamma**2
            )  # (B, 1, ..., 1)

            # If gamma was batched in the forward, we return a batched grad
            if len(ctx.gamma_orig_shape) > 0:
                grad_gamma = grad_gamma.view(ctx.gamma_orig_shape)
            # gamma was a scalar in the forward, we accumulate all grads to return a scalar, similar to
            # torch autograd behavior for broadcasted inputs
            else:
                grad_gamma = torch.sum(grad_gamma).view(())
            grads[4] = grad_gamma

        # Optional: implicit grads w.r.t physics parameters (side-effect accumulation)
        params = [
            p for p in getattr(physics, "buffers", lambda: [])() if p.requires_grad
        ]
        if params:
            # pseudo-loss = - <mv, A^T (A h - y)>
            h_det = h.detach()
            y_det = y.detach()
            with torch.enable_grad():
                pseudo = -torch.vdot(
                    mv.flatten(), physics.A_adjoint(physics.A(h_det) - y_det).flatten()
                ).real
            g_params = torch.autograd.grad(
                pseudo, params, retain_graph=False, allow_unused=True
            )
            for p, g in zip(params, g_params, strict=True):
                if g is not None:
                    g_det = g.detach()
                    if not p.is_leaf and not p.retains_grad:
                        # Avoid warning when reading .grad on non-leaf tensors.
                        p.retain_grad()
                    if p.grad is None:
                        p.grad = g_det
                    else:
                        p.grad = p.grad + g_det

        return tuple(grads)


# wrapper of the autograd function for easier use
def least_squares_implicit_backward(
    physics,
    y: torch.Tensor,
    z: torch.Tensor = None,
    init: torch.Tensor = None,
    gamma: float | torch.Tensor = None,
    **kwargs,
) -> torch.Tensor:
    r"""
    Least squares solver with O(1) memory backward propagation using implicit differentiation.
    The function is similar to :func:`deepinv.optim.linear.least_squares` for the forward pass, but uses implicit differentiation for the backward pass, which reduces memory consumption to O(1) in the number of iterations.

    This function supports backpropagation with respect to the inputs :math:`y`, :math:`z` and :math:`\gamma` and also with respect to the parameters of the physics operator :math:`A_\theta` if they require gradients. See :ref:`sphx_glr_auto_examples_unfolded_demo_unfolded_constant_memory.py` and the notes below for more details.

    Let :math:`h(z, y, \theta, \gamma)` denote the output of the least squares solver, i.e. the solution of the following problem:

    .. math::

        h(z, y, \theta, \gamma) = \underset{x}{\arg\min} \; \frac{\gamma}{2}\|A_\theta x-y\|^2 + \frac{1}{2}\|x-z\|^2

    When the forward least-squares solver converges to the exact minimizer, we have the following closed-form expressions for :math:`h(z, y, \theta, \gamma)`:

    .. math::

        h(z, y, \theta, \gamma) = \left( A_\theta^{\top} A_\theta + \frac{1}{\gamma} I \right)^{-1} \left( A_\theta^{\top} y + \frac{1}{\gamma} z \right)

    Let :math:`M` denote the inverse :math:`\left( A_\theta^T A_\theta + \frac{1}{\gamma} I \right)^{-1}`. In the forward, we need to compute the vector-Jacobian products (VJPs), which can be computed as follows:

    .. math::

        \left( \frac{\partial h}{\partial z} \right)^{\top} v               &= \frac{1}{\gamma} M v \\
        \left( \frac{\partial h}{\partial y} \right)^{\top} v               &= A_\theta M v \\
        \left( \frac{\partial h}{\partial \gamma} \right)^{\top} v          &=   (h - z)^\top M  v / \gamma^2 \\
        \left( \frac{\partial h}{\partial \theta} \right)^{\top} v          &= \frac{\partial p}{\partial \theta}

    where :math:`p =  (y - A_\theta h)^{\top} A_\theta M v` and :math:`\frac{\partial p}{\partial \theta}` can be computed using the standard backpropagation mechanism (autograd).

    .. note::

        This function only supports first-order gradients. Higher-order gradients are not supported. If you need higher-order gradients, please use :func:`deepinv.optim.linear.least_squares` instead but be aware that it requires storing all intermediate iterates, which can be memory-intensive.

    .. note::

        This function also supports implicit gradients with respect to the parameters of the physics operator :math:`A_\theta` if they require gradients. This is useful for learning the physics parameters in an end-to-end fashion. The gradients are accumulated in-place in the `.grad` attribute of the parameters of the physics operator. To make this work, the function takes as input the physics operator itself (not just its matmul functions) and checks if any of its parameters require gradients. If so, it triggers the backward pass accordingly.

    .. warning::

        Implicit gradients can be incorrect if the least squares solver does not converge sufficiently. Make sure to set the `max_iter` and `tol` parameters of the least squares solver appropriately to ensure convergence. You can monitor the convergence by setting `verbose=True` in the least squares solver via `kwargs`. If the solver does not converge, the implicit gradients can be very inaccurate and lead to divergence of the training.

    .. warning::

        This function does not support :class:`deepinv.utils.TensorList` inputs yet. If you use :class:`deepinv.utils.TensorList` as inputs, the function will fall back to standard least squares with full backpropagation.

    .. tip::

        If you do not need gradients with respect to the physics parameters, you can set `requires_grad=False` for all parameters of the physics operator to avoid the additional backward pass. This can save some computation time.

    .. tip::

        Training unfolded network with implicit differentiation can reduce memory consumption significantly, especially when using many iterations. On GPU, we can expect a memory reduction factor of about 2x-3x compared to standard backpropagation and a speed-up of about 1.2x-1.5x. The exact numbers depend on the problem and the number of iterations.

    :param deepinv.physics.LinearPhysics physics: physics operator :class:`deepinv.physics.LinearPhysics`.
    :param torch.Tensor y: input tensor of shape (B, ...)
    :param torch.Tensor, float, int, None  z: input tensor of shape (B, ...). Default is `None`, which corresponds to a zero tensor.
    :param None, torch.Tensor init: Optional initial guess, only used for the forward pass. Default is `None`, which corresponds to a zero initialization.
    :param None, float, torch.Tensor gamma: regularization parameter :math:`\gamma > 0`. Default is `None`. Can be batched (shape (B, ...)) or a scalar.
    :param kwargs: additional arguments to be passed to the least squares solver.

    :return: (:class:`torch.Tensor`) :math:`x` of shape (B, ...), the solution of the least squares problem.
    """

    if z is None:
        # To get correct shape
        z = zeros_like(physics.A_adjoint(y))
    elif isinstance(z, float) or isinstance(z, int):
        z = torch.full_like(physics.A_adjoint(y), fill_value=float(z))
    if init is None:
        init = zeros_like(z)

    # NOTE: TensorList not supported by autograd function, we fall back to standard least_squares in this case for now
    if isinstance(y, TensorList):
        warnings.warn(
            "Warning: least_squares_implicit_backward does not support TensorList inputs. Falling back to standard least_squares with full backpropagation."
        )
        return least_squares(
            A=physics.A,
            AT=physics.A_adjoint,
            y=y,
            z=z,
            init=init,
            gamma=gamma,
            AAT=physics.A_A_adjoint,
            ATA=physics.A_adjoint_A,
            **kwargs,
        )

    physics_requires_grad_params = any(
        p.requires_grad for p in getattr(physics, "buffers", lambda: [])()
    )
    # NOTE: backward is triggered if any of the inputs require grad
    # When input tensors (y, z, gamma) do not require grad and we want to do backward w.r.t physics parameters, we need to trigger it manually by a dummy tensor.
    trigger_backward = (
        y.requires_grad
        or z.requires_grad
        or (isinstance(gamma, torch.Tensor) and gamma.requires_grad)
        or physics_requires_grad_params
    )
    if trigger_backward:
        trigger = torch.ones(1, device=y.device, dtype=y.dtype).requires_grad_(
            True
        )  # Dummy tensor to trigger backward
    else:
        trigger = torch.ones(1, device=y.device, dtype=y.dtype)
    extra_kwargs = kwargs if kwargs else None
    dtype = y.dtype if not torch.is_complex(y) else y.real.dtype
    if gamma is None:
        gamma = torch.zeros((), device=y.device, dtype=dtype)
    if isinstance(gamma, torch.Tensor) and gamma.ndim > 0:
        if gamma.size(0) != y.size(0):
            raise ValueError(
                "If gamma is batched, its batch size must match the one of y."
            )
    if not isinstance(gamma, torch.Tensor):
        gamma = torch.as_tensor(gamma, device=y.device, dtype=dtype)
    return LeastSquaresSolver.apply(physics, y, z, init, gamma, trigger, extra_kwargs)
