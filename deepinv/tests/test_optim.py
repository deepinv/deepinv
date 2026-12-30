import pytest
import torch
import warnings
from torch.utils.data import DataLoader
import deepinv as dinv
from deepinv.optim import DataFidelity, PDCP
from deepinv.optim.data_fidelity import (
    L2,
    IndicatorL2,
    L1,
    AmplitudeLoss,
    ZeroFidelity,
    ItohFidelity,
)
from deepinv.optim.prior import Prior, PnP, RED
from deepinv.optim.optim_iterators import GDIteration
from deepinv.tests.test_physics import find_operator
from deepinv.optim.linear import least_squares, least_squares_implicit_backward

import copy


def test_data_fidelity_l2(device):
    data_fidelity = L2()

    # 1. Testing value of the loss for a simple case
    # Define two points
    x = torch.Tensor([[1], [4]]).unsqueeze(0).to(device)
    y = torch.Tensor([[1], [1]]).unsqueeze(0).to(device)

    # Create a measurement operator
    A = torch.Tensor([[2, 0], [0, 0.5]]).to(device)
    A_forward = lambda v: A @ v
    A_adjoint = lambda v: A.transpose(0, 1) @ v

    # Define the physics model associated to this operator
    physics = dinv.physics.LinearPhysics(A=A_forward, A_adjoint=A_adjoint)
    assert torch.allclose(data_fidelity(x, y, physics), torch.Tensor([1.0]).to(device))

    # Compute the gradient of f
    grad_dA = data_fidelity.grad(
        x, y, physics
    )  # print(grad_dA) gives [[[2.0000], [0.5000]]]

    # Compute the proximity operator of f
    prox_dA = data_fidelity.prox(
        x, y, physics, gamma=1.0
    )  # print(prox_dA) gives [[[0.6000], [3.6000]]]

    # 2. Testing trivial operations on f and not f\circ A
    gamma = 1.0
    assert torch.allclose(
        data_fidelity.d.prox(x, y, gamma), (x + gamma * y) / (1 + gamma)
    )
    assert torch.allclose(data_fidelity.d.grad(x, y), x - y)

    # 3. Testing the value of the proximity operator for a nonsymmetric linear operator
    # Create a measurement operator
    B = torch.Tensor([[2, 1], [-1, 0.5]]).to(device)
    B_forward = lambda v: B @ v
    B_adjoint = lambda v: B.transpose(0, 1) @ v

    # Define the physics model associated to this operator
    physics = dinv.physics.LinearPhysics(A=B_forward, A_adjoint=B_adjoint)

    # Compute the proximity operator manually (closed form formula)
    Id = torch.eye(2).to(device)
    manual_prox = (Id + gamma * B.transpose(0, 1) @ B).inverse() @ (
        x + gamma * B.transpose(0, 1) @ y
    )

    # Compute the deepinv proximity operator
    deepinv_prox = data_fidelity.prox(x, y, physics, gamma=gamma)

    assert torch.allclose(deepinv_prox, manual_prox)

    # 4. Testing the gradient of the loss
    grad_deepinv = data_fidelity.grad(x, y, physics)
    grad_manual = B.transpose(0, 1) @ (B @ x - y)

    assert torch.allclose(grad_deepinv, grad_manual)

    # 5. Testing the torch autograd implementation of the gradient
    def dummy_torch_l2(x, y):
        return (
            0.5 * torch.linalg.vector_norm((B @ (x - y)).flatten(), dim=-1, ord=2) ** 2
        )

    torch_loss = DataFidelity(d=dummy_torch_l2)
    torch_loss_grad = torch_loss.d.grad(x, y)
    grad_manual = B.transpose(0, 1) @ (B @ (x - y))
    assert torch.allclose(torch_loss_grad, grad_manual)

    # 6. Testing the torch autograd implementation of the prox

    torch_loss = DataFidelity(d=dummy_torch_l2)
    torch_loss_prox = torch_loss.d.prox(
        x, y, gamma=gamma, stepsize_inter=0.1, max_iter_inter=1000, tol_inter=1e-6
    )

    manual_prox = (Id + gamma * B.transpose(0, 1) @ B).inverse() @ (
        x + gamma * B.transpose(0, 1) @ B @ y
    )

    assert torch.allclose(torch_loss_prox, manual_prox)

    # 7. Testing that d.prox / d.grad and prox_d / grad_d are consistent
    assert torch.allclose(
        data_fidelity.d.prox(x, y, gamma=1.0),
        data_fidelity.prox_d(x, y, physics, gamma=1.0),
    )
    assert torch.allclose(
        data_fidelity.d.grad(x, y),
        data_fidelity.grad_d(
            x,
            y,
        ),
    )


def test_data_fidelity_indicator(device):
    # Define two points
    x = torch.Tensor([[1], [4]]).unsqueeze(0).to(device)
    y = torch.Tensor([[1], [1]]).unsqueeze(0).to(device)

    # Redefine the data fidelity with a different radius
    radius = 0.5
    data_fidelity = IndicatorL2(radius=radius)

    # Create a measurement operator
    A = torch.Tensor([[2, 0], [0, 0.5]]).to(device)
    A_forward = lambda v: A @ v
    A_adjoint = lambda v: A.transpose(0, 1) @ v

    # Define the physics model associated to this operator
    physics = dinv.physics.LinearPhysics(A=A_forward, A_adjoint=A_adjoint)

    # Test values of the loss for points inside and outside the l2 ball
    assert data_fidelity(x, y, physics) == 1e16
    assert data_fidelity(x / 2, y, physics) == 0
    assert data_fidelity.d(x, y, radius=1) == 1e16
    assert data_fidelity.d(x, y, radius=3.1) == 0

    # 2. Testing trivial operations on f (and not f \circ A)
    x_proj = torch.Tensor([[[1.0], [1 + radius]]]).to(device)
    assert torch.allclose(data_fidelity.d.prox(x, y), x_proj)

    # 3. Testing the proximity operator of the f \circ A
    data_fidelity = IndicatorL2(radius=0.5)

    x = torch.Tensor([[1], [4]]).unsqueeze(0).to(device)
    y = torch.Tensor([[1], [1]]).unsqueeze(0).to(device)

    A = torch.Tensor([[2, 0], [0, 0.5]]).to(device)
    A_forward = lambda v: A @ v
    A_adjoint = lambda v: A.transpose(0, 1) @ v
    physics = dinv.physics.LinearPhysics(A=A_forward, A_adjoint=A_adjoint)

    # Define the physics model associated to this operator
    x_proj = torch.Tensor([[[0.5290], [2.9932]]]).to(device)
    dfb_proj = data_fidelity.prox(x, y, physics, max_iter=1000, crit_conv=1e-12)
    assert torch.allclose(x_proj, dfb_proj, atol=1e-4)
    assert (
        torch.linalg.vector_norm((A_forward(dfb_proj) - y).flatten(), dim=-1, ord=2)
        <= radius + 1e-6
    )

    # 4. Testing that d.prox / d.grad and prox_d / grad_d are consistent
    assert torch.allclose(
        data_fidelity.d.prox(x, y, gamma=1.0),
        data_fidelity.prox_d(x, y, physics, gamma=1.0),
    )


def test_data_fidelity_l1(device):
    # Define two points
    x = torch.Tensor([[[1], [4], [-0.5]]]).to(device)
    y = torch.Tensor([[[1], [1], [1]]]).to(device)

    data_fidelity = L1()
    assert torch.allclose(data_fidelity.d(x, y), (x - y).abs().sum())

    A = torch.Tensor([[2, 0, 0], [0, -0.5, 0], [0, 0, 1]]).to(device)
    A_forward = lambda v: A @ v
    A_adjoint = lambda v: A.transpose(0, 1) @ v

    # Define the physics model associated to this operator
    physics = dinv.physics.LinearPhysics(A=A_forward, A_adjoint=A_adjoint)
    Ax = A_forward(x)
    assert data_fidelity(x, y, physics) == (Ax - y).abs().sum()

    # Check sub-differential
    grad_manual = torch.sign(x - y)
    assert torch.allclose(data_fidelity.d.grad(x, y), grad_manual)

    # Check prox
    threshold = 0.5
    prox_manual = torch.Tensor([[[1.0], [3.5], [0.0]]]).to(device)
    assert torch.allclose(data_fidelity.d.prox(x, y, gamma=threshold), prox_manual)

    # Testing that d.prox / d.grad and prox_d / grad_d are consistent
    assert torch.allclose(
        data_fidelity.d.prox(x, y, gamma=1.0),
        data_fidelity.prox_d(x, y, physics, gamma=1.0),
    )
    assert torch.allclose(
        data_fidelity.d.grad(x, y),
        data_fidelity.grad_d(
            x,
            y,
        ),
    )


def test_data_fidelity_zero(device):
    # Define two points
    x = torch.Tensor([[[1], [4], [-0.5]]]).to(device)
    y = torch.Tensor([[[1], [1], [1]]]).to(device)

    data_fidelity = ZeroFidelity()
    assert data_fidelity.d(x, y) == 0.0

    A = torch.Tensor([[2, 0, 0], [0, -0.5, 0], [0, 0, 1]]).to(device)
    A_forward = lambda v: A @ v
    A_adjoint = lambda v: A.transpose(0, 1) @ v

    # Define the physics model associated to this operator
    physics = dinv.physics.LinearPhysics(A=A_forward, A_adjoint=A_adjoint)
    assert data_fidelity(x, y, physics) == 0.0

    # Check sub-differential
    grad_manual = torch.zeros_like(x)
    assert torch.allclose(data_fidelity.d.grad(x, y), grad_manual)

    # Check prox
    threshold = 0.5
    prox_manual = x
    assert torch.allclose(data_fidelity.d.prox(x, y, gamma=threshold), prox_manual)

    # Testing that d.prox / d.grad and prox_d / grad_d are consistent
    assert torch.allclose(
        data_fidelity.d.prox(x, y, gamma=1.0),
        data_fidelity.prox_d(x, y, physics, gamma=1.0),
    )
    assert torch.allclose(
        data_fidelity.d.grad(x, y),
        data_fidelity.grad_d(
            x,
            y,
        ),
    )


def test_zero_prior():
    A = torch.eye(3, dtype=torch.float64)

    def A_forward(v):
        return A @ v

    def A_adjoint(v):
        return A.T @ v

    physics = dinv.physics.LinearPhysics(A=A_forward, A_adjoint=A_adjoint)
    data_fidelity = dinv.optim.data_fidelity.L2()
    params_algo = {"stepsize": 0.5, "lambda": 1.0}
    iterator = GDIteration()
    optimalgo = dinv.optim.BaseOptim(
        iterator,
        data_fidelity=data_fidelity,
        params_algo=params_algo,
    )
    for _ in range(10):
        x = torch.randn((3,), dtype=torch.float64)
        xhat = optimalgo(x, physics)
        assert torch.allclose(xhat, x)


@pytest.mark.parametrize(
    "potential",
    [
        dinv.optim.BregmanL2(),
        dinv.optim.BurgEntropy(),
        dinv.optim.NegEntropy(),
        # generic potential, whose conjugate and its gradient are computed by internal gradient descent
        dinv.optim.Potential(
            fn=lambda x: 0.5 * torch.sum(x.reshape(x.shape[0], -1) ** 2, dim=-1)
        ),
    ],
)
def test_potential_conjugate(potential, device):
    x = torch.rand((2, 1, 4, 4), device=device) + 0.1
    grad = potential.grad(x)
    # grad h^* is the inverse of grad h
    assert torch.allclose(potential.grad_conj(grad), x, atol=1e-4)
    # Fenchel-Young equality h^*(grad h(x)) = <x, grad h(x)> - h(x)
    inner = torch.sum((x * grad).reshape(x.shape[0], -1), dim=-1)
    assert torch.allclose(potential.conjugate(grad), inner - potential(x), atol=1e-4)


@pytest.mark.parametrize(
    "potential",
    [dinv.optim.BregmanL2(), dinv.optim.BurgEntropy(), dinv.optim.NegEntropy()],
)
def test_potential_closed_form_gradients(potential, device):
    x = torch.rand((2, 1, 4, 4), device=device) + 0.1
    y = potential.grad(x)
    # closed-form grad h and grad h^* against automatic differentiation of h and h^*
    assert torch.allclose(y, dinv.optim.Potential(fn=potential.fn).grad(x), atol=1e-4)
    assert torch.allclose(
        potential.grad_conj(y),
        dinv.optim.Potential(fn=potential.conjugate).grad(y),
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "potential",
    [
        dinv.optim.BregmanL2(),
        dinv.optim.Potential(
            fn=lambda x: 0.5 * torch.sum(x.reshape(x.shape[0], -1) ** 2, dim=-1)
        ),
    ],
)
def test_potential_prox(potential, device):
    # for h = 1/2 ||x||^2, prox_{gamma h}(x) = x / (1 + gamma) and prox_{gamma (lamb h)^*}(x) = lamb x / (lamb + gamma)
    x = torch.randn((2, 1, 4, 4), device=device)
    gamma, lamb = 1.0, 0.5
    kwargs = {"max_iter_inter": 200, "tol_inter": 1e-7}
    assert torch.allclose(
        potential.prox(x, gamma=lamb, **kwargs), x / (1 + lamb), atol=1e-4
    )
    assert torch.allclose(
        potential.prox_conjugate(x, gamma=gamma, lamb=lamb, **kwargs),
        lamb * x / (lamb + gamma),
        atol=1e-4,
    )


def test_tvprior_gradient(device):
    """Test the TVPrior gradient against autodiff away from constant regions."""
    prior = dinv.optim.TVPrior()
    x = torch.tensor(
        [[[[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]]],
        dtype=torch.float64,
        device=device,
    )
    # The image is zero except for the center pixel, so that we have both
    # zero finite difference everywhere except for the center pixel
    x.requires_grad_()

    grad_value = prior.grad(x)
    grad_autodiff = torch.func.grad(lambda z: prior.fn(z)[0])(x)

    nonzero_diff = torch.zeros_like(x, dtype=torch.bool)
    nonzero_diff[..., 1, 1] = True
    zero_diff = ~nonzero_diff

    assert (~zero_diff[nonzero_diff]).all()
    assert torch.allclose(grad_value[nonzero_diff], grad_autodiff[nonzero_diff])
    assert torch.isnan(grad_autodiff[zero_diff]).all()
    assert torch.isfinite(grad_value[zero_diff]).all()
    assert torch.isfinite(grad_value).all()


def test_data_fidelity_amplitude_loss(device):
    r"""
    Tests if the gradient computed with grad_d method of amplitude loss is consistent with the autograd gradient.

    :param device: (torch.device) cpu or cuda:x
    :return: assertion error if the relative difference between the two gradients is more than 1e-5
    """
    # essential to enable autograd
    with torch.enable_grad():
        x = torch.randn(
            (1, 1, 3, 3), dtype=torch.cfloat, device=device, requires_grad=True
        )
        physics = dinv.physics.RandomPhaseRetrieval(
            m=10, img_size=(1, 3, 3), device=device
        )
        loss = AmplitudeLoss()
        func = lambda x: loss(x, torch.ones_like(physics(x)), physics)[0]
        grad_value = torch.func.grad(func)(x)
        jvp_value = loss.grad(x, torch.ones_like(physics(x)), physics)
    assert torch.isclose(grad_value[0], jvp_value, rtol=1e-5).all()


@pytest.mark.parametrize("mode", ["floor", "round"])
def test_itoh_fidelity(device, mode):
    r"""
    Tests if the gradient computed with grad_d method of Itoh fidelity is consistent with the autograd gradient.

    :param device: (torch.device) cpu or cuda:x
    :return: assertion error if the relative difference between the two gradients is more than 1e-5
    """
    # essential to enable autograd
    with torch.enable_grad():
        x = torch.randn(
            (1, 1, 3, 3), dtype=torch.float32, device=device, requires_grad=True
        )
        physics = dinv.physics.SpatialUnwrapping(threshold=1.0, mode=mode)
        loss = ItohFidelity(threshold=1.0)
        y = torch.ones_like(physics(x)) * 0.1
        _, vjp_func = torch.func.vjp(loss.D, x)
        vjp_value = vjp_func(loss.grad_d(loss.D(x), y, physics))[0]
        grad_value = loss.grad(x, y, physics)
    assert torch.isclose(grad_value[0], vjp_value, rtol=1e-5).all()

    x_dagger = loss.D_dagger(y)
    assert x_dagger.shape == x.shape

    x_prox = loss.prox(x, y, physics, gamma=1.0)
    assert x_prox.shape == x.shape


# we do not test CP (Chambolle-Pock) as we have a dedicated test (due to more specific optimality conditions)
OPTIM_ALGO = [
    "GD",
    "PGD",
    "ADMM",
    "DRS",
    "HQS",
    "FISTA",
    "MD",
    "PMD",
]
OPTIM_ALGO_PARAMS = [
    (algo, anderson)
    for algo in OPTIM_ALGO
    for anderson in ([True, False] if algo in ["PGD", "HQS", "GD"] else [False])
]


def test_fixed_point_backtracking(device):
    stepsize = 4.0
    iteration_indices = []

    def iterator(X, *args):
        x = X["est"][0] + stepsize
        return {"est": (x,), "cost": None}

    iterator.cost_fn = None

    def backtracking_check(X_prev, X):
        nonlocal stepsize
        if stepsize > 1.0:
            stepsize *= 0.5
            return False
        return True

    fixed_point = dinv.optim.FixedPoint(
        iterator=iterator,
        update_params_fn=lambda it: iteration_indices.append(it),
        init_iterate_fn=lambda init, **kwargs: {"est": (init,), "cost": None},
        init_metrics_fn=lambda X, **kwargs: [],
        update_metrics_fn=lambda m, _, X, **kwargs: m + [X["est"][0].clone()],
        backtracking_check_fn=backtracking_check,
        max_iter=2,
        early_stop=False,
        backtracking_config=dinv.optim.BacktrackingConfig(max_iter=20),
    )
    x0 = torch.zeros(1, device=device)

    X, metrics = fixed_point(init=x0, compute_metrics=True)

    assert torch.equal(X["est"][0], torch.full_like(x0, 2.0))
    assert iteration_indices == [0, 0, 0, 1]
    assert len(metrics) == fixed_point.max_iter
    assert torch.equal(torch.stack(metrics), x0.new_tensor([[1.0], [2.0]]))
    assert stepsize == 1.0


@pytest.mark.parametrize(
    "name_algo, and_acc",
    OPTIM_ALGO_PARAMS,
)
def test_optim_algo(name_algo, and_acc, imsize, dummy_dataset, device):
    for g_first in [True, False]:
        # Define two points
        x = torch.tensor([[[10], [10]]], dtype=torch.float64)

        # Create a measurement operator
        B = torch.tensor([[2, 1], [-1, 0.5]], dtype=torch.float64)
        B_forward = lambda v: B @ v
        B_adjoint = lambda v: B.transpose(0, 1) @ v

        # Define the physics model associated to this operator
        physics = dinv.physics.LinearPhysics(A=B_forward, A_adjoint=B_adjoint)
        y = physics(x)

        data_fidelity = L2()  # The data fidelity term

        def prior_g(x, *args, **kwargs):
            ths = 0.1
            return ths * torch.linalg.vector_norm(x.view(x.shape[0], -1), dim=-1, ord=1)

        prior = Prior(g=prior_g)  # The prior term
        rng = torch.Generator(x.device).manual_seed(123)
        lipschitz_const = physics.compute_sqnorm(x, tol=1e-4, rng=rng).item()

        if name_algo == "FISTA":
            stepsize = 0.9 / lipschitz_const
            sigma = None
        else:  # Note that not all other algos need such constraints on parameters, but we use these to check that the computations are correct
            stepsize = 1.9 / lipschitz_const
            sigma = None

        lambda_reg = 0.9
        max_iter = 1000
        optimalgo = getattr(dinv.optim, name_algo)(
            prior=prior,
            data_fidelity=data_fidelity,
            max_iter=max_iter,
            crit_conv="residual",
            thres_conv=1e-11,
            verbose=True,
            stepsize=stepsize,
            lambda_reg=lambda_reg,
            g_param=sigma,
            early_stop=True,
            g_first=g_first,
            anderson_acceleration=and_acc,
        )

        # Run the optimization algorithm
        with torch.no_grad():
            x = optimalgo(y, physics)

        assert optimalgo.has_converged

        # Compute the subdifferential of the regularisation at the limit point of the algorithm.

        if name_algo == "HQS":
            # In this case, the algorithm does not converge to the minimum of :math:`f+\lambda g` but to that of
            # :math:` M_{\tau f}+ \lambda g` where :math:` M_{\tau f}` denotes the Moreau envelope of :math:`f` with parameter :math:`\tau`.
            # Beware, these are not fetch automatically here but handwritten in the test.
            # The optimality condition is then :math:`0 \in M_{\tau f}(x)+ \lambda \partial g(x)`
            if not g_first:
                subdiff = prior.grad(x)
                moreau_grad = (
                    x - data_fidelity.prox(x, y, physics, gamma=stepsize)
                ) / (
                    stepsize
                )  # Gradient of the moreau envelope
                assert torch.allclose(
                    moreau_grad, -lambda_reg * subdiff, atol=1e-8
                )  # Optimality condition
            else:
                subdiff = data_fidelity.grad(x, y, physics)
                moreau_grad = (x - prior.prox(x, gamma=lambda_reg * stepsize)) / (
                    lambda_reg * stepsize
                )  # Gradient of the moreau envelope
                assert torch.allclose(
                    lambda_reg * moreau_grad, -subdiff, atol=1e-8
                )  # Optimality condition
        else:
            subdiff = prior.grad(x)
            # In this case, the algorithm converges to the minimum of :math:`f+\lambda g`.
            # The optimality condition is then :math:`0 \in  \nabla f(x)+ \lambda \partial g(x)`
            grad_deepinv = data_fidelity.grad(x, y, physics)
            print(grad_deepinv)
            print(-lambda_reg * subdiff)
            assert torch.allclose(
                grad_deepinv, -lambda_reg * subdiff, atol=1e-8
            )  # Optimality condition


def test_denoiser(imsize, dummy_dataset, device):
    dataloader = DataLoader(
        dummy_dataset, batch_size=1, shuffle=False, num_workers=0
    )  # 1. Generate a dummy dataset
    test_sample = next(iter(dataloader))["x"]

    physics = dinv.physics.Denoising()  # 2. Set a physical experiment (here, denoising)
    y = physics(test_sample).type(test_sample.dtype).to(device)

    ths = 2.0

    model = dinv.models.TGVDenoiser(n_it_max=5000, verbose=True, crit=1e-4)

    x = model(y, ths)  # 3. Apply the model we want to test

    # For debugging
    # plot = False
    # if plot:
    #     imgs = []
    #     imgs.append(torch2cpu(y[0, :, :, :].unsqueeze(0)))
    #     imgs.append(torch2cpu(x[0, :, :, :].unsqueeze(0)))
    #
    #     titles = ["Input", "Output"]
    #     num_im = 2
    #     plot_debug(
    #         imgs, shape=(1, num_im), titles=titles, row_order=True, save_dir=None
    #     )

    assert model.has_converged


# GD not implemented for this one
@pytest.mark.parametrize(
    "pnp_algo",
    ["PGD", "HQS", "DRS", "ADMM", "PDCP", "FISTA"],
)
def test_pnp_algo(pnp_algo, imsize, dummy_dataset, device):
    pytest.importorskip("ptwt")

    # 1. Generate a dummy dataset
    dataloader = DataLoader(dummy_dataset, batch_size=1, shuffle=False, num_workers=0)
    test_sample = next(iter(dataloader))["x"].to(device)

    # 2. Set a physical experiment (here, deblurring)
    physics = dinv.physics.Blur(
        dinv.physics.functional.gaussian_blur(sigma=(2, 0.1), angle=45.0),
        device=device,
        padding="circular",
    )
    y = physics(test_sample)
    max_iter = 1000
    # Note: results are better for sigma_denoiser=0.001, but it takes longer to run.
    sigma_denoiser = torch.tensor([[0.1]])
    stepsize = 1.0
    lambda_reg = 1.0

    data_fidelity = L2()

    # here the prior model is common for all iterations
    prior = PnP(denoiser=dinv.models.WaveletDenoiser(wv="db8", level=3, device=device))

    if pnp_algo == "PDCP":
        stepsize_dual = 1.0
        x_init = physics.A_adjoint(y)
        u_init = y
        init = (x_init, x_init, u_init)
        pnp = getattr(dinv.optim, pnp_algo)(
            prior=prior,
            data_fidelity=data_fidelity,
            max_iter=max_iter,
            thres_conv=1e-4,
            verbose=True,
            stepsize=stepsize,
            stepsize_dual=stepsize_dual,
            g_param=sigma_denoiser,
            lambda_reg=lambda_reg,
            early_stop=True,
        )
    else:
        init = None
        pnp = getattr(dinv.optim, pnp_algo)(
            prior=prior,
            data_fidelity=data_fidelity,
            max_iter=max_iter,
            thres_conv=1e-4,
            verbose=True,
            stepsize=stepsize,
            g_param=sigma_denoiser,
            lambda_reg=lambda_reg,
            early_stop=True,
        )

    x = pnp(y, physics, init=init)

    # # For debugging  # Remark: to get nice results, lower sigma_denoiser to 0.001
    # plot = True
    # if plot:
    #     imgs = []
    #     imgs.append(torch2cpu(y[0, :, :, :].unsqueeze(0)))
    #     imgs.append(torch2cpu(x[0, :, :, :].unsqueeze(0)))
    #     imgs.append(torch2cpu(test_sample[0, :, :, :].unsqueeze(0)))
    #
    #     titles = ["Input", "Output", "Groundtruth"]
    #     num_im = 3
    #     plot_debug(
    #         imgs, shape=(1, num_im), titles=titles, row_order=True, save_dir=None
    #     )

    assert pnp.has_converged


def get_prior(prior_name, device="cpu"):
    if prior_name == "L1Prior":
        prior = dinv.optim.prior.L1Prior()
    elif prior_name == "L12Prior":
        prior = dinv.optim.prior.L12Prior(l2_axis=1)  # l2 on channels
    elif prior_name == "Tikhonov":
        prior = dinv.optim.prior.Tikhonov()
    elif prior_name == "TVPrior":
        prior = dinv.optim.prior.TVPrior()
    elif prior_name == "SmoothedTVPrior":
        prior = dinv.optim.prior.SmoothedTVPrior()
    elif prior_name == "TVL1Prior":
        prior = dinv.optim.prior.TVL1Prior()
    elif "wavelet" in prior_name.lower():
        pytest.importorskip(
            "ptwt",
            reason="This test requires pytorch_wavelets. It should be "
            "installed with `pip install "
            "git+https://github.com/fbcotter/pytorch_wavelets.git`",
        )
        if prior_name == "WaveletPrior":
            prior = dinv.optim.prior.WaveletPrior(wv="db8", level=3, device=device)
        elif prior_name == "WaveletDictPrior":
            prior = dinv.optim.prior.WaveletPrior(
                wv=["db1", "db4", "db8"], level=3, device=device
            )
    elif prior_name == "ZeroPrior":
        prior = dinv.optim.prior.ZeroPrior()

    return prior


@pytest.mark.parametrize(
    "pnp_algo",
    ["PGD", "HQS", "DRS", "ADMM", "PDCP", "FISTA"],
)
@pytest.mark.parametrize(
    "prior_name",
    [
        "L1Prior",
        "L12Prior",
        "Tikhonov",
        "TVPrior",
        "TVL1Prior",
        "SmoothedTVPrior",
        "WaveletPrior",
        "WaveletDictPrior",
        "ZeroPrior",
    ],
)
def test_priors_algo(pnp_algo, prior_name, imsize, dummy_dataset, device):
    # 1. Generate a dummy dataset
    dataloader = DataLoader(dummy_dataset, batch_size=1, shuffle=False, num_workers=0)
    test_sample = next(iter(dataloader))["x"].to(device)

    # 2. Set a physical experiment (here, deblurring)
    physics = dinv.physics.Blur(
        dinv.physics.functional.gaussian_blur(sigma=(2.0, 0.1), angle=45.0),
        padding="circular",
        device=device,
    )
    y = physics(test_sample)
    max_iter = 1000
    # Note: results are better for sigma_denoiser=0.001, but it takes longer to run.
    # sigma_denoiser = torch.tensor([[0.1]])
    sigma_denoiser = torch.tensor([[1.0]], device=device)
    stepsize = 1.0
    lambda_reg = 1.0
    thres_conv = 1e-3

    data_fidelity = L2()

    # here the prior model is common for all iterations
    prior = get_prior(prior_name, device=device)
    if prior_name == "ZeroPrior" and pnp_algo == "FISTA":
        max_iter = 4000
    if "TV" in prior_name:
        max_iter = 100
        thres_conv = 1e-2
    if pnp_algo == "PDCP":
        stepsize_dual = 1.0
        x_init = physics.A_adjoint(y)
        u_init = y
        init = (x_init, x_init, u_init)
        opt_algo = getattr(dinv.optim, pnp_algo)(
            prior=prior,
            data_fidelity=data_fidelity,
            max_iter=max_iter,
            thres_conv=thres_conv,
            verbose=True,
            stepsize=stepsize,
            g_param=sigma_denoiser,
            lambda_reg=lambda_reg,
            stepsize_dual=stepsize_dual,
            early_stop=True,
        )
    else:
        init = None
        opt_algo = getattr(dinv.optim, pnp_algo)(
            prior=prior,
            data_fidelity=data_fidelity,
            max_iter=max_iter,
            thres_conv=thres_conv,
            verbose=True,
            stepsize=stepsize,
            g_param=sigma_denoiser,
            lambda_reg=lambda_reg,
            early_stop=True,
        )

    x = opt_algo(y, physics, init=init)

    # # For debugging  # Remark: to get nice results, lower sigma_denoiser to 0.001
    # plot = True
    # if plot:
    #     imgs = []
    #     imgs.append((y[0, :, :, :].unsqueeze(0)))
    #     imgs.append((x[0, :, :, :].unsqueeze(0)))
    #     imgs.append((test_sample[0, :, :, :].unsqueeze(0)))

    #     titles = ["Input", prior_name + pnp_algo, "Groundtruth"]
    #     dinv.utils.plot(
    #         imgs, titles=titles
    #     )

    assert opt_algo.has_converged


@pytest.mark.parametrize("red_algo", ["GD", "PGD", "FISTA"])
def test_red_algo(red_algo, imsize, dummy_dataset, device):
    # This test uses WaveletDenoiser, which requires pytorch_wavelets
    # TODO: we could use a dummy trainable denoiser with a linear layer instead
    pytest.importorskip("ptwt")

    # 1. Generate a dummy dataset
    dataloader = DataLoader(dummy_dataset, batch_size=1, shuffle=False, num_workers=0)
    test_sample = next(iter(dataloader))["x"].to(device)

    # 2. Set a physical experiment (here, deblurring)
    physics = dinv.physics.Blur(
        dinv.physics.functional.gaussian_blur(sigma=(2, 0.1), angle=45.0),
        device=device,
    )
    y = physics(test_sample)
    max_iter = 1000
    sigma_denoiser = 1.0  # Note: results are better for sigma_denoiser=0.001, but it takes longer to run.
    stepsize = 1.0
    lambda_reg = 1.0

    data_fidelity = L2()

    prior = RED(denoiser=dinv.models.WaveletDenoiser(wv="db8", level=3, device=device))
    kwargs = {}

    if red_algo in ("PGD", "FISTA"):
        kwargs["g_first"] = True

    red = getattr(dinv.optim, red_algo)(
        prior=prior,
        data_fidelity=data_fidelity,
        max_iter=max_iter,
        thres_conv=1e-4,
        verbose=True,
        stepsize=stepsize,
        g_param=sigma_denoiser,
        lambda_reg=lambda_reg,
        early_stop=True,
        **kwargs,
    )

    red(y, physics)

    assert red.has_converged


def test_dpir(imsize, dummy_dataset, device):
    # 1. Generate a dummy dataset
    dataloader = DataLoader(dummy_dataset, batch_size=1, shuffle=False, num_workers=0)
    test_sample = next(iter(dataloader))["x"].to(device)

    # 2. Set a physical experiment (here, deblurring)
    physics = dinv.physics.Blur(
        dinv.physics.functional.gaussian_blur(sigma=(2, 0.1), angle=45.0),
        device=device,
        noise_model=dinv.physics.GaussianNoise(0.1),
        padding="circular",
    )
    y = physics(test_sample)
    model = dinv.optim.DPIR(0.1, device=device)
    out = model(y, physics)

    in_psnr = dinv.metric.PSNR()(test_sample, y)
    out_psnr = dinv.metric.PSNR()(out, test_sample)

    assert out_psnr > in_psnr


def test_CP_K(imsize, dummy_dataset, device):
    r"""
    This test checks that the CP algorithm converges to the solution of the following problem:

    .. math::

        \min_x  a(x) + \lambda b(Kx)


    where :math:`a` and :math:`b` are functions and :math:`K` is a linear operator. In this setting, we test both for
    :math:`a(x) = d(Ax-y)` and :math:`b(z) = g(z)`, and for :math:`a(x) = g(x)` and :math:`b(z) = f(z-y)`.
    """

    for g_first in [True, False]:
        # Define two points
        x = torch.tensor([[[10], [10]]], dtype=torch.float64).to(device)

        # Create a measurement operator
        Id_forward = lambda v: v
        Id_adjoint = lambda v: v

        # Define the physics model associated to this operator
        physics = dinv.physics.LinearPhysics(A=Id_forward, A_adjoint=Id_adjoint)
        y = physics(x)

        data_fidelity = L2()  # The data fidelity term

        def prior_g(x, *args, **kwargs):
            ths = 1.0
            return ths * torch.linalg.vector_norm(x.view(x.shape[0], -1), dim=-1, ord=1)

        prior = Prior(g=prior_g)  # The prior term

        # Define a linear operator
        K = torch.tensor([[2, 1], [-1, 0.5]], dtype=torch.float64).to(device)
        K_forward = lambda v: K @ v
        K_adjoint = lambda v: K.transpose(0, 1) @ v

        stepsize = 0.9 / torch.linalg.norm(K, ord=2).item() ** 2
        reg_param = 1.0
        stepsize_dual = 1.0

        lambda_reg = 0.6
        max_iter = 1000

        optimalgo = PDCP(
            prior=prior,
            data_fidelity=data_fidelity,
            max_iter=max_iter,
            crit_conv="residual",
            thres_conv=1e-11,
            verbose=True,
            stepsize=stepsize,
            g_param=reg_param,
            lambda_reg=lambda_reg,
            stepsize_dual=stepsize_dual,
            K=K_forward,
            K_adjoint=K_adjoint,
            early_stop=True,
            g_first=g_first,
        )

        x_init = physics.A_adjoint(y)
        u_init = y
        init = (x_init, x_init, u_init)

        # Run the optimization algorithm
        x = optimalgo(y, physics, init=init)

        print("g_first: ", g_first)
        assert optimalgo.has_converged

        # Compute the subdifferential of the regularisation at the limit point of the algorithm.
        if not g_first:
            subdiff = prior.grad(x)
            grad_deepinv = K_adjoint(
                data_fidelity.grad(K_forward(x), y, physics)
            )  # This test is only valid for differentiable data fidelity terms.
            assert torch.allclose(
                grad_deepinv, -lambda_reg * subdiff, atol=1e-12
            )  # Optimality condition

        else:
            subdiff = K_adjoint(prior.grad(K_forward(x)))
            grad_deepinv = data_fidelity.grad(x, y, physics)
            assert torch.allclose(
                grad_deepinv, -lambda_reg * subdiff, atol=1e-12
            )  # Optimality condition


def test_CP_datafidsplit(imsize, dummy_dataset, device):
    r"""
    This test checks that the CP algorithm converges to the solution of the following problem:

    .. math::

        \min_x d(Ax,y) + \lambda g(x)


    where :math:`d` is a distance function and :math:`g` is a prior term.
    """

    g_first = False
    # Define two points
    x = torch.tensor([[[10], [10]]], dtype=torch.float64).to(device)

    # Create a measurement operator
    A = torch.tensor([[2, 1], [-1, 0.5]], dtype=torch.float64).to(device)
    A_forward = lambda v: A @ v
    A_adjoint = lambda v: A.transpose(0, 1) @ v

    # Define the physics model associated to this operator
    physics = dinv.physics.Denoising()
    y = physics(x)

    data_fidelity = L2()  # The data fidelity term

    def prior_g(x, *args, **kwargs):
        ths = 1.0
        return ths * torch.linalg.vector_norm(x.view(x.shape[0], -1), ord=1, dim=-1)

    prior = Prior(g=prior_g)  # The prior term

    # stepsize = 0.9 / physics.compute_norm(x, tol=1e-4).item()
    stepsize = 0.9 / torch.linalg.norm(A, ord=2).item() ** 2
    reg_param = 1.0
    stepsize_dual = 1.0

    lambda_reg = 0.6
    max_iter = 1000

    optimalgo = PDCP(
        prior=prior,
        data_fidelity=data_fidelity,
        max_iter=max_iter,
        crit_conv="residual",
        thres_conv=1e-11,
        verbose=True,
        stepsize=stepsize,
        g_param=reg_param,
        lambda_reg=lambda_reg,
        stepsize_dual=stepsize_dual,
        K=A_forward,
        K_adjoint=A_adjoint,
        early_stop=True,
        g_first=g_first,
    )

    x_init = physics.A_adjoint(y)
    u_init = y
    init = (x_init, x_init, u_init)

    # Run the optimization algorithm
    x = optimalgo(y, physics, init=init)

    assert optimalgo.has_converged

    # Compute the subdifferential of the regularisation at the limit point of the algorithm.
    subdiff = prior.grad(x)

    grad_deepinv = A_adjoint(
        data_fidelity.d.grad(A_forward(x), y)
    )  # This test is only valid for differentiable data fidelity terms.
    assert torch.allclose(
        grad_deepinv, -lambda_reg * subdiff, atol=1e-12
    )  # Optimality condition


# Specific test for MLEM / OSEM / BSREM because the data-fidelity can only be the Poisson
# likelihood, contrary to e.g. mirror descent which can be tested on L2.
# We also test RDP prior here because it works only for non-negative images.
@pytest.mark.parametrize(
    "algorithm, pre_split, num_subsets, normalize",
    [
        (dinv.optim.MLEM, False, None, False),
        (dinv.optim.OSEM, False, 2, False),
        (dinv.optim.OSEM, True, 2, False),
        (dinv.optim.OSEM, False, 1, False),
        (dinv.optim.OSEM, False, 2, True),
        (dinv.optim.OSEM, True, 2, True),
        (dinv.optim.BSREM, False, 2, False),
        (dinv.optim.BSREM, True, 2, False),
        (dinv.optim.BSREM, False, 1, False),
        (dinv.optim.BSREM, False, 2, True),
        (dinv.optim.BSREM, True, 2, True),
    ],
)
@pytest.mark.parametrize(
    "physics_class",
    [
        dinv.physics.Tomography,
        dinv.physics.TomographyWithAstra,
        dinv.physics.PET,
    ],
)
def test_MLEM_OSEM_BSREM(
    algorithm,
    pre_split,
    num_subsets,
    normalize,
    physics_class,
    device,
):
    imsize = (1, 16, 16)
    if physics_class is dinv.physics.PET:
        pytest.importorskip("parallelproj")
        imsize = (1, 8, 8)
        physics = physics_class(img_size=imsize[-2:], normalize=False, device=device)
        physics.background.fill_(0.4)
        if normalize:
            physics.normalize = True
            physics.operator_norm.fill_(2.0)
    elif physics_class is dinv.physics.TomographyWithAstra:
        pytest.importorskip("astra")
        if device.type != "cuda":
            pytest.skip("TomographyWithAstra requires CUDA")
        physics = physics_class(
            img_size=imsize[-2:],
            angles=8,
            n_detector_pixels=imsize[-1],
            device=device,
            normalize=normalize,
        )
    else:
        physics = physics_class(
            img_width=imsize[-1],
            angles=8,
            device=device,
            circle=True,
            normalize=normalize,
            parallel_computation=False,
        )
    x_true = torch.ones((1, *imsize), device=device)
    y = physics.A(x_true, add_background=physics_class is dinv.physics.PET).clamp(
        min=1e-6
    )
    x_init = (
        x_true
        if physics_class is dinv.physics.PET
        else physics.A_adjoint(y).clamp(min=1e-6)
    )
    algorithm_kwargs = {}
    gain = 0.1 if physics_class is dinv.physics.PET else 1.0
    bkg = physics.background / gain if physics_class is dinv.physics.PET else 1e-6
    data_fidelity = dinv.optim.PoissonLikelihood(gain=gain, bkg=bkg)
    full_y, full_physics = y, physics

    is_subset_algorithm = algorithm in (dinv.optim.OSEM, dinv.optim.BSREM)
    if is_subset_algorithm:
        if pre_split:
            y = dinv.physics.split_measurements(y, physics, num_subsets)
            physics = dinv.physics.split_physics(physics, num_subsets, device=device)
            y = list(y)
        else:
            algorithm_kwargs["num_subsets"] = num_subsets

    max_iter = 1 if physics_class is dinv.physics.PET else 500
    prior = dinv.optim.prior.ZeroPrior()
    lambda_reg = 0.01
    if algorithm is dinv.optim.BSREM:
        prior = dinv.optim.prior.RDP()
        algorithm_kwargs["lambda_reg"] = lambda_reg
        algorithm_kwargs["stepsize"] = [1.0] * max_iter

    model = algorithm(
        data_fidelity=data_fidelity,
        prior=prior,
        max_iter=max_iter,
        crit_conv="cost",
        thres_conv=1e-4,
        early_stop=True,
        **algorithm_kwargs,
    )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="Subsetted physics cannot be normalized.*"
        )
        x_hat, metrics = model(y, physics, init=x_init, compute_metrics=True)
    if physics_class is not dinv.physics.PET:
        assert model.has_converged
    if is_subset_algorithm:
        if pre_split:
            with pytest.raises(ValueError, match="must match"):
                model(y[:-1], physics, init=x_init)
        else:
            with pytest.raises(
                TypeError, match="requires measurements as a torch.Tensor"
            ):
                model(
                    list(dinv.physics.split_measurements(y, physics, num_subsets)),
                    physics,
                )

        if physics_class is dinv.physics.PET and normalize:
            expected_backgrounds = dinv.physics.split_measurements(
                full_physics.background, full_physics, num_subsets
            )
            subset_data_fidelities = model.data_fidelity[0].data_fidelity_list
            for subset_data_fidelity, expected_background in zip(
                subset_data_fidelities, expected_backgrounds, strict=True
            ):
                assert torch.allclose(
                    subset_data_fidelity.bkg,
                    expected_background / subset_data_fidelity.gain,
                )

    expected_data_fidelity = data_fidelity
    expected_cost = expected_data_fidelity(x_hat, full_y, full_physics)
    expected_cost = expected_cost + lambda_reg * prior(x_hat)
    assert metrics["cost"][0][-1] == pytest.approx(expected_cost.item())

    if (
        algorithm is dinv.optim.BSREM
        and physics_class is dinv.physics.Tomography
        and not pre_split
        and num_subsets == 1
    ):
        with pytest.raises(ValueError, match="inferior to max_iter"):
            dinv.optim.BSREM(max_iter=3, stepsize=[1.0, 0.5])


# Specific test for BlindRL because there is no generic test functions for blind
# algorithms at the moment.
@pytest.mark.parametrize("use_fft", [False, True])
@pytest.mark.parametrize("estimate_kernel", [False, True])
def test_BlindRL(device, use_fft, estimate_kernel):
    x_true = torch.zeros((1, 1, 16, 16), device=device)
    x_true[:, :, 4:12, 5:11] = 1.0
    x_true = x_true + 0.1

    # Generate noiseless blurred data with a known kernel.
    k_true = dinv.physics.functional.gaussian_blur(
        psf_size=(5, 5),
        sigma=(1.0, 1.0),
        angle=0.0,
        device=device,
    )
    physics_true = dinv.physics.Blur(
        k_true,
        padding="circular",
        device=device,
    )
    y = physics_true(x_true).clamp_min(1e-8)

    # To check correctness we set one of the two variables to its true value
    # and see that the other one gets reconstructed correctly.
    x0 = x_true.clone() if estimate_kernel else y.clone()
    k0 = torch.ones_like(k_true) / k_true.numel() if estimate_kernel else k_true.clone()
    blindrl = dinv.optim.BlindRL(
        max_iter=200 if estimate_kernel else 2000,
        x_steps=0 if estimate_kernel else 1,
        k_steps=1 if estimate_kernel else 0,
        early_stop=False,
        eps=1e-12,
        use_fft=use_fft,
        init=(x0, k0),
    )
    x_hat, k_hat = blindrl(y)

    assert x_hat.shape == x_true.shape
    assert k_hat.shape == k_true.shape
    assert torch.isfinite(x_hat).all()
    assert torch.isfinite(k_hat).all()
    assert (x_hat >= 0).all()
    assert (k_hat >= 0).all()

    torch.testing.assert_close(
        k_hat.flatten(1).sum(dim=1),
        torch.ones(k_hat.shape[0], device=device),
    )
    torch.testing.assert_close(
        k_hat, k_true, atol=1e-2 if estimate_kernel else 1e-5, rtol=0
    )
    torch.testing.assert_close(
        x_hat, x_true, atol=1e-5 if estimate_kernel else 1e-1, rtol=0
    )


def test_patch_prior(imsize, dummy_dataset, device):
    torch.manual_seed(0)

    dataloader = DataLoader(
        dummy_dataset, batch_size=1, shuffle=False, num_workers=0
    )  # 1. Generate a dummy dataset
    # gray-valued
    test_sample = next(iter(dataloader))["x"].mean(1, keepdim=True).to(device)

    with torch.enable_grad():
        physics = dinv.physics.Denoising(
            noise_model=dinv.physics.GaussianNoise(0.1)
        )  # 2. Set a physical experiment (here, denoising)
        y = physics(test_sample).type(test_sample.dtype).to(device)

        epll = dinv.optim.EPLL(channels=test_sample.shape[1], device=device)
        patchnr = dinv.optim.PatchNR(channels=test_sample.shape[1], device=device)
        prior1 = dinv.optim.PatchPrior(epll.negative_log_likelihood)
        prior2 = dinv.optim.PatchPrior(patchnr)
        data_fidelity = L2()

        lam = 1.0
        x_out = []
        for prior in [prior1, prior2]:
            x = y.detach().clone().requires_grad_(True)
            optimizer = torch.optim.Adam([x], lr=0.01)
            for i in range(10):
                optimizer.zero_grad()
                loss = data_fidelity(x, y, physics) + prior(x, lam)
                loss.backward()
                optimizer.step()
            x_out.append(x.detach())

    assert torch.sum((x_out[0] - test_sample) ** 2) < torch.sum((y - test_sample) ** 2)


def test_datafid_stacking(imsize, device):
    physics = dinv.physics.StackedLinearPhysics(
        [dinv.physics.Denoising(), dinv.physics.Denoising()]
    )
    data_fid = dinv.optim.StackedPhysicsDataFidelity(
        [dinv.optim.L2(2.0), dinv.optim.L2(1.0)]
    )

    x = torch.ones((1, 1, 1, 1), device=device)
    y = physics.A(x)
    y2 = dinv.utils.TensorList([3 * y[0], 2 * y[1]])

    assert (
        data_fid(x, y2, physics)
        == (y2[0] - y[0]) ** 2 / (4 * 2) + (y2[1] - y[1]) ** 2 / 2
    )

    assert data_fid.grad(x, y2, physics) == -(y2[0] - y[0]) / 4 - (y2[1] - y[1])


solvers = ["CG", "BiCGStab", "lsqr", "minres", "lsmr"]
# Physics that actually route A_dagger / prox_l2 through an iterative least-squares
least_squares_physics = [
    "super_resolution_circular",
    "deblur_valid",
    "deblur_circular",  # tests square solvers
    "MultiCoilMRI",
]


@pytest.mark.parametrize("physics_name", least_squares_physics)
@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("implicit_backward_solver", [False, True])
@pytest.mark.parametrize("gamma_scalar", [False, True])
def test_least_square_solvers(
    device, solver, physics_name, implicit_backward_solver, rng, gamma_scalar
):
    batch_size = 2

    physics, img_size, _, _ = find_operator(physics_name, device=device)
    physics.implicit_backward_solver = implicit_backward_solver

    x = torch.randn((batch_size, *img_size), device=device)

    tol = 0.01
    y = physics(x)
    x_hat = physics.A_dagger(y, solver=solver, tol=1e-6, max_iter=100)
    assert (
        (physics.A(x_hat) - y).pow(2).mean(dim=(1, 2, 3), keepdim=True)
        / y.pow(2).mean(dim=(1, 2, 3), keepdim=True)
        < tol
    ).all()

    # Use z != x so the solver is not seeded at the exact solution (prox_l2 inits at z).
    z = torch.randn((batch_size, *img_size), device=device, generator=rng)
    if gamma_scalar:
        gamma = 1.0
    else:
        gamma = torch.ones((batch_size, 1, 1, 1), device=device)

    x_hat = physics.prox_l2(z, y, gamma=gamma, solver=solver, tol=1e-6, max_iter=100)

    # x_hat minimizes ||A x - y||^2 + (1/gamma) ||x - z||^2, so check its (reference-free)
    # optimality condition A^T(A x_hat - y) + (1/gamma)(x_hat - z) = 0. This directly
    # fails if gamma is not taken into account (i.e. if the solver instead solves A x = y).
    optimality = physics.A_adjoint(physics.A(x_hat) - y) + (1 / gamma) * (x_hat - z)
    scale = physics.A_adjoint(y) + (1 / gamma) * z
    assert (
        torch.linalg.vector_norm(optimality, dim=(1, 2, 3))
        < tol**0.5 * torch.linalg.vector_norm(scale, dim=(1, 2, 3))
    ).all()

    # test backprop
    if solver != "BiCGStab":  # bicgstab currently has issues with backprop
        with torch.enable_grad():
            y.requires_grad_(True)
            x_hat = physics.A_dagger(y, solver=solver, tol=1e-6, max_iter=100)
            loss = (x_hat - x).pow(2).mean()
            loss.backward()

        assert torch.all(~torch.isnan(y.grad))


DTYPES = [torch.float32, torch.float64, torch.complex64]


@pytest.mark.parametrize("solver", solvers)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("zero_input", [False, True])
def test_linear_system(device, solver, dtype, rng, zero_input):
    # test the solution of linear systems with random matrices
    batch_size = 2
    mat = torch.randn((32, 32), dtype=dtype, device=device, generator=rng)
    if solver == "CG":
        # CG is only for hermite positive definite matrices
        mat = mat.adjoint() @ mat
    if solver == "minres" or solver == "BiCGStab":
        # minres is only for hermite matrices
        # bcgstab currently only works for symmetric matrices (even though it should also work for non-symmetric)
        mat = mat + mat.adjoint()
    if solver == "BiCGStab" and torch.is_complex(mat):
        # bicgstab currently doesn't work for complex-valued systems
        return

    if zero_input:
        b = torch.zeros((batch_size, 32), dtype=dtype, device=device)
    else:
        b = torch.randn((batch_size, 32), dtype=dtype, device=device, generator=rng)
        b[0] = (
            0.0  # heterogeneous batch: a trivial element must not zero out the others
        )

    A = lambda x: (mat @ x.T).T
    AT = lambda x: (mat.adjoint() @ x.T).T

    tol = 1e-8 if dtype == torch.float64 else 1e-4
    if solver == "CG":
        x = dinv.optim.linear.conjugate_gradient(
            A, b, tol=tol, max_iter=1000, verbose=True
        )
    elif solver == "minres":
        x = dinv.optim.linear.minres(A, b, tol=tol, max_iter=1000)
    elif solver == "BiCGStab":
        x = dinv.optim.linear.bicgstab(A, b, tol=tol, max_iter=1000)
    elif solver == "lsqr":
        x = dinv.optim.linear.lsqr(A, AT, b, tol=tol, max_iter=1000)[0]
    elif solver == "lsmr":
        x = dinv.optim.linear.lsmr(A, AT, b, tol=tol, max_iter=1000)[0]
    else:
        raise ValueError("Solver not found")

    if zero_input:
        assert torch.allclose(x, torch.zeros_like(x), atol=1e-8)
    else:
        error = (A(x) - b).abs().pow(2).sum()
        assert error < tol * b.abs().pow(2).sum()


def test_least_squares_min_norm(device, rng):
    # Undercomplete A (rows < cols): least_squares with gamma=None returns the
    # minimum-norm solution x = A^T (A A^T)^{-1} y, not an arbitrary least-squares one.
    m, n = 4, 8
    G = torch.randn((m, n), dtype=torch.float64, device=device, generator=rng)
    A = lambda x: (G @ x.T).T
    AT = lambda u: (G.T @ u.T).T
    y = torch.randn((2, m), dtype=torch.float64, device=device, generator=rng)
    x = dinv.optim.linear.least_squares(
        A, AT, y, gamma=None, solver="minres", tol=1e-10, max_iter=1000
    )
    x_ref = (G.T @ torch.linalg.solve(G @ G.T, y.T)).T  # dense min-norm reference
    torch.testing.assert_close(x, x_ref, rtol=1e-6, atol=1e-8)


def test_condition_number(device, rng):
    imsize = (2, 1, 32, 32)

    # LSQR only estimates the condition number, so the error depends on the draw:
    # seed the test to avoid rare failures (~1% of draws exceed 10% error).
    c = torch.rand(imsize, device=device, generator=rng) * 0.95 + 0.05

    class DummyPhysics(dinv.physics.LinearPhysics):
        def A(self, x, **kwargs):
            return x * c

        def A_adjoint(self, y, **kwargs):
            return y * c

    physics = DummyPhysics()
    x = torch.randn(imsize, device=device, generator=rng)
    cond = physics.condition_number(x)
    gt_cond = c.max() / c.min()
    rel_error = (cond - gt_cond).abs() / gt_cond
    assert rel_error < 0.1


def test_correct_global_phase(device):
    shapes_and_dims = [
        ((2, 3, 64), (-1,)),  # 1D signals
        ((2, 3, 8, 8), (-2, -1)),  # 2D signals
        ((2, 3, 4, 8, 8), (-3, -2, -1)),  # 3D signals
    ]
    for shape, dim in shapes_and_dims:
        global_phase_shape = shape[: -len(dim)] + (1,) * len(dim)
        x1 = torch.randn(shape, device=device, dtype=torch.complex64)
        x2 = x1 * torch.rand(global_phase_shape, device=device)
        x2 = x2 * torch.exp(1j * torch.rand(global_phase_shape, device=device))
        x2 = dinv.optim.phase_retrieval.correct_global_phase(
            x2, x1, correct_magnitude=True, dim=dim, verbose=False
        )
        assert torch.allclose(
            x1, x2, atol=1e-6
        ), f"correct_global_phase failed for shape {shape}"


@pytest.mark.parametrize(
    "physics_name",
    [
        "deblur_valid",
        "super_resolution_circular",
    ],
)
@pytest.mark.parametrize("solver", solvers)
def test_least_squares_implicit_backward(device, solver, physics_name):
    # Check that the backward gradient matches the finite difference gradient
    batch_size = 2
    dtype = torch.float64
    torch.manual_seed(2341)

    physics, img_size, _, _, params = find_operator(
        physics_name, device=device, get_physics_param=True
    )
    physics = physics.to(dtype=dtype)

    x = torch.randn((batch_size, *img_size), device=device, dtype=dtype)
    y = physics(x)

    # ------------------------------------------------------------
    # Check gradients w.r.t y, z, gamma
    y.requires_grad_(True)
    z = torch.randn_like(x).requires_grad_(True)
    gamma = (
        torch.rand((batch_size,), dtype=dtype, device=device, requires_grad=True) + 0.1
    )
    gamma.retain_grad()
    init = torch.zeros_like(z).requires_grad_(False)

    y_ = y.detach().clone().requires_grad_(True)
    z_ = z.detach().clone().requires_grad_(True)
    gamma_ = gamma.detach().clone().requires_grad_(True)

    with torch.enable_grad():
        res_implicit = least_squares_implicit_backward(
            physics, y, z, init, gamma, eps=1e-6, tol=1e-3, max_iter=50
        ).sum()
        res_implicit.backward()

        res = least_squares(
            A=physics.A,
            AT=physics.A_adjoint,
            y=y_,
            z=z_,
            init=init,
            gamma=gamma_,
            tol=1e-3,
            max_iter=50,
        ).sum()
        res.backward()

        assert z_.grad is not None and y_.grad is not None and gamma_.grad is not None
        assert z.grad is not None and y.grad is not None and gamma.grad is not None
        torch.testing.assert_close(z.grad, z_.grad, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(y.grad, y_.grad, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(gamma.grad, gamma_.grad, rtol=5e-2, atol=5e-2)

    # ------------------------------------------------------------
    # Check gradients physics parameters

    # Enable gradients w.r.t physics parameters
    # We only do this for physics that have a continuous parameterization w.r.t its parameters
    buffers = copy.deepcopy(dict(physics.named_buffers()))
    parameters = {k: v for k, v in buffers.items() if k in params}
    for k, v in parameters.items():
        if isinstance(v, torch.Tensor) and v.dtype in [
            torch.float16,
            torch.float32,
            torch.float64,
        ]:
            parameters[k] = v.requires_grad_(True)

    # Compute gradient with implicit backward, when calling `.backward()`, it will use the custom jvp defined in least_squares_implicit_backward
    init = torch.zeros_like(z)
    with torch.enable_grad():
        physics.update_parameters(**parameters)
        sol = least_squares_implicit_backward(
            physics, y, z, init, gamma, solver=solver, tol=1e-6, max_iter=50
        )
        # simple loss
        loss = (sol - 1).pow(2).sum()
        loss.backward()

    # Check that all physics parameters have a gradient and close to finite difference gradient
    for k, v in parameters.items():
        if isinstance(v, torch.Tensor) and v.dtype in [
            torch.float16,
            torch.float32,
            torch.float64,
        ]:
            assert v.requires_grad == True
            assert v.grad is not None
            assert torch.all(~torch.isnan(v.grad))

            # Only check a few random entries for large parameters
            num_samples = min(10, v.numel())
            idx_flat = torch.randperm(v.numel())[:num_samples]
            delta = 1e-6
            implicit_grad = v.grad.detach().clone().contiguous()
            expected_grad = torch.ones_like(v).view(-1)

            with torch.no_grad():
                for idx in idx_flat:
                    v_p = v.detach().clone().view(-1)
                    v_m = v.detach().clone().view(-1)
                    v_p[idx] += delta
                    v_m[idx] -= delta
                    v_p = v_p.view_as(v)
                    v_m = v_m.view_as(v)
                    physics.update_parameters(**{k: v_p})
                    sol_p = least_squares_implicit_backward(
                        physics, y, z, init, gamma, solver=solver, tol=1e-6, max_iter=50
                    )
                    loss_p = (sol_p - 1).pow(2).sum()

                    physics.update_parameters(**{k: v_m})
                    sol_m = least_squares_implicit_backward(
                        physics, y, z, init, gamma, solver=solver, tol=1e-6, max_iter=50
                    )
                    loss_m = (sol_m - 1).pow(2).sum()

                    expected_grad[idx] = (loss_p - loss_m) / (2 * delta)

            torch.testing.assert_close(
                implicit_grad.view(-1)[idx_flat],
                expected_grad[idx_flat],
                rtol=5e-2,
                atol=5e-2,
                msg=lambda default: f"Gradient w.r.t physics parameter {k} does not match finite difference gradient. "
                + default,
            )


def test_least_squares_implicit_backward_nonleaf_buffer_grad(device):
    """Compare explicit vs implicit gradient on an intermediate non-leaf physics buffer."""
    torch.manual_seed(0)
    dtype = torch.float64

    batch_size = 2
    dim = 12

    class DummyPhysics(dinv.physics.LinearPhysics):
        def __init__(self, mat):
            super().__init__()
            self.register_buffer("mat", mat)

        def A(self, x):
            return x @ self.mat.transpose(0, 1)

        def A_adjoint(self, y):
            return y @ self.mat

    mat = torch.randn((dim, dim), device=device, dtype=dtype)
    physics = DummyPhysics(mat)

    x = torch.randn((batch_size, dim), device=device, dtype=dtype)
    y = physics.A(x)
    y = y + 0.01 * torch.randn_like(y)
    z = physics.A_adjoint(y)

    # Tiny dummy net that outputs an operator matrix from measurements.
    kernel_net = torch.nn.Sequential(
        torch.nn.Linear(dim, 2 * dim),
        torch.nn.Tanh(),
        torch.nn.Linear(2 * dim, dim * dim),
    ).to(device=device, dtype=dtype)

    # Explicit gradient (reference)
    physics.implicit_backward_solver = False
    for p in kernel_net.parameters():
        p.grad = None
    mat_hat = kernel_net(y).mean(dim=0).view(dim, dim)

    physics.update_parameters(mat=mat_hat)
    x_hat = physics.prox_l2(z, y, solver="CG", tol=1e-6, max_iter=50, gamma=1e-3)
    loss = (x_hat - x).pow(2).mean()
    physics.mat.retain_grad()
    loss.backward()
    explicit_grad = physics.mat.grad.detach().clone()

    # Implicit gradient
    physics.implicit_backward_solver = True
    for p in kernel_net.parameters():
        p.grad = None

    mat_hat = kernel_net(y).mean(dim=0).view(dim, dim)
    physics.update_parameters(mat=mat_hat)
    x_hat = physics.prox_l2(z, y, solver="CG", tol=1e-6, max_iter=50, gamma=1e-3)
    loss = (x_hat - x).pow(2).mean()
    loss.backward()
    implicit_grad = physics.mat.grad.detach().clone()

    torch.testing.assert_close(
        implicit_grad,
        explicit_grad,
        rtol=1e-4,
        atol=1e-4,
        msg=f"Implicit gradient {implicit_grad} does not match explicit gradient {explicit_grad}",
    )


def _dense_matrix(m, n, rank, dtype, device, rng, decades=0.3):
    """Matrix of the given rank, with nonzero singular values from 1 to ``10**-decades``."""
    U = torch.randn((m, rank), dtype=dtype, device=device, generator=rng)
    V = torch.randn((n, rank), dtype=dtype, device=device, generator=rng)
    S = torch.logspace(0, -decades, rank, device=device)
    return (torch.linalg.qr(U)[0] * S) @ torch.linalg.qr(V)[0].mH


def _y_gradient_error(M, g, gamma, **kwargs):
    """Relative error, for each sample, of the implicit gradient with respect to y for the operator of matrix ``M``."""
    physics = dinv.physics.LinearPhysics(
        A=lambda x: x @ M.T, A_adjoint=lambda y: y @ M.conj()
    )
    y = torch.zeros((len(g), len(M)), dtype=M.dtype, device=M.device)
    with torch.enable_grad():
        y.requires_grad_(True)
        x = least_squares_implicit_backward(physics, y, gamma=gamma, **kwargs)
        x.backward(g)

    # Compute M (M^H M + I / gamma)^-1 g manually, ignoring the singular values that are only rounding errors
    U, S, Vh = torch.linalg.svd(M, full_matrices=False)
    damp = 0.0 if gamma is None else 1 / gamma
    S = torch.where(S > 1e-5 * S[0], S / (S**2 + damp), 0)
    ref = (g @ Vh.T * S) @ U.T
    # Double precision, as the norms of small gradients would underflow
    norm = torch.linalg.vector_norm(ref.to(torch.complex128), dim=1)
    error = torch.linalg.vector_norm((y.grad - ref).to(torch.complex128), dim=1)
    return error / torch.where(norm > 0, norm, 1)


@pytest.mark.parametrize(
    "solver, m, n, dtype",
    [(solver, 12, 32, torch.float32) for solver in solvers]
    + [
        ("CG", 32, 12, torch.float32),
        ("CG", 24, 32, torch.float32),  # rank deficient
        ("CG", 12, 32, torch.complex64),
    ],
)
@pytest.mark.parametrize(
    "gamma, scale", [(1e8, 1.0), (1e30, 1.0), (None, 1.0), (1.0, 1e4), (1e14, 1e-3)]
)
def test_least_squares_implicit_backward_y_gradient(
    device, solver, m, n, dtype, gamma, scale, rng
):
    # Check the gradient w.r.t y when the regularization is weak compared to A, as in A_dagger
    M = scale * _dense_matrix(m, n, 12, dtype, device, rng, decades=1)
    g = torch.randn((2, n), dtype=dtype, device=device, generator=rng)

    error = _y_gradient_error(M, g, gamma, solver=solver)

    assert torch.all(error < 1e-4)


@pytest.mark.parametrize("size", [1e-18, 1e-20])
def test_least_squares_implicit_backward_small_gradient(device, size, rng):
    # the accuracy must not depend on the scale of the incoming gradient
    M = _dense_matrix(12, 32, 12, torch.float32, device, rng, decades=1)
    g = size * torch.randn((2, 32), device=device, generator=rng)

    error = _y_gradient_error(M, g, 1e8)

    assert torch.all(error < 1e-4)


def test_least_squares_implicit_backward_independent_samples(device, rng):
    # heterogeneous batch: samples that converge early must not change the gradients of the others
    M = 1e3 * _dense_matrix(40, 100, 30, torch.float32, device, rng, decades=2)
    g = torch.randn((3, 100), device=device, generator=rng)
    g[0] = 1e-8 * M[0]
    g[1] = 0.0

    error = _y_gradient_error(M, g, 1e4, max_iter=1000)

    assert torch.all(error < 1e-2)


@pytest.mark.parametrize("gamma", [1e8, None])
def test_least_squares_implicit_backward_null_space(device, gamma, rng):
    # A g is only rounding errors for the first sample: they must not be amplified while the second sample iterates
    M = _dense_matrix(60, 100, 40, torch.float32, device, rng, decades=1)
    physics = dinv.physics.LinearPhysics(A=lambda x: x @ M.T, A_adjoint=lambda y: y @ M)
    g = torch.randn((2, 100), device=device, generator=rng)
    g[0] -= g[0] @ torch.linalg.pinv(M) @ M
    y = torch.zeros((2, 60), device=device)
    with torch.enable_grad():
        y.requires_grad_(True)
        x = least_squares_implicit_backward(physics, y, gamma=gamma, max_iter=1000)
        x.backward(g)

    assert torch.linalg.vector_norm(y.grad[0]) < 1e-4 * torch.linalg.vector_norm(g[0])


def test_least_squares_implicit_backward_y_gradient_cost(device, rng):
    # The gradient w.r.t y reuses the linear system solved for the other gradients if it is accurate enough
    M = _dense_matrix(12, 32, 12, torch.float64, device, rng, decades=1)
    calls = []

    def A(x):
        calls.append("A")
        return x @ M.T

    def A_adjoint(y):
        calls.append("A_adjoint")
        return y @ M

    physics = dinv.physics.LinearPhysics(A=A, A_adjoint=A_adjoint)
    y, z, g = (
        torch.randn((2, k), dtype=M.dtype, device=device, generator=rng)
        for k in (12, 32, 32)
    )
    num_calls = []
    for y_requires_grad in [False, True]:
        with torch.enable_grad():
            y.requires_grad_(y_requires_grad)
            z.requires_grad_(True)
            x = least_squares_implicit_backward(physics, y, z, gamma=1.0)
            calls.clear()
            x.backward(g)
        num_calls.append(len(calls))

    assert num_calls[1] == num_calls[0] + 3


@pytest.mark.parametrize(
    "solver, parallel_dim", [("CG", 0), ("minres", 0), ("BiCGStab", [0, 1])]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_least_squares_implicit_backward_y_gradient_wide_gamma(
    device, solver, parallel_dim, dtype
):
    # Spatially varying gamma over four decades: the system in y is much worse conditioned than the one in x
    physics = dinv.physics.LinearPhysics(A=lambda x: x, A_adjoint=lambda y: y)
    gamma = torch.logspace(0, 4, 512, dtype=dtype, device=device)[None]
    y = torch.zeros_like(gamma)
    with torch.enable_grad():
        y.requires_grad_(True)
        x = least_squares_implicit_backward(
            physics, y, gamma=gamma, solver=solver, parallel_dim=parallel_dim
        )
        x.sum().backward()

    torch.testing.assert_close(y.grad, gamma / (1 + gamma), rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("gamma", [None, 1.0, 1e8])
@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1e10])
def test_least_squares_implicit_backward_y_gradient_scaled_identity(
    device, gamma, scale
):
    # The accuracy must not depend on the scale of a perfectly conditioned operator
    physics = dinv.physics.LinearPhysics(
        A=lambda x: scale * x, A_adjoint=lambda y: scale * y
    )
    y = torch.zeros((1, 512), device=device)
    with torch.enable_grad():
        y.requires_grad_(True)
        x = least_squares_implicit_backward(physics, y, gamma=gamma)
        x.sum().backward()

    damp = 0.0 if gamma is None else 1 / gamma
    ref = torch.full_like(y, scale / (scale**2 + damp))
    torch.testing.assert_close(y.grad, ref, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("solver", ["CG", "lsqr"])
@pytest.mark.parametrize("name", ["blur", "blur_fft", "inpainting", "downsampling"])
def test_least_squares_implicit_backward_multiscale(device, name, solver, rng):
    # The backward must be the adjoint of the forward, even if A_adjoint_A only approximates the product of A_adjoint and A
    img_size = (1, 32, 32)
    filt = dinv.physics.blur.gaussian_blur(sigma=1.0, device=device)
    if name == "blur":
        physics = dinv.physics.Blur(filter=filt, padding="circular", device=device)
    elif name == "blur_fft":
        physics = dinv.physics.BlurFFT(img_size=img_size, filter=filt, device=device)
    elif name == "inpainting":
        physics = dinv.physics.Inpainting(
            img_size=img_size, mask=0.5, device=device, rng=rng
        )
    else:
        physics = dinv.physics.Downsampling(
            img_size=img_size, filter="gaussian", device=device
        )
    physics = dinv.physics.to_multiscale(physics, img_size, device=device)
    physics.set_scale(1)

    g = torch.randn((1, 1, 16, 16), device=device, generator=rng)
    y = physics.A(g)
    with torch.enable_grad():
        y.requires_grad_(True)
        x = least_squares_implicit_backward(physics, y, gamma=100.0, solver=solver)
        x.backward(g)

    torch.testing.assert_close(
        torch.sum(y.grad * y), torch.sum(g * x), rtol=1e-4, atol=0.0
    )


@pytest.mark.parametrize("solver", ["CG", "minres", "BiCGStab"])
def test_least_squares_implicit_backward_spatially_varying_gamma(device, solver, rng):
    # Check gradients w.r.t y, z, gamma against automatic differentiation of a direct solve
    M = _dense_matrix(16, 24, 16, torch.float32, device, rng)
    physics = dinv.physics.LinearPhysics(A=lambda x: x @ M.T, A_adjoint=lambda y: y @ M)
    y, z, g = (torch.randn((3, k), device=device, generator=rng) for k in (16, 24, 24))
    gamma = 1.0 + 10.0 * torch.rand((3, 24), device=device, generator=rng)

    inputs = [v.requires_grad_(True) for v in (y, z, gamma)]
    with torch.enable_grad():
        x = least_squares_implicit_backward(physics, y, z, gamma=gamma, solver=solver)
        x_ref = torch.linalg.solve(
            M.T @ M + torch.diag_embed(1 / gamma), y @ M + z / gamma
        )
        grads = torch.autograd.grad(x, inputs, g)
        grads_ref = torch.autograd.grad(x_ref, inputs, g)

    for grad, grad_ref in zip(grads, grads_ref, strict=True):
        torch.testing.assert_close(grad, grad_ref, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("solver", ["CG", "minres", "BiCGStab"])
def test_least_squares_implicit_backward_without_gamma(device, solver, rng):
    # Undercomplete A (rows < cols): the square solvers iterate on a vector shaped like y
    M = _dense_matrix(16, 24, 16, torch.float32, device, rng)
    physics = dinv.physics.LinearPhysics(A=lambda x: x @ M.T, A_adjoint=lambda y: y @ M)
    y = torch.randn((2, 16), device=device, generator=rng)
    x = least_squares_implicit_backward(physics, y, solver=solver)
    torch.testing.assert_close(x, y @ torch.linalg.pinv(M).T, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("name", ["z", "physics"])
def test_least_squares_implicit_backward_without_gamma_unsupported(device, name, rng):
    # Without regularization, only the gradient w.r.t y is supported
    M = _dense_matrix(16, 24, 16, torch.float32, device, rng)
    physics = dinv.physics.LinearPhysics(A=lambda x: x @ M.T, A_adjoint=lambda y: y @ M)
    physics.register_buffer("M", M.requires_grad_(name == "physics"))
    y, z = (torch.randn((2, k), device=device, generator=rng) for k in (16, 24))
    with torch.enable_grad():
        z.requires_grad_(name == "z")
        x = least_squares_implicit_backward(physics, y, z)
        with pytest.raises(NotImplementedError, match="gamma=None"):
            x.sum().backward()


def test_sirt(device):
    # Tests that the SIRT algorithm converges to the least-squares solution for a linear inverse problem.

    # 2D test
    test_sample = torch.ones((1, 1, 16, 16)).to(device)
    physics = dinv.physics.Tomography(
        angles=180,
        img_width=test_sample.shape[-1],
        normalize=True,
    )

    y = physics(test_sample)

    # SIRT algorithm
    sirt = dinv.optim.SIRT(
        data_fidelity=L2(),
        max_iter=500,
        crit_conv="residual",
        thres_conv=1e-5,
        verbose=False,
        early_stop=True,
    )

    x_sirt = sirt(y, physics)

    assert sirt.has_converged
    assert x_sirt is not None

    # Check that the change in physics is taken into account
    x_sirt = sirt(y, physics)

    physics_modified = dinv.physics.Tomography(
        angles=120,
        img_width=test_sample.shape[-1],
        normalize=True,
    )

    y_modified = physics_modified(test_sample)
    x_sirt_modified = sirt(y_modified, physics_modified)

    assert sirt.has_converged
    assert x_sirt_modified is not None

    pytest.importorskip(
        "astra",
        reason="This test requires the Astra toolbox. It should be installed with `pip install astra-toolbox`",
    )

    # 3D test with Astra
    if device.type != "cpu":
        test_sample = torch.ones((1, 1, 16, 16, 16)).to(device)
        physics = dinv.physics.TomographyWithAstra(
            img_size=(16, 16, 16),
            angles=180,
            angular_range=(0, 360),
            n_detector_pixels=16,
            normalize=True,
        )
        y = physics(test_sample)
        sirt = dinv.optim.SIRT(
            data_fidelity=L2(),
            max_iter=500,
            crit_conv="residual",
            thres_conv=1e-5,
            verbose=False,
            early_stop=True,
        )

        x_sirt = sirt(y, physics)

        assert sirt.has_converged
        assert x_sirt is not None
