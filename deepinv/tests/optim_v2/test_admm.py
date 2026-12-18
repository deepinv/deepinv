"""Check the ADMM update independently of the legacy optimizer."""

import warnings

import pytest
import torch

import deepinv as dinv
from deepinv.optim_v2.algorithms.admm import augmented_lagrangian


def manual_admm(
    x, z, y, physics, fidelity, prior, stepsize, prior_weight, beta, n, first_step
):
    for _ in range(n):
        if first_step == "data_fidelity":
            u = fidelity.prox(x - z, y, physics, gamma=stepsize)
            x = prior.prox(u + z, gamma=stepsize * prior_weight)
        else:
            u = prior.prox(x - z, gamma=stepsize * prior_weight)
            x = fidelity.prox(u + z, y, physics, gamma=stepsize)
        z = z + beta * (u - x)
    return u, x, z


@pytest.mark.parametrize("first_step", ["data_fidelity", "prior"])
@pytest.mark.parametrize(
    "prior_type", [dinv.optim.Tikhonov, dinv.optim.L1Prior, dinv.optim.L12Prior]
)
@pytest.mark.parametrize("use_init", [None, "tensor", "tuple"])
def test_admm_iterations(optim_problem, prior_type, first_step, use_init):
    physics, y, init = optim_problem
    stepsize, prior_weight, beta = 0.5, 0.3, 0.7
    model = dinv.optim_v2.ADMM(
        data_fidelity=dinv.optim.L2(),
        prior=prior_type(),
        first_step=first_step,
        stepsize=stepsize,
        prior_weight=prior_weight,
        beta=beta,
        max_iter=3,
    )
    z0 = 0.1 * y
    if use_init is None:
        x0, z_start, init_arg = 0.8 * y, torch.zeros_like(y), None
    elif use_init == "tensor":
        x0, z_start, init_arg = init, torch.zeros_like(y), init
    else:
        x0, z_start, init_arg = init, z0, (init, z0)
    with torch.no_grad():
        _, expected, _ = manual_admm(
            x0,
            z_start,
            y,
            physics,
            dinv.optim.L2(),
            prior_type(),
            stepsize,
            prior_weight,
            beta,
            3,
            first_step,
        )
        result = model(y, physics, init=init_arg)
    torch.testing.assert_close(result, expected)


@pytest.mark.parametrize("first_step", ["data_fidelity", "prior"])
def test_admm_objective_and_augmented_lagrangian(optim_problem, first_step):
    physics, y, init = optim_problem
    stepsize, prior_weight, beta, max_iter = 0.5, 0.3, 1.0, 4
    fidelity, prior = dinv.optim.L2(), dinv.optim.L1Prior()
    metrics = (dinv.loss.MSE(),)
    model = dinv.optim_v2.ADMM(
        data_fidelity=fidelity,
        prior=prior,
        first_step=first_step,
        stepsize=stepsize,
        prior_weight=prior_weight,
        beta=beta,
        max_iter=max_iter,
        metrics=metrics,
    )
    result, diag = model(y, physics, init=init, x_gt=init, get_diagnostic=True)
    batch_size = y.shape[0]

    for key in ("objective", "augmented_lagrangian"):
        assert diag[key].shape == (batch_size, max_iter + 1)
        assert not diag[key].requires_grad
    assert diag["beta"].shape == (batch_size, max_iter)
    assert diag["metrics"]["MSE"].shape == (batch_size, max_iter + 1)
    # L(u_0 = x_0, x_0, z_0) = F(x_0)
    torch.testing.assert_close(
        diag["augmented_lagrangian"][:, 0], diag["objective"][:, 0]
    )

    with torch.no_grad():
        x, z = init, torch.zeros_like(init)
        for k in range(max_iter):
            u, x, z = manual_admm(
                x,
                z,
                y,
                physics,
                fidelity,
                prior,
                stepsize,
                prior_weight,
                beta,
                1,
                first_step,
            )
            torch.testing.assert_close(
                diag["objective"][:, k + 1],
                (fidelity(x, y, physics) + prior_weight * prior(x)).cpu(),
            )
            x_f, x_g = (u, x) if first_step == "data_fidelity" else (x, u)
            expected_lagrangian = (
                fidelity(x_f, y, physics)
                + prior_weight * prior(x_g)
                + ((u - x) * z).flatten(1).sum(1) / stepsize
                + (u - x).flatten(1).square().sum(1) / (2 * stepsize)
            )
            torch.testing.assert_close(
                diag["augmented_lagrangian"][:, k + 1], expected_lagrangian.cpu()
            )
        torch.testing.assert_close(result, x)


def test_augmented_lagrangian_converges_to_objective(optim_problem):
    physics, y, init = optim_problem
    model = dinv.optim_v2.ADMM(
        data_fidelity=dinv.optim.L2(),
        prior=dinv.optim.Tikhonov(),
        stepsize=0.5,
        prior_weight=0.3,
        max_iter=200,
    )
    _, diag = model(y, physics, init=init, get_diagnostic=True)
    torch.testing.assert_close(
        diag["augmented_lagrangian"][:, -1], diag["objective"][:, -1]
    )
    # the objective decreases towards its minimum
    assert (diag["objective"][:, -1] <= diag["objective"][:, 0]).all()


def test_augmented_lagrangian_requires_explicit_prior(optim_problem):
    physics, y, _ = optim_problem
    x = physics.A_adjoint(y)
    with pytest.raises(ValueError, match="not explicit"):
        augmented_lagrangian(
            x,
            x,
            torch.zeros_like(x),
            y,
            physics,
            dinv.optim.L2(),
            dinv.optim.PnP(denoiser=dinv.models.MedianFilter(kernel_size=3)),
            1.0,
            1.0,
        )


def test_admm_non_explicit_prior(optim_problem):
    physics, y, init = optim_problem
    model = dinv.optim_v2.ADMM(
        data_fidelity=dinv.optim.L2(),
        prior=dinv.optim.PnP(denoiser=dinv.models.MedianFilter(kernel_size=3)),
        max_iter=2,
    )
    assert not model.has_objective
    result, diag = model(y, physics, init=init, get_diagnostic=True)
    assert torch.isfinite(result).all()
    assert "objective" not in diag and "augmented_lagrangian" not in diag
    with pytest.raises(ValueError, match="explicit objective"):
        dinv.optim_v2.ADMM(
            prior=dinv.optim.PnP(denoiser=dinv.models.MedianFilter(kernel_size=3)),
            early_stop=True,
            crit_conv="cost",
        )


def test_admm_legacy_arguments(optim_problem):
    physics, y, init = optim_problem
    with pytest.warns(DeprecationWarning):
        legacy = dinv.optim_v2.ADMM(
            data_fidelity=dinv.optim.L2(),
            prior=dinv.optim.L1Prior(),
            lambda_reg=0.3,
            g_param=None,
            stepsize=0.5,
            beta=0.7,
            g_first=True,
            max_iter=3,
        )
    new = dinv.optim_v2.ADMM(
        data_fidelity=dinv.optim.L2(),
        prior=dinv.optim.L1Prior(),
        prior_weight=0.3,
        stepsize=0.5,
        beta=0.7,
        first_step="prior",
        max_iter=3,
    )
    assert legacy.first_step == "prior"
    torch.testing.assert_close(
        legacy(y, physics, init=init), new(y, physics, init=init)
    )


@pytest.mark.parametrize("unfold", [False, True])
def test_admm_gradients_only_when_unfolded(optim_problem, unfold):
    physics, y, init = optim_problem
    init = init.clone().requires_grad_()
    model = dinv.optim_v2.ADMM(
        data_fidelity=dinv.optim.L2(),
        prior=dinv.optim.Tikhonov(),
        stepsize=0.5,
        max_iter=2,
        unfold=unfold,
    )
    assert isinstance(model.beta, torch.nn.Parameter) is unfold

    result = model(y, physics, init=init)

    assert result.requires_grad is unfold
    if unfold:
        result.sum().backward()
        assert init.grad is not None
        assert model.beta.grad is not None


def test_admm_parameter_schedules(optim_problem):
    physics, y, init = optim_problem
    stepsizes, betas = [0.5, 0.2, 0.1], [1.0, 0.5, 0.8]
    model = dinv.optim_v2.ADMM(
        data_fidelity=dinv.optim.L2(),
        prior=dinv.optim.L1Prior(),
        stepsize=stepsizes,
        beta=lambda k: betas[k],
        prior_weight=0.3,
        max_iter=3,
    )
    result, diag = model(y, physics, init=init, get_diagnostic=True)
    torch.testing.assert_close(diag["stepsize"][0], torch.tensor(stepsizes))
    torch.testing.assert_close(diag["beta"][0], torch.tensor(betas))
    with torch.no_grad():
        x, z = init, torch.zeros_like(init)
        for k in range(3):
            _, x, z = manual_admm(
                x,
                z,
                y,
                physics,
                dinv.optim.L2(),
                dinv.optim.L1Prior(),
                stepsizes[k],
                0.3,
                betas[k],
                1,
                "data_fidelity",
            )
    torch.testing.assert_close(result, x)


@pytest.mark.parametrize("crit_conv", ["residual", "cost"])
def test_admm_early_stop(optim_problem, crit_conv):
    physics, y, init = optim_problem
    max_iter, thres_conv = 500, 1e-4
    model = dinv.optim_v2.ADMM(
        data_fidelity=dinv.optim.L2(),
        prior=dinv.optim.Tikhonov(),
        stepsize=0.5,
        prior_weight=0.3,
        max_iter=max_iter,
        early_stop=True,
        crit_conv=crit_conv,
        thres_conv=thres_conv,
    )
    _, diag = model(y, physics, init=init, get_diagnostic=True)
    assert 0 < diag["stepsize"].shape[1] < max_iter
    if crit_conv == "residual":
        assert diag["residual"][:, -1].max() < thres_conv
    else:
        objective = diag["objective"]
        crit = (objective[:, -2] - objective[:, -1]).abs() / (
            objective[:, -2].abs() + 1e-06
        )
        assert crit.max() < thres_conv


def test_admm_bad_init(optim_problem):
    physics, y, init = optim_problem
    model = dinv.optim_v2.ADMM(data_fidelity=dinv.optim.L2(), max_iter=1)
    with pytest.raises(ValueError, match="tuple"):
        model(y, physics, init=(init, init, init))
