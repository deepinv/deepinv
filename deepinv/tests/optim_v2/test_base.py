"""Check the algorithm-independent machinery of BaseOptim."""

import pytest
import torch

import deepinv as dinv
from deepinv.optim_v2 import BaseOptim


class GradientDescent(BaseOptim):
    """Minimal algorithm: only the step is specific."""

    def __init__(self, stepsize=0.1, **kwargs):
        super().__init__(params={"stepsize": stepsize}, **kwargs)

    def step(self, state, terms, y, physics, objective=None):
        x = state["x"]
        return {"x": x - terms["stepsize"] * terms["data_fidelity"].grad(x, y, physics)}


def test_step_not_implemented(optim_problem):
    physics, y, _ = optim_problem
    with pytest.raises(NotImplementedError):
        BaseOptim(data_fidelity=dinv.optim.L2(), max_iter=1)(y, physics)


def test_custom_algorithm(optim_problem):
    physics, y, init = optim_problem
    stepsizes = [0.5, 0.2, 0.1]
    model = GradientDescent(
        stepsize=stepsizes,
        data_fidelity=dinv.optim.L2(),
        max_iter=3,
        metrics=[dinv.loss.MSE()],
    )
    assert isinstance(model, dinv.models.Reconstructor)
    result, diag = model(y, physics, init=init, x_gt=init, get_trajectory=True)

    x = init
    for stepsize in stepsizes:
        x = x - stepsize * 0.8 * (0.8 * x - y)
    torch.testing.assert_close(result, x)
    torch.testing.assert_close(diag["stepsize"][0], torch.tensor(stepsizes))
    assert diag["objective"].shape == (y.shape[0], 4)
    assert diag["metrics"]["MSE"].shape == (y.shape[0], 4)
    assert len(diag["trajectory"]) == 4
    assert "prior_weight" not in diag
