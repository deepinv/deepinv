import pytest
from copy import deepcopy
import warnings
import math
import numpy as np
import torch
import deepinv
from dummy import DummyCircles, DummyModel
from torch.utils.data import DataLoader
import deepinv as dinv
from pathlib import Path
from deepinv.loss.regularisers import JacobianSpectralNorm, FNEJacobianSpectralNorm
from deepinv.loss.scheduler import RandomLossScheduler, InterleavedLossScheduler

# NOTE: It's used as a fixture.
from conftest import non_blocking_plots  # noqa: F401

LOSSES = [
    "sup",
    "sup_log_train_batch",
    "mcei",
    "mcei-scale",
    "mcei-homography",
    "es",
    "r2r",
    "l2r",
    "vortex",
    "ensure",
    "ensure_mri",
    "reducedresolution",
    "reducedresolution_manual_physics",
]

LIST_SURE = [
    "Gaussian",
    "Poisson",
    "PoissonGaussian",
    "GaussianUnknown",
    "PoissonGaussianUnknown",
]

LIST_R2R = [
    "Gaussian",
    "Poisson",
    "Gamma",
]

LIST_L2R = [
    "identity",
    "monotonic",
    "mlp",
]


def test_jacobian_spectral_values(toymatrix):
    # Define the Jacobian regularisers we want to check
    reg_l2 = JacobianSpectralNorm(max_iter=100, tol=1e-4, eval_mode=False, verbose=True)
    reg_FNE_l2 = FNEJacobianSpectralNorm(
        max_iter=100, tol=1e-4, eval_mode=False, verbose=True
    )

    # Setup our toy example; here y = A@x
    x_detached = torch.randn((1, toymatrix.shape[0])).requires_grad_()
    out = x_detached @ toymatrix

    def model(x):
        return x @ toymatrix

    regl2 = reg_l2(out, x_detached)
    regfnel2 = reg_FNE_l2(out, x_detached, model, interpolation=False)

    assert math.isclose(regl2.item(), toymatrix.size(0), rel_tol=1e-3)
    assert math.isclose(regfnel2.item(), 2 * toymatrix.size(0) - 1, rel_tol=1e-3)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum", "max"])
def test_jacobian_spectral_values(toymatrix, reduction):
    ### Test reduction types on batches of images
    B, C, H, W = 5, 3, 8, 8
    toy_operators = torch.Tensor([1, 2, 3, 4, 5])[:, None, None, None]

    x_detached = torch.randn(B, C, H, W).requires_grad_()
    out = toy_operators * x_detached

    def model(x):
        return toy_operators * x

    # Nonec -> return all spectral norms
    reg_l2 = JacobianSpectralNorm(
        max_iter=100, tol=1e-4, eval_mode=False, verbose=True, reduction=reduction
    )
    reg_FNE_l2 = FNEJacobianSpectralNorm(
        max_iter=100, tol=1e-4, eval_mode=False, verbose=True, reduction=reduction
    )

    regl2 = reg_l2(out, x_detached)
    regfnel2 = reg_FNE_l2(out, x_detached, model, interpolation=False)

    if reduction == "none":
        reg_l2_target = toy_operators.squeeze()
        reg_fne_target = 2 * toy_operators.squeeze() - 1
    elif reduction == "mean":
        reg_l2_target = toy_operators.mean()
        reg_fne_target = 2 * toy_operators.sum() / toy_operators.shape[0] - 1
    elif reduction == "sum":
        reg_l2_target = toy_operators.sum()
        reg_fne_target = 2 * toy_operators.sum() - toy_operators.shape[0]
    elif reduction == "max":
        reg_l2_target = toy_operators.max()
        reg_fne_target = 2 * toy_operators.max() - 1

    assert torch.allclose(regl2, reg_l2_target, rtol=1e-3)
    assert torch.allclose(regfnel2, reg_fne_target, rtol=1e-3)


def choose_loss(loss_name, rng=None, imsize=None, device="cpu"):
    loss = []
    if loss_name == "mcei":
        loss.append(dinv.loss.MCLoss())
        loss.append(dinv.loss.EILoss(dinv.transform.Shift()))
    elif loss_name == "mcei-scale":
        loss.append(dinv.loss.MCLoss())
        loss.append(dinv.loss.EILoss(dinv.transform.Scale(rng=rng)))
    elif loss_name == "mcei-homography":
        pytest.importorskip(
            "kornia",
            reason="This test requires kornia. It should be "
            "installed with `pip install kornia`",
        )
        loss.append(dinv.loss.MCLoss())
        loss.append(dinv.loss.EILoss(dinv.transform.Homography(device=device)))
    elif loss_name == "es":
        mask_generator = dinv.physics.generator.BernoulliSplittingMaskGenerator(
            img_size=imsize,
            split_ratio=0.9,
            pixelwise=True,
            device=device,
        )

        train_transform = dinv.transform.Rotate(
            n_trans=1, multiples=90, positive=True
        ) * dinv.transform.Reflect(n_trans=1, dim=[-1])

        eval_transform = dinv.transform.Rotate(
            n_trans=4, multiples=90, positive=True
        ) * dinv.transform.Reflect(n_trans=2, dim=[-1])

        consistency_loss = dinv.loss.MCLoss(metric=dinv.metric.MSE())
        prediction_loss = dinv.loss.MCLoss(metric=dinv.metric.MSE())

        loss.append(
            dinv.loss.EquivariantSplittingLoss(
                mask_generator=mask_generator,
                consistency_loss=consistency_loss,
                prediction_loss=prediction_loss,
                transform=train_transform,
                eval_transform=eval_transform,
                eval_n_samples=5,
            )
        )
    elif loss_name == "splittv":
        loss.append(dinv.loss.SplittingLoss(split_ratio=0.25))
        loss.append(dinv.loss.TVLoss())
    elif loss_name == "score":
        loss.append(dinv.loss.ScoreLoss(dinv.physics.GaussianNoise(0.1), 100))
    elif loss_name in ("sup", "sup_log_train_batch"):
        loss.append(dinv.loss.SupLoss())
    elif loss_name == "r2r":
        loss.append(dinv.loss.R2RLoss(noise_model=dinv.physics.GaussianNoise(0.1)))
    elif loss_name == "l2r":
        loss.append(
            dinv.loss.Learning2RecorruptLoss(
                recorruptor=dinv.loss.Learning2RecorruptLoss.RecorruptorNet(
                    sigma=0.1, net="identity"
                ),
            ).to(device)
        )
    elif loss_name == "ensure":
        loss.append(
            dinv.loss.mri.ENSURELoss(
                0.01,
                dinv.physics.generator.BernoulliSplittingMaskGenerator(
                    imsize, 0.5, device=device
                ),
                rng=rng,
            )
        )
    elif loss_name == "ensure_mri":
        loss = []  # defer
    elif loss_name == "vortex":
        loss.append(
            dinv.loss.AugmentConsistencyLoss(
                T_i=dinv.transform.RandomNoise(), T_e=dinv.transform.Shift()
            )
        )
    elif loss_name == "reducedresolution":
        loss.append(dinv.loss.ReducedResolutionLoss())
    elif loss_name == "reducedresolution_manual_physics":
        loss.append(
            dinv.loss.ReducedResolutionLoss(
                physics=dinv.physics.Denoising(dinv.physics.GaussianNoise(0.1))
            )
        )
    else:
        raise Exception("The loss doesnt exist")

    return loss


def choose_sure(noise_type):
    gain = 0.1
    sigma = 0.1
    if noise_type == "PoissonGaussian":
        loss = dinv.loss.SurePGLoss(sigma=sigma, gain=gain)
        noise_model = dinv.physics.PoissonGaussianNoise(sigma=sigma, gain=gain)
    elif noise_type == "PoissonGaussianUnknown":
        loss = dinv.loss.SurePGLoss(sigma=sigma, gain=gain, unsure=True)
        noise_model = dinv.physics.PoissonGaussianNoise(sigma=sigma, gain=gain)
    elif noise_type == "Gaussian":
        loss = dinv.loss.SureGaussianLoss(sigma=sigma)
        noise_model = dinv.physics.GaussianNoise(sigma)
    elif noise_type == "GaussianUnknown":
        loss = dinv.loss.SureGaussianLoss(sigma=sigma, unsure=True)
        noise_model = dinv.physics.GaussianNoise(sigma)
    elif noise_type == "Poisson":
        loss = dinv.loss.SurePoissonLoss(gain=gain)
        noise_model = dinv.physics.PoissonNoise(gain)
    else:
        raise Exception("The SURE loss doesnt exist")

    return loss, noise_model


@pytest.mark.parametrize("noise_type", LIST_SURE)
def test_sure(noise_type, device):
    imsize = (3, 256, 256)  # a bigger image reduces the error
    # choose backbone denoiser
    backbone = dinv.models.MedianFilter()

    # choose a reconstruction architecture
    f = dinv.models.ArtifactRemoval(backbone)

    # choose training losses
    loss, noise = choose_sure(noise_type)

    # choose noise
    torch.manual_seed(0)  # for reproducibility
    physics = dinv.physics.Denoising(noise)

    batch_size = 1
    x = torch.ones((batch_size,) + imsize, device=device)
    y = physics(x)

    print("sizes = ", x.size(), y.size())

    x_net = f(y, physics)
    mse = deepinv.metric.MSE()(x, x_net)
    sure = loss(y=y, x_net=x_net, physics=physics, model=f)

    rel_error = (sure - mse).abs() / mse
    assert rel_error < 0.9


def choose_r2r(noise_type):
    gain = 1.0
    sigma = 0.1
    l = 10.0

    if noise_type == "Poisson":
        noise_model = dinv.physics.PoissonNoise(gain)
        loss = dinv.loss.R2RLoss(alpha=0.9999)
    elif noise_type == "Gaussian":
        noise_model = dinv.physics.GaussianNoise(sigma)
        loss = dinv.loss.R2RLoss(alpha=0.999)
    elif noise_type == "Gamma":
        noise_model = dinv.physics.GammaNoise(l)
        loss = dinv.loss.R2RLoss(alpha=0.999)
    else:
        raise Exception("The R2R loss doesnt exist")

    return loss, noise_model


@pytest.mark.parametrize("noise_type", LIST_R2R)
def test_r2r(noise_type, device):
    imsize = (3, 256, 256)  # a bigger image reduces the error
    # choose backbone denoiser
    backbone = dinv.models.MedianFilter()

    # choose a reconstruction architecture
    f = dinv.models.ArtifactRemoval(backbone)

    # choose training losses
    loss, noise = choose_r2r(noise_type)
    f = loss.adapt_model(f)

    # choose noise
    torch.manual_seed(0)  # for reproducibility
    physics = dinv.physics.Denoising(noise)

    batch_size = 1
    x = torch.ones((batch_size,) + imsize, device=device)
    y = physics(x)

    x_net = f(y, physics, update_parameters=True)
    mse = deepinv.metric.MSE()(x, x_net)
    r2r = loss(y=y, x_net=x_net, physics=physics, model=f)

    rel_error = (r2r - mse).abs() / mse
    rel_error = rel_error.item()
    print(rel_error)
    assert rel_error < 1.0


@pytest.mark.parametrize("l2r_recorruptor", LIST_L2R)
@pytest.mark.parametrize("custom_optimizer", [False, True])
def test_l2r(l2r_recorruptor, custom_optimizer, device):
    imsize = (3, 8, 8)

    # choose backbone denoiser
    backbone = dinv.models.MedianFilter()

    # choose a reconstruction architecture
    f = dinv.models.ArtifactRemoval(backbone)

    # test signal-dependent branch
    multiplicative = True if l2r_recorruptor == "monotonic" else False

    # test kernel-branch with different nets
    kernel_size = 3 if l2r_recorruptor == "mlp" else 1

    # choose training losses
    recorruptor = dinv.loss.Learning2RecorruptLoss.RecorruptorNet(
        sigma=0.1,
        net=l2r_recorruptor,
        multiplicative=multiplicative,
        kernel_size=kernel_size,
    ).to(device)
    optimizer = (
        torch.optim.SGD(recorruptor.parameters(), lr=0.01) if custom_optimizer else None
    )
    loss = dinv.loss.Learning2RecorruptLoss(
        recorruptor=recorruptor, recorruptor_optimizer=optimizer
    ).to(device)

    f = loss.adapt_model(f)

    # MedianFilter has no parameters; the wrapper must not expose the recorruptor.
    assert not list(f.parameters())
    assert "recorruptor.sigma" in f.state_dict()

    # choose noise
    torch.manual_seed(0)  # for reproducibility
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(0.1))

    batch_size = 1
    x = torch.ones((batch_size,) + imsize, device=device)
    y = physics(x)

    x_net = f(y, physics, update_parameters=True)

    assert x_net.shape == x.shape
    x_net.requires_grad_()

    # since adversarially recorrupted image can be very different from original,
    # we just check loss is scalar here
    l2r_loss = loss(y=y, x_net=x_net, physics=physics, model=f)
    assert isinstance(l2r_loss.item(), float)
    assert loss.recorruptor.sigma.grad is None
    assert loss.recorruptor_optimizer is optimizer

    l2r_loss.backward()
    assert torch.isfinite(x_net.grad).all()
    assert torch.isfinite(loss.recorruptor.sigma.grad).all()
    assert loss.recorruptor_optimizer is not None

    # Older checkpoints have weights but no optimizer extra state.
    state = f.state_dict()
    state.pop("_extra_state")
    f.load_state_dict(state, strict=True)
    assert not loss.recorruptor_optimizer.state
    state.pop("recorruptor.sigma")
    with pytest.raises(RuntimeError, match="recorruptor.sigma"):
        f.load_state_dict(state, strict=True)


@pytest.mark.parametrize("kernel_size", [1, 3, 3.0])
@pytest.mark.parametrize("sigma", [0.0, 0.2])
def test_l2r_custom_net(kernel_size, sigma):
    net = torch.nn.Linear(1, 1)
    recorruptor = dinv.loss.Learning2RecorruptLoss.RecorruptorNet(
        net=net, kernel_size=kernel_size, sigma=sigma
    )
    y = torch.ones(1, 1, 8, 8)
    hw = recorruptor(torch.randn_like(y), y)
    assert recorruptor.net is net
    assert hw.shape == y.shape
    if sigma == 0:
        assert torch.count_nonzero(hw) == 0
    hw.square().mean().backward()
    assert net.weight.grad is not None
    assert torch.isfinite(net.weight.grad).all()


@pytest.mark.parametrize(
    "kernel_size, error",
    [
        ("3", TypeError),
        (None, TypeError),
        (True, TypeError),
        (0, ValueError),
        (-1, ValueError),
        (2, ValueError),
        (3.5, ValueError),
    ],
)
def test_l2r_invalid_kernel_size(kernel_size, error):
    with pytest.raises(error, match="kernel_size"):
        dinv.loss.Learning2RecorruptLoss.RecorruptorNet(kernel_size=kernel_size)


@pytest.fixture
def imsize():
    return (3, 15, 10)


@pytest.fixture
def physics(imsize, device):
    # choose a forward operator
    return dinv.physics.Inpainting(img_size=imsize, mask=0.5, device=device)


@pytest.fixture
def dataset(physics, tmp_path, imsize, device):
    return _dataset(physics, tmp_path, imsize, device)


def _dataset(physics, tmp_path, imsize, device):
    save_dir = tmp_path / "dataset"
    pth = dinv.datasets.generate_dataset(
        train_dataset=DummyCircles(samples=50, imsize=imsize),
        test_dataset=DummyCircles(samples=10, imsize=imsize),
        physics=physics,
        save_dir=save_dir,
        device=device,
        dataset_filename=f"temp_dataset_{physics.__class__.__name__}",
    )

    return (
        dinv.datasets.HDF5Dataset(pth, train=True, use_dict_output=True),
        dinv.datasets.HDF5Dataset(pth, train=False, use_dict_output=True),
    )


def test_notraining(physics, tmp_path, imsize, device):
    # load dummy dataset
    save_dir = tmp_path / "dataset"

    dinv.datasets.generate_dataset(
        train_dataset=None,
        test_dataset=DummyCircles(samples=10, imsize=imsize),
        physics=physics,
        save_dir=save_dir,
        device=device,
    )

    dataset = dinv.datasets.HDF5Dataset(
        save_dir / "dinv_dataset0.h5", train=False, use_dict_output=True
    )

    assert dataset[0]["x"].shape == imsize


@pytest.mark.parametrize("loss_name", LOSSES)
def test_losses(
    non_blocking_plots, loss_name, tmp_path, dataset, physics, imsize, device, rng
):
    # choose training losses
    loss = choose_loss(loss_name, rng, imsize=imsize, device=device)

    if loss_name == "ensure_mri":
        # Modify test to use a MRI physics instead
        imsize = (2, *imsize[1:])
        gen = dinv.physics.generator.GaussianMaskGenerator(
            imsize, acceleration=2, rng=rng, device=device
        )
        physics = dinv.physics.MRI(**gen.step(), device=device)
        loss = dinv.loss.mri.ENSURELoss(0.01, gen, rng=rng)
        dataset = _dataset(physics, tmp_path, imsize, device)
    elif loss_name == "reducedresolution":
        # Modify test to use a downsampling physics instead
        imsize = (1, 16, 16)
        physics = dinv.physics.Downsampling(filter=None, factor=2, device=device)
        dataset = _dataset(physics, tmp_path, imsize, device)

    save_dir = tmp_path / "dataset"
    # choose backbone denoiser
    backbone = dinv.models.AutoEncoder(
        dim_input=imsize[0] * imsize[1] * imsize[2], dim_mid=64, dim_hid=16
    )

    if loss_name == "reducedresolution":
        # Modify test to use a network that doesn't require specification of
        # image size, since this loss must pass in image at different sizes
        backbone = dinv.models.UNet(1, 1, scales=2)

    # choose a reconstruction architecture
    model = dinv.models.ArtifactRemoval(backbone, device=device)

    # choose optimizer and scheduler
    epochs = 10
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=int(epochs * 0.8))

    dataloader = DataLoader(dataset[0], batch_size=2, shuffle=True, num_workers=0)
    test_dataloader = DataLoader(dataset[1], batch_size=2, shuffle=False, num_workers=0)

    trainer = dinv.Trainer(
        model=model,
        train_dataloader=dataloader,
        eval_dataloader=test_dataloader,
        epochs=epochs,
        scheduler=scheduler,
        losses=loss,
        physics=physics,
        optimizer=optimizer,
        device=device,
        ckp_interval=int(epochs / 2),
        save_path=save_dir / "dinv_test",
        plot_images=(loss_name == LOSSES[0]),  # save time
        verbose=False,
        log_train_batch=(loss_name == "sup_log_train_batch"),
    )

    # test the untrained model
    initial_test = trainer.test(
        test_dataloader=test_dataloader, metrics=deepinv.metric.PSNR()
    )

    # in self-supervised cases, remove supervised metrics and compute self-sup losses on eval dataset
    trainer.metrics = (
        [] if (loss_name == "reducedresolution") else [deepinv.metric.PSNR()]
    )
    trainer.compute_eval_losses = True

    trainer.train()
    if loss_name == "l2r":
        checkpoint = Path(trainer.save_path) / f"ckp_{epochs - 1}.pth.tar"
        x, y, physics = trainer.get_samples([iter(test_dataloader)], g=0)
        torch.manual_seed(0)
        trainer.compute_loss(physics, x, y, train=True, step=True)
        expected = deepcopy(trainer.model.state_dict())

        # Validation must not change recorruptor parameters or Adam state.
        parameters = [p.detach().clone() for p in loss[0].recorruptor.parameters()]
        trainer.compute_loss(physics, x, y, train=False)
        torch.testing.assert_close(
            list(loss[0].recorruptor.parameters()), parameters, rtol=0, atol=0
        )
        torch.testing.assert_close(
            loss[0].get_extra_state()["state"],
            expected["_extra_state"]["state"],
            rtol=0,
            atol=0,
        )

        optimizer.state.clear()
        loss[0].recorruptor_optimizer = None
        trainer.load_model(checkpoint)
        assert optimizer.state
        assert loss[0].recorruptor_optimizer.state

        torch.manual_seed(0)
        trainer.compute_loss(physics, x, y, train=True, step=True)
        for name, value in trainer.model.state_dict().items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(value, expected[name], rtol=0, atol=0)

    final_test = trainer.test(
        test_dataloader=test_dataloader, metrics=deepinv.metric.PSNR()
    )

    assert final_test["PSNR"] > initial_test["PSNR"]


def test_sure_losses(device):
    f = dinv.models.ArtifactRemoval(dinv.models.MedianFilter())
    # test divergence

    x = torch.ones((1, 3, 16, 16), device=device) * 0.5
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(0.1))
    y = physics(x)

    y1 = f(y, physics)
    tau = 1e-4

    exact = dinv.loss.sure.exact_div(y, physics, f)

    error_h = 0
    error_mc = 0

    num_it = 100

    for i in range(num_it):
        h = dinv.loss.sure.hutch_div(y, physics, f)
        mc = dinv.loss.sure.mc_div(y1, y, f, physics, tau)

        error_h += torch.abs(h - exact)
        error_mc += torch.abs(mc - exact)

    error_mc /= num_it
    error_h /= num_it

    assert error_h < 5e-2
    assert error_mc < 5e-2


@pytest.mark.parametrize(
    "loss_name",
    [
        "splitting",
        "splitting-gaussian",
        "weighted-splitting",
        "robust-splitting",
        "n2n",
        "n2v",
        "splitting_eval_split_input",
        "splitting_eval_split_input_output",
    ],
)
@pytest.mark.parametrize(
    "imsize",
    [
        (2, 64, 64),  # Larger, even imsize to reduce effect of randomness
        (2, 66, 66),  # Test can adapt to new imsize
    ],
)
@pytest.mark.parametrize("physics_name", ["Denoising", "Inpainting", "MultiCoilMRI"])
def test_measplit(device, loss_name, rng, imsize, physics_name):

    if loss_name == "n2n" or loss_name == "n2v":
        if physics_name != "Denoising":
            pytest.skip("N2N test only available for Denoising")

        physics = dinv.physics.Denoising()
        physics.noise_model = dinv.physics.GaussianNoise(sigma=0.1)
        backbone = dinv.models.MedianFilter()
    elif "splitting" in loss_name:
        if physics_name == "MultiCoilMRI":
            pytest.importorskip(
                "sigpy",
                reason="This test requires sigpy. It should be "
                "installed with `pip install "
                "sigpy`",
            )
            physics_generator = dinv.physics.generator.GaussianMaskGenerator(
                imsize, acceleration=2, device=device, rng=rng
            )
            physics = dinv.physics.MultiCoilMRI(
                img_size=imsize, device=device, coil_maps=4, **physics_generator.step()
            )
        elif physics_name == "Inpainting":
            physics_generator = dinv.physics.generator.BernoulliSplittingMaskGenerator(
                imsize, split_ratio=0.6, device=device, rng=rng
            )
            physics = dinv.physics.Inpainting(
                imsize, device=device, rng=rng, **physics_generator.step()
            )
        else:
            pytest.skip("Splitting tests only available for MultiCoilMRI, Inpainting")

        if loss_name == "robust-splitting":
            physics.noise_model = dinv.physics.GaussianNoise(0.1)
        backbone = DummyModel()

    f = dinv.models.ArtifactRemoval(backbone)

    batch_size = 1
    x = torch.ones((batch_size,) + imsize, device=device)
    y = physics(x)

    # Dummy metric to get both outputs before metric
    test_metric = lambda x, y: torch.stack([x, y])

    if loss_name == "n2n":
        loss = dinv.loss.Neighbor2Neighbor()
    elif loss_name == "splitting":
        loss = dinv.loss.SplittingLoss(
            split_ratio=0.7, metric=test_metric, eval_split_input=False
        )
    elif loss_name == "splitting-gaussian":
        loss = dinv.loss.SplittingLoss(
            mask_generator=dinv.physics.generator.GaussianSplittingMaskGenerator(
                imsize, split_ratio=0.7, device=device
            ),
            metric=test_metric,
            eval_split_input=False,
        )
    elif loss_name == "splitting_eval_split_input":
        eval_n_samples = 3
        loss = dinv.loss.SplittingLoss(
            split_ratio=0.7,
            metric=test_metric,
            eval_split_input=True,
            eval_n_samples=eval_n_samples,
        )
    elif loss_name == "splitting_eval_split_input_output":
        eval_n_samples = 1
        loss = dinv.loss.SplittingLoss(
            split_ratio=0.7,
            metric=test_metric,
            eval_split_input=True,
            eval_split_output=True,
            eval_n_samples=eval_n_samples,
        )
    elif loss_name == "weighted-splitting":
        gen = dinv.physics.generator.MultiplicativeSplittingMaskGenerator(
            imsize,
            dinv.physics.generator.BernoulliSplittingMaskGenerator(
                imsize, 0.5, device=device, rng=rng
            ),
            device=device,
        )
        loss = dinv.loss.mri.WeightedSplittingLoss(
            mask_generator=gen, physics_generator=physics_generator
        )
    elif loss_name == "robust-splitting":
        gen = dinv.physics.generator.MultiplicativeSplittingMaskGenerator(
            imsize,
            dinv.physics.generator.BernoulliSplittingMaskGenerator(
                imsize, 0.5, device=device, rng=rng
            ),
            device=device,
        )
        loss = dinv.loss.mri.RobustSplittingLoss(
            mask_generator=gen,
            physics_generator=physics_generator,
            noise_model=physics.noise_model,
        )
    elif loss_name == "n2v":
        loss = deepinv.loss.Noise2Void()
    else:
        raise ValueError("Loss name invalid.")

    f = loss.adapt_model(f)

    x_net = f(y, physics, update_parameters=True)
    l = loss(x_net=x_net, y=y, physics=physics, model=f)

    # Training recon + loss
    if loss_name in ("n2n", "weighted-splitting", "robust-splitting", "n2v"):
        assert l >= 0
    elif "splitting" in loss_name:
        y1 = x_net
        y2_hat, y2 = l.clamp(0, 1)  # remove normalisation
        if physics_name == "Inpainting":
            # Splitting mask 1 has more samples than mask 2
            assert y2.mean() < y1.mean() < y.mean()
            # Union of splitting masks is original mask
            assert torch.all(y1 + y2 == y)
            # Splitting mask 1 and 2 are disjoint
            assert torch.all(y2_hat == 0)
    else:
        raise ValueError("Incorrect loss name.")

    f.eval()
    x_net = f(y, physics, update_parameters=True)
    y1_eval = x_net

    # Eval recon
    if physics_name == "Inpainting":  # Check mask properties in inpainting case
        if loss_name in ("splitting", "splitting-gaussian"):
            # No splitting performed during eval
            assert torch.all(y == y1_eval)
        elif loss_name == "splitting_eval_split_input":
            # Splits during eval
            assert y1_eval.mean() < y.mean()
            # Split data averaged across n samples so contains multiple values
            assert len(y1_eval.unique()) == eval_n_samples + 1
            # Split amount averages to amount during training
            assert torch.allclose(y1_eval.mean(), y1.mean(), atol=1e-3)
        elif loss_name == "splitting_eval_split_input_output":
            # Splits output with complement mask
            assert torch.all(y1_eval == 0)
        elif loss_name in ("weighted-splitting", "n2n", "n2v", "robust-splitting"):
            pass
        else:
            raise ValueError("Incorrect loss name.")

    # Other checks for weighted-splitting
    if loss_name in ("weighted-splitting", "robust-splitting"):
        assert loss.metric.weights[imsize[-1]].shape == (1, imsize[-1])  # 1D in W dim
        with pytest.raises(ValueError):
            # Weighted metric needs same shape inputs
            loss.metric(torch.ones_like(y), torch.ones(*y.shape[:-1], y.shape[-1] + 2))
        with pytest.raises(ValueError):
            # Weight computation needs same shape generators
            loss.compute_weight(
                mask_generator=loss.mask_generator,
                physics_generator=dinv.physics.generator.GaussianMaskGenerator(
                    (2, 91, 93), acceleration=2, device=device, rng=rng
                ),
            )
    elif loss_name == "splitting_eval_split_input_output":
        # Minor check but honestly this should never happen in practice
        with pytest.raises(ValueError):
            y = torch.ones(
                *y.shape[:-1], y.shape[-1] + 1, dtype=y.dtype, device=y.device
            )
            l = loss(x_net=x_net, y=y, physics=physics, model=f)

    # Test loss works even after updating new x shape
    x = torch.ones((batch_size, 2, 68, 70), device=device)

    if physics_name == "Inpainting":
        physics.update(mask=torch.ones_like(x))
    elif physics_name == "MultiCoilMRI":
        new_mask = torch.ones_like(x)
        new_maps = torch.ones(
            batch_size, 4, x.shape[-2], x.shape[-1], dtype=torch.complex64
        )
        physics.update(mask=new_mask, coil_maps=new_maps)
    elif physics_name == "Denoising":
        pass

    y = physics(x)
    f.train()
    x_net = f(y, physics, update_parameters=True)
    if loss_name in ("weighted-splitting", "robust-splitting"):
        with pytest.warns(UserWarning, match="Recalculating weight"):
            l = loss(x_net=x_net, y=y, physics=physics, model=f)

        # Revert shape, shouldn't recalculate again
        x = torch.ones((batch_size, *imsize), device=device)
        new_mask = torch.ones_like(x)
        new_maps = torch.ones(
            batch_size, 4, x.shape[-2], x.shape[-1], dtype=torch.complex64
        )
        physics.update(mask=new_mask, coil_maps=new_maps)
        y = physics(x)
        x_net = f(y, physics, update_parameters=True)
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "error", message=".*Recalculating.*", category=UserWarning
            )
            _ = loss(x_net=x_net, y=y, physics=physics, model=f)

        assert len(loss.metric.weights) == 2  # weight cache
    else:
        loss.metric = torch.nn.MSELoss()
        l = loss(x_net=x_net, y=y, physics=physics, model=f)

    assert l >= 0.0


@pytest.mark.parametrize("mode", ["test_split_y", "test_split_physics"])
@pytest.mark.parametrize("img_size", [(1, 320, 320)])
@pytest.mark.parametrize("split_ratio", [0.6, 0.9])
def test_measplit_masking(mode, img_size, split_ratio):
    acc = 2

    class DummyModel(torch.nn.Module):
        def forward(self, y, physics, *args, **kwargs):
            return y

    class DummyModel2(torch.nn.Module):
        def forward(self, y, physics, *args, **kwargs):
            return physics.mask

    if mode == "test_split_y":
        model = DummyModel()
        dummy_metric = lambda y2_hat, y2: y2 * y2.mean()
    elif mode == "test_split_physics":
        model = DummyModel2()
        dummy_metric = lambda y2_hat, y2: y2_hat * y2.mean()

    physics = dinv.physics.Inpainting(
        img_size,
        mask=dinv.physics.generator.GaussianMaskGenerator(img_size, acc).step()["mask"],
    )
    loss = dinv.loss.SplittingLoss(
        eval_split_input=False,
        mask_generator=dinv.physics.generator.GaussianSplittingMaskGenerator(
            img_size, split_ratio=split_ratio
        ),
        metric=dummy_metric,
    )
    model.train()
    model = loss.adapt_model(model)

    x = torch.ones(img_size).unsqueeze(0)
    y = physics(x)
    with torch.no_grad():
        out = model(y, physics, update_parameters=True)

    masks = model.get_masks()
    assert len(masks) == 1
    mask = masks[-1]
    assert torch.all(out == mask)
    assert np.allclose(mask.mean().item() * acc, split_ratio, atol=1e-4)

    if mode == "test_split_y":
        y1 = out
        y2 = loss(x, y, physics, model)
        assert torch.all(y1 + y2 == y)
    elif mode == "test_split_physics":
        physics1mask = out
        y2_hat = loss(x, y, physics, model)
        assert torch.all(physics1mask + y2_hat == y)


LOSS_SCHEDULERS = ["random", "interleaved", "random_weighted"]


@pytest.mark.parametrize("scheduler_name", LOSS_SCHEDULERS)
def test_loss_scheduler(scheduler_name):
    # Skeleton model
    class TestModel:
        def __init__(self):
            self.a = 0

    # Skeleton loss function
    class TestLoss(dinv.loss.Loss):
        def __init__(self, a=1):
            super().__init__()
            self.a = a

        def forward(self, x_net, x, y, physics, model, epoch, **kwargs):
            return self.a

        def adapt_model(self, model: TestModel, **kwargs):
            model.a += self.a
            return model

    rng = torch.Generator().manual_seed(0)

    if scheduler_name == "random":
        l = RandomLossScheduler(TestLoss(1), TestLoss(2), generator=rng)
    elif scheduler_name == "interleaved":
        l = InterleavedLossScheduler(TestLoss(1), TestLoss(2))
    elif scheduler_name == "random_weighted":
        l = RandomLossScheduler(
            [TestLoss(0), TestLoss(2)], TestLoss(1), generator=rng, weightings=[4, 1]
        )

    # Loss scheduler adapts all inside losses
    model = TestModel()
    l.adapt_model(model)
    assert model.a == 3

    # Scheduler calls all losses eventually
    loss_total = 0
    loss_log = []
    for _ in range(20):
        loss = l(None, None, None, None, None, None)
        loss_total += loss
        loss_log += [loss]
    assert loss_total > 20

    if scheduler_name == "random_weighted":
        assert loss_log.count(2) > loss_log.count(1)


def test_stacked_loss(device, imsize):
    # choose a reconstruction architecture
    backbone = dinv.models.MedianFilter()
    f = dinv.models.ArtifactRemoval(backbone)

    # choose training losses
    loss = dinv.loss.StackedPhysicsLoss(
        [dinv.loss.MCLoss(), dinv.loss.MCLoss(), dinv.loss.MCLoss()]
    )

    # choose noise
    noise = dinv.physics.GaussianNoise(0.1)
    physics = dinv.physics.StackedLinearPhysics(
        [
            dinv.physics.Denoising(noise),
            dinv.physics.Denoising(noise),
            dinv.physics.Denoising(noise),
        ]
    )

    # create a dummy image
    x = torch.ones((1,) + imsize, device=device)

    # apply the forward operator
    y = physics(x)

    # apply the denoiser
    x_net = f(y, physics)

    # calculate the loss
    loss_value = loss(x=x, y=y, x_net=x_net, physics=physics, model=f)

    assert loss_value > 0


@pytest.mark.parametrize("shape", [(2, 3, 8, 9), (2, 3, 5, 6, 7)])
@pytest.mark.parametrize("weight", [1.0, 0.5])
def test_tv_loss(device, shape, weight):
    loss = dinv.loss.TVLoss(weight=weight)
    B, spatial = shape[0], shape[2:]

    x = torch.ones(shape, device=device)
    assert torch.allclose(loss(x), torch.zeros(B, device=device))

    # ramp with slope a_d along each spatial dim has finite differences equal to a_d
    # everywhere, so the loss is 2 * weight * sum_d a_d**2 regardless of image size
    slopes = torch.arange(1, len(spatial) + 1, dtype=torch.float32)
    x = torch.zeros(shape, device=device)
    for i, (n, a) in enumerate(zip(spatial, slopes, strict=True)):
        view = [1] * len(shape)
        view[i + 2] = n
        x = x + a * torch.arange(n, device=device).reshape(view)
    scale = torch.arange(1, B + 1, device=device).reshape(-1, *[1] * (len(shape) - 1))
    x = x * scale

    expected = 2 * weight * (slopes**2).sum() * torch.arange(1, B + 1) ** 2
    out = loss(x)
    assert out.shape == (B,)
    assert torch.allclose(out, expected.to(device))


@pytest.mark.parametrize(
    "physics_name", ["downsampling", "downsamplingmatlab", "blur", "blurfft"]
)
def test_reducedresolution_shapes(physics_name, device):
    metric = dinv.metric.PSNR()
    loss = dinv.loss.ReducedResolutionLoss()
    model = dinv.models.ArtifactRemoval(DummyModel(), device=device)
    model = loss.adapt_model(model)
    x = torch.rand(1, 1, 16, 16, device=device)

    if physics_name == "downsampling":
        physics = dinv.physics.Downsampling(filter=None, factor=2, device=device)
    elif physics_name == "downsamplingmatlab":
        physics = dinv.physics.DownsamplingMatlab(factor=2, device=device)
    elif physics_name == "blur":
        physics = dinv.physics.Blur(
            filter=dinv.physics.functional.gaussian_blur(sigma=(0.4, 0.4)),
            device=device,
        )
    elif physics_name == "blurfft":
        physics = dinv.physics.BlurFFT(
            x.shape[1:],
            filter=dinv.physics.functional.gaussian_blur(sigma=(0.4, 0.4)),
            device=device,
        )
    else:
        raise ValueError(
            "Physics must be downsampling, downsamplingmatlab, blur or blurFFT"
        )

    y = physics(x)

    model.eval()
    x_hat_eval = model(y, physics)  # just adjoint
    assert x_hat_eval.shape == x.shape
    assert metric(x_hat_eval, x) < 50

    model.train()
    x_hat_train = model(y, physics)
    assert x_hat_train.shape == y.shape
    assert metric(x_hat_train, y) < 50


# NOTE: Test that Loss.name is correctly deprecated.
def test_name_deprecation(
    non_blocking_plots, tmp_path, dataset, physics, imsize, device, rng
):
    (loss,) = choose_loss("sup", rng, imsize=imsize, device=device)

    # Deprecated getter
    with pytest.warns(DeprecationWarning):
        _ = loss.name

    # Deprecated setter
    with pytest.warns(DeprecationWarning):
        loss.name = "new_name"

    # Deprecated deleter
    with pytest.warns(DeprecationWarning):
        del loss.name
