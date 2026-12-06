import pytest
import torch
import deepinv as dinv
import deepinv.loss.metric as metric
from deepinv.utils import load_example
import math
import os
from PIL import Image
import numpy as np

FULL_REFERENCE_METRICS = [
    "MAE",
    "MSE",
    "MSE1",
    "MSE2",
    "NMSE",
    "NRMSE",
    "PSNR",
    "SNR",
    "SSIM",
    "LpNorm",
    "L1L2",
    "LPIPS",
    "ERGAS",
    "SAM",
    "HaarPSI",
    "CosineSimilarity",
    "GMSD",
    "RecoveryCoefficient",
    "CNR",
    "ContrastRecovery",
]
NO_REFERENCE_METRICS = [
    "BlurStrength",
    "SharpnessIndex",
    "SharpnessIndex1",
    "SharpnessIndex2",
    "NIQE",
    "BRISQUE",
    "NIMA",
]
FUNCTIONALS = ["cal_mse", "cal_mae", "cal_psnr", "signal_noise_ratio"]


def choose_full_reference_metric(metric_name, device, **kwargs) -> metric.Metric:
    if metric_name == "MSE":
        # Test importing from deepinv.loss.metric
        return metric.MSE(**kwargs)
    elif metric_name == "MSE1":
        # Test importing from deepinv.metric
        return dinv.metric.MSE(**kwargs)
    elif metric_name == "MSE2":
        # Test importing from deepinv.loss directly
        return dinv.loss.MSE(**kwargs)
    elif metric_name == "NMSE":
        return metric.NMSE(**kwargs)
    elif metric_name == "NRMSE":
        return metric.NRMSE(**kwargs)
    elif metric_name == "MAE":
        return metric.MAE(**kwargs)
    elif metric_name == "PSNR":
        return metric.PSNR(**kwargs)
    elif metric_name == "SNR":
        return metric.SNR(**kwargs)
    elif metric_name == "SSIM":
        return metric.SSIM(**kwargs)
    elif metric_name == "LpNorm":
        return metric.LpNorm(**kwargs)
    elif metric_name == "L1L2":
        return metric.L1L2(**kwargs)
    elif metric_name == "LPIPS":
        return metric.LPIPS(device=device, **kwargs)
    elif metric_name == "ERGAS":
        return metric.ERGAS(factor=4, **kwargs)
    elif metric_name == "SAM":
        return metric.SpectralAngleMapper(**kwargs)
    elif metric_name == "HaarPSI":
        kwargs.pop("norm_inputs")
        return metric.HaarPSI(norm_inputs="clip", **kwargs)
    elif metric_name == "CosineSimilarity":
        return metric.CosineSimilarity(**kwargs)
    elif metric_name == "GMSD":
        return metric.GMSD(**kwargs)
    elif metric_name == "RecoveryCoefficient":
        return metric.RecoveryCoefficient(**kwargs)
    elif metric_name == "CNR":
        return metric.CNR(**kwargs)
    elif metric_name == "ContrastRecovery":
        return metric.ContrastRecovery(**kwargs)
    else:
        raise ValueError("Incorrect metric name.")


def choose_no_reference_metric(metric_name, device, **kwargs) -> metric.Metric:
    if metric_name == "NIQE":
        return metric.NIQE(
            patch_size=64,
            patch_overlap=32,
            denominator=1 / 255,
            **kwargs,
            device=device,
        )
    elif metric_name == "BRISQUE":
        return metric.BRISQUE(**kwargs, device=device)
    elif metric_name == "NIMA":
        # the technical head is the distortion-sensitive one; the aesthetic head can
        # reward mild blur, so it is not monotonic under the degradations tested here
        return metric.NIMA(variant="technical", **kwargs, device=device)
    elif metric_name == "QNR":
        return metric.QNR()
    elif metric_name == "BlurStrength":
        return metric.BlurStrength(**kwargs)
    elif metric_name == "SharpnessIndex":
        return metric.SharpnessIndex(**kwargs)
    elif metric_name == "SharpnessIndex1":
        return metric.SharpnessIndex(dequantize=False, **kwargs)
    elif metric_name == "SharpnessIndex2":
        return metric.SharpnessIndex(periodic_component=False, **kwargs)
    else:
        raise ValueError("Incorrect no-reference metric name.")


@pytest.fixture(scope="session")
def test_image():
    return load_example(
        "celeba_example.jpg",
        img_size=128,
        resize_mode="resize",
    )


@pytest.mark.parametrize("metric_name", FULL_REFERENCE_METRICS)
@pytest.mark.parametrize("train_loss", [True, False])
@pytest.mark.parametrize("norm_inputs", [None])
@pytest.mark.parametrize("channels", [1, 2, 3])
@pytest.mark.parametrize("max_pixel", [1, None])
@pytest.mark.parametrize("min_pixel", [0, None])
def test_full_reference_metrics(
    metric_name,
    train_loss,
    norm_inputs,
    rng,
    device,
    channels,
    test_image,
    max_pixel,
    min_pixel,
):
    metric_kwargs = {
        "complex_abs": channels == 2,
        "train_loss": train_loss,
        "norm_inputs": norm_inputs,
        "reduction": "mean",  # 'none' is tested below
    }
    if metric_name in ("SSIM", "PSNR"):
        metric_kwargs |= {"max_pixel": max_pixel, "min_pixel": min_pixel}
    elif max_pixel is None or min_pixel is None:
        pytest.skip("max_pixel or min_pixel set to None requires SSIM or PSNR.")

    m = choose_full_reference_metric(metric_name, device, **metric_kwargs)

    test_image = test_image.to(device)
    x = test_image.clone()

    x = x[:, :channels]

    if metric_name in ("SAM", "ERGAS") and channels < 3:
        pytest.skip("ERGAS or SAM must have multichannels.")

    x_hat = dinv.physics.GaussianNoise(sigma=0.1, rng=rng)(x)

    if metric_name == "LPIPS":
        x = x.clip(min=0.0, max=1.0)
        x_hat = x_hat.clip(min=0.0, max=1.0)
        if channels != 3:
            pytest.skip("LPIPS requires 3 channel input.")

    def get_metric_kwargs(t):
        if metric_name == "RecoveryCoefficient":
            return {"mask": torch.ones_like(t)}
        elif metric_name in ("CNR", "ContrastRecovery"):
            # single-channel masks so they stay broadcastable after complex_abs
            roi_mask = torch.zeros(t.shape[0], 1, *t.shape[2:], device=t.device)
            roi_mask[:, :, : t.shape[-2] // 2] = 1.0
            return {"roi_mask": roi_mask, "bg_mask": 1.0 - roi_mask}
        return {}

    if metric_name == "RecoveryCoefficient":
        with pytest.raises(
            ValueError, match="Recovery Coefficient requires a mask argument."
        ):
            m(x_hat, x)
    elif metric_name == "CNR":
        with pytest.raises(ValueError, match="CNR requires a `roi_mask` argument."):
            m(x_hat, x)
    elif metric_name == "ContrastRecovery":
        with pytest.raises(
            ValueError, match="ContrastRecovery requires a `roi_mask` argument."
        ):
            m(x_hat, x)

    # Test metric worse when image worse
    # In general, metrics can be either lower or higher = better
    # However, if we set train_loss=True, all metrics become lower = better.
    # CNR and ContrastRecovery are not distortion metrics (noise can increase contrast
    # or land near the ideal CR by chance), so the monotonicity check does not apply.
    if train_loss and metric_name not in ("CNR", "ContrastRecovery"):
        assert (
            m(x_hat, x, **get_metric_kwargs(x_hat)).item()
            > m(x, x, **get_metric_kwargs(x)).item()
        )

    # Test various args and kwargs which could be passed to metrics
    assert (
        m(x_hat, x, model=None, some_other_kwarg=None, **get_metric_kwargs(x_hat)) != 0
    )
    assert m(x_net=x_hat, x=x, some_other_kwarg=None, **get_metric_kwargs(x_hat)) != 0

    # Test summing metrics
    dummy_metric = metric.Metric(metric=lambda *a, **kw: 1)
    m2 = m + dummy_metric
    assert (
        m2(x_hat, x, **get_metric_kwargs(x_hat))
        == m(x_hat, x, **get_metric_kwargs(x_hat)) + 1
    )

    # Test no reduce works
    B = 5
    x_hat = torch.cat([x_hat] * B)
    m = choose_full_reference_metric(
        metric_name,
        device,
        complex_abs=channels == 2,
        train_loss=train_loss,
        norm_inputs=norm_inputs,
        reduction="none",
    )
    assert len(m(x_hat, x_hat, **get_metric_kwargs(x_hat))) == B


@pytest.mark.parametrize("metric_name", NO_REFERENCE_METRICS)
@pytest.mark.parametrize("train_loss", [True, False])
@pytest.mark.parametrize("norm_inputs", [None])
@pytest.mark.parametrize("channels", [1, 2, 3])
def test_no_reference_metrics(
    metric_name,
    train_loss,
    norm_inputs,
    rng,
    device,
    channels,
    test_image,
):
    metric_kwargs = {
        "complex_abs": channels == 2,
        "train_loss": train_loss,
        "norm_inputs": norm_inputs,
        "reduction": "mean",
    }

    if (
        metric_name in ("NIQE", "BRISQUE") and channels == 2
    ):  # NIQE and BRISQUE only act on 1- and 3-channel images.
        return

    m = choose_no_reference_metric(metric_name, device, **metric_kwargs)

    test_image = test_image.to(device)
    x = test_image.clone()

    if metric_name == "QNR":
        x_hat = x
        physics = dinv.physics.Pansharpen((3, 128, 128), device=device)
        y = physics(x)
        assert 0 < m(x_net=x_hat, y=y, physics=physics).item() < 1
        return

    x = x[:, :channels]

    # test noise
    x_hat = dinv.physics.GaussianNoise(sigma=0.1, rng=rng)(x)
    if metric_name not in ("BlurStrength",):  # BlurStrength not robust to noise.
        if not m.lower_better and not train_loss:
            assert m(x_hat).item() < m(x).item()
        else:
            assert m(x_hat).item() > m(x).item()

    # test blur
    x_hat = dinv.physics.BlurFFT(
        filter=dinv.physics.functional.gaussian_blur(sigma=(3, 3)),
        img_size=x.shape[1:],
        device=device,
    )(x)
    if not m.lower_better and not train_loss:
        assert m(x_hat).item() < m(x).item()
    else:
        assert m(x_hat).item() > m(x).item()

    # Test various args and kwargs which could be passed to metrics
    assert m(x_hat, None, model=None, some_other_kwarg=None) != 0
    assert m(x_net=x_hat, some_other_kwarg=None) != 0

    # Test summing metrics
    dummy_metric = metric.Metric(metric=lambda *a, **kw: 1)
    m2 = m + dummy_metric
    assert m2(x_hat) == m(x_hat) + 1

    # Test no reduce works
    B = 5
    x_hat = torch.cat([x_hat] * B)
    m = choose_no_reference_metric(
        metric_name,
        device,
        complex_abs=channels == 2,
        train_loss=train_loss,
        norm_inputs=norm_inputs,
        reduction="none",
    )
    assert len(m(x_hat)) == B


@pytest.mark.parametrize("functional_name", FUNCTIONALS)
def test_functional(functional_name, imsize_2_channel, device, rng):
    x = torch.rand((1, *imsize_2_channel), device=device, generator=rng)
    x_net = torch.rand((1, *imsize_2_channel), device=device, generator=rng)

    if functional_name == "cal_mse":
        # Note the torch losses average the batch so they are unsuitable for being used as metrics
        # However in these tests we set batch size to 1 so it doesn't matter
        assert metric.cal_mse(x_net, x) == torch.nn.MSELoss()(x_net, x)
        assert metric.MSE()(x_net, x) == torch.nn.MSELoss()(x_net, x)
        assert torch.allclose(
            metric.cal_mse(x_net, x), metric.LpNorm(p=2)(x_net, x) / x.numel()
        )

    elif functional_name == "cal_mae":
        assert metric.cal_mae(x_net, x) == torch.nn.L1Loss()(x_net, x)
        assert metric.MAE()(x_net, x) == torch.nn.L1Loss()(x_net, x)
        assert torch.allclose(
            metric.cal_mae(x_net, x), metric.LpNorm(p=1)(x_net, x) / x.numel()
        )

    elif functional_name == "cal_psnr":
        pytest.importorskip(
            "torchmetrics",
            reason="This test requires torchmetrics. It should be "
            "installed with `pip install torchmetrics`",
        )
        from torchmetrics.image import PeakSignalNoiseRatio

        torch_psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
        assert torch.allclose(metric.cal_psnr(x_net, x), torch_psnr(x_net, x))

    elif functional_name == "signal_noise_ratio":
        pytest.importorskip(
            "torchmetrics",
            reason="This test requires torchmetrics. It should be "
            "installed with `pip install torchmetrics`",
        )
        from torchmetrics.functional.audio import (
            signal_noise_ratio as signal_noise_ratio_ref,
        )

        # torchmetrics SNR only supports 1D inputs so we flatten the inputs
        x_net, x = x_net.flatten(1, -1), x.flatten(1, -1)

        assert torch.allclose(
            metric.signal_noise_ratio(x_net, x),
            signal_noise_ratio_ref(x_net, x, zero_mean=False),
        )


def test_metric_kwargs():
    # Test reduce
    x_hat = torch.tensor([[1.0, 1.0], [2.0, 2.0], [4.0, 4.0]])
    x = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    assert torch.all(metric.MSE(reduction="mean")(x_hat, x) == torch.tensor(7.0))
    assert torch.all(metric.MSE(reduction="sum")(x_hat, x) == torch.tensor(21.0))
    assert torch.all(
        metric.MSE(reduction="none")(x_hat, x) == torch.tensor([1.0, 4.0, 16.0])
    )

    # Test norm_inputs
    x_hat = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    assert torch.all(
        metric.MSE(norm_inputs="min_max")(x_hat, x)
        == torch.tensor([0.5000, 0.5000, 0.5000])
    )
    x = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    assert torch.allclose(
        metric.MSE(norm_inputs="l2")(x_hat, x),
        torch.tensor([0.0083, 0.0011, 0.0011]),
        atol=0.0001,
    )

    # Test standardize uses per-sample stats, not batch-wide
    x_hat = torch.tensor([[1.0, 2.0], [30.0, 40.0], [-5.0, 5.0]])
    x = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    batched = metric.MSE(norm_inputs="standardize")(x_hat, x)
    individual = torch.cat(
        [
            metric.MSE(norm_inputs="standardize")(x_hat[i : i + 1], x[i : i + 1])
            for i in range(x.shape[0])
        ]
    )
    assert torch.allclose(batched, individual)

    # Standardizing against itself is a no-op
    assert torch.allclose(
        metric.MSE(norm_inputs="standardize")(x, x), torch.zeros(x.shape[0])
    )

    # Constant sample (zero std) gives a finite result, also in low precision
    for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        x_const = torch.ones(1, 2, dtype=dtype)
        out = metric.MSE(norm_inputs="standardize")(x_const, x[:1].to(dtype))
        assert torch.isfinite(out).all()

    # Test complex_abs
    x = torch.tensor([[[1.0, 2.0], [1.0, 2.0]]])
    x = torch.complex(x[:, 0, :], x[:, 0, :])  # tensor([[1.+1.j, 2.+2.j]])
    assert torch.allclose(
        metric.MSE(complex_abs=True)(x, x * 0), torch.tensor([5.0000])
    )

    x_hat = torch.tensor([[[1.0], [1.0]]])
    x = x_hat * 0
    assert torch.allclose(
        metric.MSE(complex_abs=True)(x_hat, x), torch.tensor([2.0000])
    )
    assert torch.all(metric.MSE(complex_abs=False)(x_hat, x) == torch.tensor([1.0]))

    # Test train loss does nothing as MSE already lower_better=True
    assert torch.all(metric.MSE(train_loss=True)(x_hat, x) == torch.tensor([1.0]))


def test_center_crop():
    # Test center crop with positive int value
    x = torch.ones(2, 3, 32, 32)
    x_hat = torch.zeros(2, 3, 32, 32)

    # Test with int crop size (crops all spatial dimensions equally)
    m = metric.MSE(center_crop=16)
    result = m(x_hat, x)
    # After cropping to 16x16, each sample should have MSE of 1.0
    assert torch.all(result == torch.tensor([1.0, 1.0]))

    # Test with tuple crop size (crops last len(tuple) dimensions)
    m = metric.MSE(center_crop=(8, 8))
    result = m(x_hat, x)
    # After cropping to 8x8, each sample should have MSE of 1.0
    assert torch.all(result == torch.tensor([1.0, 1.0]))

    # Test with negative crop value (removes pixels from borders)
    x = torch.ones(2, 3, 32, 32)
    x_hat = x.clone()
    # Set borders to 0
    x_hat[:, :, :4, :] = 0  # top
    x_hat[:, :, -4:, :] = 0  # bottom
    x_hat[:, :, :, :4] = 0  # left
    x_hat[:, :, :, -4:] = 0  # right

    m = metric.MSE(center_crop=-4)  # Remove 4 pixels from each border
    result = m(x_hat, x)
    # After removing borders, we should have identical images
    assert torch.all(result == torch.tensor([0.0, 0.0]))

    # Test with zero crop value (removes 0 pixels from borders, i.e., no crop)
    m = metric.MSE(center_crop=0)
    result = m(x_hat, x)
    # With zero crop, borders are included and MSE should be > 0
    assert torch.all(result > 0)

    # Test that crop works with different metrics
    x = torch.ones(1, 1, 64, 64)
    x_hat = torch.zeros(1, 1, 64, 64)

    m_psnr = metric.PSNR(center_crop=32)
    result_psnr = m_psnr(x_hat, x)
    assert result_psnr.shape == torch.Size([1])

    m_mae = metric.MAE(center_crop=32)
    result_mae = m_mae(x_hat, x)
    assert torch.all(result_mae == torch.tensor([1.0]))

    # Test that None means no cropping
    m_none = metric.MSE(center_crop=None)
    x = torch.ones(1, 1, 32, 32)
    x_hat = torch.zeros(1, 1, 32, 32)
    result_none = m_none(x_hat, x)
    assert torch.all(result_none == torch.tensor([1.0]))

    # Test error handling: crop size larger than dimension
    m = metric.MSE(center_crop=64)
    x = torch.ones(1, 1, 32, 32)
    try:
        m(x, x)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "larger than dimension size" in str(e)

    # Test error handling: too many border pixels to remove
    m = metric.MSE(center_crop=-20)
    x = torch.ones(1, 1, 32, 32)
    try:
        m(x, x)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "remove entire dimension" in str(e)

    # Test if tuple has mixed signs
    try:
        m = metric.MSE(center_crop=(-8, 8))
        m(x, x)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert (
            "If center_crop is a tuple, all values must be either positive or negative."
            in str(e)
        )


@pytest.mark.parametrize("power_signal", [0.0, 1.0, 10.0])
@pytest.mark.parametrize("power_noise", [0.0, 1.0, 10.0])
def test_snr(power_signal, power_noise):
    x = torch.full((1, 1, 16, 16), math.sqrt(power_signal))
    y = x + torch.full((1, 1, 16, 16), math.sqrt(power_noise))

    snr = metric.signal_noise_ratio(y, x)

    if power_noise == 0.0 and power_signal == 0.0:
        assert torch.isnan(snr), f"Expected NaN SNR, got {snr.item()}"
    elif power_noise == 0.0:
        assert torch.isposinf(snr), f"Expected infinite SNR, got {snr.item()}"
    elif power_signal == 0.0:
        assert torch.isneginf(snr), f"Expected -infinite SNR, got {snr.item()}"
    else:
        target_snr = 10 * math.log10(power_signal / power_noise)
        assert torch.isclose(
            snr,
            torch.tensor(target_snr),
        ), f"Expected SNR {target_snr}, got {snr.item()}"


class _MockDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        num_samples: int,
        resolution: int,
        num_channels: int,
        dtype=torch.dtype,
        use_dict_output: bool = True,
    ):
        super().__init__()
        self.resolution = resolution
        self.n_samples = num_samples
        self.num_channels = num_channels
        self.dtype = dtype
        self.use_dict_output = use_dict_output

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        image = torch.rand(
            (self.num_channels, self.resolution, self.resolution), dtype=self.dtype
        )
        return {"x": image} if self.use_dict_output else image


@pytest.mark.parametrize("n_channels", (1, 3))
@pytest.mark.parametrize("dtype", (torch.float16, torch.float32, torch.float64))
def test_niqe_fit(n_channels: int, dtype: torch.dtype):
    # General Note: Testing whether weights created are useful is too complex here.
    # Therefore, we simply use dummy inputs to confirm
    # (i) Errors are raised on certain inputs
    # (ii) NIQE fit works as expected, without unexpected errors

    # Test if informative error raised if weights=None and metric called
    niqe = metric.NIQE(patch_size=32, patch_overlap=16, weights_path=None, dtype=dtype)
    test_tensor = torch.ones((1, n_channels, 128, 128))
    with pytest.raises(RuntimeError) as exc_info:
        result = niqe.metric(test_tensor)
    assert (
        str(exc_info.value)
        == "NIQE weights not loaded. Either pass weights_path at init or call create_weights first."
    )
    # Test fail on too low resolution
    low_res_ds = _MockDataset(
        num_samples=1,
        resolution=31,
        num_channels=n_channels,
        dtype=dtype,
    )
    with pytest.raises(RuntimeError) as exc_info:
        mu, cov = niqe.create_weights(low_res_ds)
    assert (
        str(exc_info.value)
        == "No patches collected. Consider lowering sharpness_threshold or checking dataset."
    )

    ds = _MockDataset(
        num_samples=2,
        resolution=40,
        num_channels=n_channels,
        dtype=dtype,
    )
    mu, cov = niqe.create_weights(ds, sharpness_threshold=0.1)
    assert mu.shape == torch.Size([36]) and cov.shape == torch.Size([36, 36])
    assert mu.dtype == cov.dtype and mu.dtype == dtype
    assert niqe.mu_p is not None and niqe.cov_p is not None
    assert torch.equal(niqe.mu_p, mu) and torch.equal(niqe.cov_p, cov)


def test_niqe_other_implementations(tmp_path):
    results_other_implementations = {
        "baboon": {"PyIQA": 5.738537788391113, "basicsr": 5.90808476428397},
        "barbara": {"PyIQA": 4.465195178985596, "basicsr": 4.621669738931946},
        "bridge": {"PyIQA": 2.5123531818389893, "basicsr": 2.5121616143607324},
        "coastguard": {"PyIQA": 5.468789577484131, "basicsr": 5.282670788211967},
        "comic": {"PyIQA": 4.254405498504639, "basicsr": 3.9421781727240037},
        "face": {"PyIQA": 8.72698974609375, "basicsr": 9.189687465717332},
        "flowers": {"PyIQA": 2.9371178150177, "basicsr": 3.094643463111649},
        "foreman": {"PyIQA": 5.505414009094238, "basicsr": 5.381376548613031},
        "lenna": {"PyIQA": 5.060755729675293, "basicsr": 5.484477923940196},
        "man": {"PyIQA": 3.76017427444458, "basicsr": 3.662171460656096},
        "monarch": {"PyIQA": 3.4054934978485107, "basicsr": 3.4319501014991114},
        "pepper": {"PyIQA": 7.261951446533203, "basicsr": 6.261429595525796},
        "ppt3": {"PyIQA": 5.532331466674805, "basicsr": 5.300301903526748},
        "zebra": {"PyIQA": 3.379080295562744, "basicsr": 3.339659586462774},
    }
    _ = dinv.datasets.Set14HR(root=tmp_path, download=True, use_dict_output=True)
    niqe = dinv.loss.metric.NIQE()
    for f in os.listdir(tmp_path / "Set14_HR"):
        fname = f.split(".")[0]
        path = tmp_path / "Set14_HR" / f
        img = Image.open(path).convert("RGB")
        arr = np.asarray(img).transpose(2, 0, 1)
        t = torch.tensor(arr).unsqueeze(0).to(dtype=torch.float32)
        result_dinv = float(niqe.metric(t))
        refs = results_other_implementations[fname]
        assert abs(result_dinv - refs["PyIQA"]) <= 1.0, (
            f"{fname}: deepinv={result_dinv:.4f}, PyIQA={refs['PyIQA']:.4f}, "
            f"diff={abs(result_dinv - refs['PyIQA']):.4f}"
        )
        assert abs(result_dinv - refs["basicsr"]) <= 1.0, (
            f"{fname}: deepinv={result_dinv:.4f}, basicsr={refs['basicsr']:.4f}, "
            f"diff={abs(result_dinv - refs['basicsr']):.4f}"
        )


def test_brisque_reference(test_image):
    # Note reference value from original pybrisque implementation (https://github.com/bukalapak/pybrisque) on the same image.
    brisque = metric.BRISQUE()
    assert abs(brisque(test_image).item() - 20.2606) < 1e-2

    # float64 reproduces the reference implementation to much higher precision
    brisque = metric.BRISQUE(dtype=torch.float64)
    assert abs(brisque(test_image).item() - 20.2606) < 1e-3

    # the metric is invariant to the intensity scale, up to max_pixel
    brisque = metric.BRISQUE(max_pixel=255)
    assert abs(brisque(test_image * 255).item() - 20.2606) < 1e-2


def test_brisque_input_validation():
    brisque = metric.BRISQUE()
    with pytest.raises(ValueError, match="expects batched, 2D data"):
        brisque(torch.rand(1, 1, 64))
    with pytest.raises(ValueError, match="only operates on 1- or 3-channel"):
        brisque(torch.rand(1, 4, 64, 64))


@pytest.mark.parametrize("variant", ("aesthetic", "technical"))
def test_nima(variant, test_image):
    nima = metric.NIMA(variant=variant)

    # the head predicts a distribution over the 10 score bins
    dist = nima.distribution(test_image)
    assert dist.shape == torch.Size([1, 10])
    assert torch.allclose(dist.sum(dim=1), torch.ones(1), atol=1e-5)

    # the score is the mean of that distribution, so it lies between 1 and 10
    score = nima(test_image)
    assert score.shape == torch.Size([1])
    assert 1 <= score.item() <= 10
    assert torch.allclose(score, dist @ torch.arange(1.0, 11.0), atol=1e-5)

    # higher is better, and both heads penalise added noise
    assert not nima.lower_better
    noisy = (test_image + 0.15 * torch.randn_like(test_image)).clamp(0, 1)
    assert nima(noisy).item() < score.item()

    # 1-channel input is accepted, and batching does not change per-image scores
    assert nima(test_image.mean(1, keepdim=True)).shape == torch.Size([1])
    batch = torch.cat([test_image, noisy])
    assert torch.allclose(
        nima(batch), torch.cat([nima(test_image), nima(noisy)]), atol=1e-5
    )


def test_nima_input_validation():
    nima = metric.NIMA()
    with pytest.raises(ValueError, match="expects batched, 2D data"):
        nima(torch.rand(1, 3, 64))
    with pytest.raises(ValueError, match="only operates on 1- or 3-channel"):
        nima(torch.rand(1, 4, 64, 64))
    with pytest.raises(ValueError, match="variant must be one of"):
        metric.NIMA(variant="artistic")


def test_gmsd():
    gmsd = metric.GMSD()
    x_net, x = torch.ones((1, 1, 16, 16)), torch.ones((2, 1, 16, 16))
    with pytest.raises(ValueError) as exc_info:
        out = gmsd(x_net, x)
    assert (
        str(exc_info.value)
        == "x_net and x must be same shape, but got (1, 1, 16, 16) and (2, 1, 16, 16)"
    )
    x_net, x = torch.ones((1, 1, 16, 16, 16)), torch.ones((1, 1, 16, 16, 16))
    with pytest.raises(ValueError) as exc_info:
        out = gmsd(x_net, x)
    assert (
        str(exc_info.value)
        == "GMSD requires tensors of shape (B, C, H, W). Got (1, 1, 16, 16, 16)"
    )

    # 2 uniform tensors --> gradient zero in both --> no diff --> 0
    x_net, x = torch.ones((1, 1, 16, 16)), 2 * torch.ones((1, 1, 16, 16))
    out = gmsd(x_net, x)
    assert torch.equal(out, torch.zeros((1,)))

    # We can calculate this mathematically due to padding 'replicate' when applying prewitt
    x_net, x = torch.ones((1, 1, 16, 16)), torch.ones((1, 1, 16, 16))
    x[:, :, :4] = 2
    out = gmsd(x_net, x)
    assert torch.isclose(out, torch.tensor((0.33,)), atol=3e-4)

    # Same, but check for multi-channel
    x_net, x = torch.ones((1, 6, 16, 16)), torch.ones((1, 6, 16, 16))
    x[:, :, :4] = 2
    out = gmsd(x_net, x)
    assert torch.isclose(out, torch.tensor((0.33,)), atol=3e-4)


def test_masked_distortion_metrics(rng, device):
    r"""Test that MSE/MAE/PSNR with a mask only average over the masked voxels."""
    B, C, H, W = 3, 2, 8, 8
    x = torch.rand(B, C, H, W, generator=rng, device=device)
    x_net = x + 0.1 * torch.randn(B, C, H, W, generator=rng, device=device)

    # binary mask over the top half, with a single channel (broadcast over C)
    mask = torch.zeros(B, 1, H, W, device=device)
    mask[:, :, : H // 2] = 1.0

    # masked MSE equals manual masked computation (mask broadcast over channels)
    mask_full = mask.expand_as(x)
    mse_manual = ((x_net - x) ** 2 * mask_full).sum(dim=(1, 2, 3)) / mask_full.sum(
        dim=(1, 2, 3)
    )
    assert torch.allclose(metric.MSE()(x_net, x, mask=mask), mse_manual)

    mae_manual = ((x_net - x).abs() * mask_full).sum(dim=(1, 2, 3)) / mask_full.sum(
        dim=(1, 2, 3)
    )
    assert torch.allclose(metric.MAE()(x_net, x, mask=mask), mae_manual)

    psnr_manual = -10.0 * torch.log10(mse_manual + 1e-8)
    assert torch.allclose(metric.PSNR()(x_net, x, mask=mask), psnr_manual)

    # a mask of all ones gives the unmasked metric
    ones = torch.ones_like(x)
    assert torch.allclose(metric.MSE()(x_net, x, mask=ones), metric.MSE()(x_net, x))
    assert torch.allclose(metric.PSNR()(x_net, x, mask=ones), metric.PSNR()(x_net, x))

    # masks with fewer dims (e.g. (1, H, W)) broadcast correctly
    mask_small = torch.zeros(1, H, W, device=device)
    mask_small[:, : H // 2] = 1.0
    assert torch.allclose(
        metric.PSNR()(x_net, x, mask=mask_small), metric.PSNR()(x_net, x, mask=mask)
    )

    # non-broadcastable mask raises a ValueError
    with pytest.raises(ValueError, match="not broadcastable"):
        metric.PSNR()(x_net, x, mask=torch.zeros(3, 3, device=device))

    # center_crop is applied to the mask as well
    x_c = torch.rand(B, C, 12, 12, generator=rng, device=device)
    x_net_c = x_c + 0.1 * torch.randn(B, C, 12, 12, generator=rng, device=device)
    mask_c = torch.ones(B, 1, 12, 12, device=device)
    out = metric.PSNR(center_crop=8)(x_net_c, x_c, mask=mask_c)
    assert out.shape == (B,)


def test_contrast_metrics(device):
    r"""Test CNR and ContrastRecovery against manual computations."""
    B, H, W = 2, 8, 8
    x = torch.rand(B, 1, H, W, device=device)
    x_net = x + 0.05 * torch.randn(B, 1, H, W, device=device)

    roi_mask = torch.zeros(B, 1, H, W, device=device)
    roi_mask[:, :, : H // 2] = 1.0
    bg_mask = 1.0 - roi_mask

    dims = (1, 2, 3)
    mu_roi = (x_net * roi_mask).sum(dim=dims) / roi_mask.sum(dim=dims)
    mu_bg = (x_net * bg_mask).sum(dim=dims) / bg_mask.sum(dim=dims)
    sigma_bg = (
        (((x_net - mu_bg.view(-1, 1, 1, 1)) ** 2) * bg_mask).sum(dim=dims)
        / bg_mask.sum(dim=dims)
    ).sqrt()
    cnr_manual = (mu_roi - mu_bg) / (sigma_bg + 1e-7)
    assert torch.allclose(metric.CNR()(x_net, roi_mask=roi_mask, bg_mask=bg_mask), cnr_manual, atol=1e-5)

    # default bg_mask is the complement of the ROI mask
    assert torch.allclose(
        metric.CNR()(x_net, roi_mask=roi_mask),
        metric.CNR()(x_net, roi_mask=roi_mask, bg_mask=bg_mask),
    )

    # ContrastRecovery is 100 for a perfect reconstruction
    cr = metric.ContrastRecovery()
    assert torch.allclose(
        cr(x, x, roi_mask=roi_mask, bg_mask=bg_mask), 100.0 * torch.ones(B, device=device), atol=1e-2
    )

    # manual CR computation
    a_roi = (x * roi_mask).sum(dim=dims) / roi_mask.sum(dim=dims)
    a_bg = (x * bg_mask).sum(dim=dims) / bg_mask.sum(dim=dims)
    cr_manual = ((mu_roi / (mu_bg + 1e-7) - 1) / (a_roi / (a_bg + 1e-7) - 1)) * 100
    assert torch.allclose(cr(x_net, x, roi_mask=roi_mask, bg_mask=bg_mask), cr_manual, atol=1e-3)

    # higher contrast in the ROI gives higher CNR
    x_hi = x.clone()
    x_hi[:, :, : H // 2] += 1.0
    assert (metric.CNR()(x_hi, roi_mask=roi_mask, bg_mask=bg_mask) > metric.CNR()(x, roi_mask=roi_mask, bg_mask=bg_mask)).all()

    # train_loss inversion: CR loss is |CR - 100|, CNR loss is -CNR
    assert torch.allclose(
        metric.ContrastRecovery(train_loss=True)(x, x, roi_mask=roi_mask, bg_mask=bg_mask),
        torch.zeros(B, device=device), atol=1e-2,
    )
    cnr_val = metric.CNR()(x_net, roi_mask=roi_mask, bg_mask=bg_mask)
    assert torch.allclose(
        metric.CNR(train_loss=True)(x_net, roi_mask=roi_mask, bg_mask=bg_mask), -cnr_val
    )

    # errors
    with pytest.raises(ValueError, match="requires a `roi_mask`"):
        metric.CNR()(x_net)
    with pytest.raises(ValueError, match="full-reference metric"):
        metric.ContrastRecovery()(x_net, None, roi_mask=roi_mask)
    with pytest.raises(ValueError, match="not broadcastable"):
        metric.CNR()(x_net, roi_mask=torch.zeros(3, 3, device=device))


def test_wrapped_metric_kwargs_introspection(device):
    r"""
    A Metric wrapping a raw function without **kwargs should ignore extra keyword
    arguments (e.g. mask, model, physics passed by the Trainer) instead of crashing.
    """
    def my_mse(a, b):  # no **kwargs
        return (a - b).pow(2).mean(dim=tuple(range(1, a.ndim)))

    m = metric.Metric(metric=my_mse)
    x = torch.rand(2, 1, 8, 8, device=device)
    x_net = x + 0.1
    out = m(x_net, x, mask=torch.ones_like(x), model=None, physics=None, y=None)
    assert torch.allclose(out, my_mse(x_net, x))

    # a wrapped function that does accept **kwargs still receives everything
    seen = {}

    def my_mse_kwargs(a, b, **kwargs):
        seen.update(kwargs)
        return (a - b).pow(2).mean(dim=tuple(range(1, a.ndim)))

    m2 = metric.Metric(metric=my_mse_kwargs)
    m2(x_net, x, mask=torch.ones_like(x), model=None)
    assert seen["mask"] is not None and seen["model"] is None
