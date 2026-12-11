import pytest
import os
import json
from unittest.mock import patch, MagicMock
import contextlib

import torch
from torch.utils.data import DataLoader

import deepinv as dinv
from deepinv.loss.metric.distortion import PSNR
from deepinv.datasets.base import ImageDataset

from dummy import DummyCircles, DummyModel

from deepinv.tests.test_physics import find_operator

MODEL_LIST_1_CHANNEL = [
    "autoencoder",
    "drunet",
    "dncnn",
    "median",
    "tgv",
    "waveletdenoiser",
    "waveletdict",
    "epll",
    "restormer",
    "promptir",
    "ncsnpp",
    "adinv.modelsunet",
    "deal",
    "ffdnet",
    "mprnet",
]
MODEL_LIST = MODEL_LIST_1_CHANNEL + [
    "bm3d",
    "gsdrunet",
    "scunet",
    "swinir",
    "tv",
    "unet",
    "waveletdict_hard",
    "waveletdict_topk",
    "dsccp",
    "bilateral",
]

REST_MODEL_LIST = [
    "ram",
    "modl",
    "varnet",
    "pannet",
]

LINEAR_OPERATORS = [
    "inpainting",
    "demosaicing",
    "denoising",
    "fftdeblur",
    "deblur_valid",
    "super_resolution_circular",
    "MRI",
    "MultiCoilMRI",
    "pansharpen_circular",
]  # this is a reduced list of linear operators for testing restoration models.

CHANNELS = [
    1,
    2,
    3,
]


@pytest.fixture
def rng(device):
    return torch.Generator(device).manual_seed(0)


def choose_denoiser(name, imsize):
    if name.startswith("waveletdict") or name == "waveletdenoiser":
        pytest.importorskip(
            "ptwt",
            reason="This test requires pytorch_wavelets. It should be "
            "installed with `pip install "
            "git+https://github.com/fbcotter/pytorch_wavelets.git`",
        )
    if name == "bm3d":
        pytest.importorskip(
            "bm3d",
            reason="This test requires bm3d. It should be "
            "installed with `pip install bm3d`",
        )

    if name == "unet":
        out = dinv.models.UNet(in_channels=imsize[0], out_channels=imsize[0])
    elif name == "drunet":
        out = dinv.models.DRUNet(in_channels=imsize[0], out_channels=imsize[0])
    elif name == "scunet":
        out = dinv.models.SCUNet(in_nc=imsize[0])
    elif name == "gsdrunet":
        out = dinv.models.GSDRUNet(in_channels=imsize[0], out_channels=imsize[0])
    elif name == "bm3d":
        out = dinv.models.BM3D()
    elif name == "dncnn":
        out = dinv.models.DnCNN(in_channels=imsize[0], out_channels=imsize[0])
    elif name == "lpn":
        out = dinv.models.LPN(pretrained=None)
    elif name == "waveletdenoiser":
        out = dinv.models.WaveletDenoiser()
    elif name == "waveletdict":
        out = dinv.models.WaveletDictDenoiser()
    elif name == "waveletdict_hard":
        out = dinv.models.WaveletDictDenoiser(non_linearity="hard")
    elif name == "waveletdict_topk":
        out = dinv.models.WaveletDictDenoiser(non_linearity="topk")
    elif name == "tgv":
        out = dinv.models.TGVDenoiser(n_it_max=10)
    elif name == "tv":
        out = dinv.models.TVDenoiser(n_it_max=10)
    elif name == "median":
        out = dinv.models.MedianFilter()
    elif name == "autoencoder":
        out = dinv.models.AutoEncoder(dim_input=imsize[0] * imsize[1] * imsize[2])
    elif name == "swinir":
        out = dinv.models.SwinIR(in_chans=imsize[0])
    elif name == "epll":
        out = dinv.models.EPLLDenoiser(channels=imsize[0])
    elif name == "restormer":
        out = dinv.models.Restormer(in_channels=imsize[0], out_channels=imsize[0])
    elif name == "promptir":
        out = dinv.models.PromptIR(
            in_channels=imsize[0], out_channels=imsize[0], pretrained=None
        )
    elif name == "ncsnpp":
        out = dinv.models.NCSNpp(
            in_channels=imsize[0],
            out_channels=imsize[0],
            img_resolution=imsize[1],
            pretrained=None,
        )

    elif name == "adinv.modelsunet":
        out = dinv.models.ADMUNet(
            in_channels=imsize[0],
            out_channels=imsize[0],
            img_resolution=imsize[1],
            pretrained=None,
        )

    elif name == "deal":
        out = dinv.models.DEAL(
            sigma_denoiser=0.1,
            lambda_reg=10.0,
            auto_scale=False,
            color=(imsize[0] == 3),
            pretrained=None,
            inner_iter=3,  # no performance test, so we can keep that value low
        )
    elif name == "ram":
        out = dinv.models.RAM()
    elif name == "dsccp":
        out = dinv.models.DScCP()
    elif name == "bilateral":
        out = dinv.models.BilateralFilter()
    elif name == "ffdnet":
        out = dinv.models.FFDNet(
            img_channels=imsize[0], n_conv_layers=2, nf=16, pretrained=None
        )
    elif name == "mprnet":
        out = dinv.models.MPRNet(
            in_channels=imsize[0],
            out_channels=imsize[0],
            n_feat=10,
            scale_orsnetfeats=10,
            scale_unetfeats=10,
            num_cab=1,
        )
    else:
        raise Exception("Unknown denoiser")

    return out.eval()


def choose_restoration_model(name, in_channels=3, out_channels=3, pretrained=None):
    if name == "ram":
        out = dinv.models.RAM(pretrained=pretrained)
    elif name == "modl" or name == "varnet":
        denoiser = dinv.models.DnCNN(
            in_channels, out_channels, 7, pretrained=pretrained
        )
        if name == "modl":
            out = dinv.models.MoDL(denoiser=denoiser, num_iter=3)
        else:
            out = dinv.models.VarNet(
                num_cascades=3,
                mode=name,
                denoiser=denoiser,
            )
    elif name == "pannet":
        hrms_shape = (8, 16, 16)  # manually adjust
        out = dinv.models.PanNet(hrms_shape=hrms_shape, scale_factor=4)
    else:
        raise Exception("Unknown restoration model")
    return out.eval()


@pytest.mark.parametrize("n_spatial", [2, 3])
def test_TVs_adjoint(n_spatial):
    r"""
    This tests the adjointness of the finite difference operator used in TV and TGV regularisation.
    """
    spatial_dims = (20,) * n_spatial

    # Test TVDenoiser nabla/nabla_adjoint
    model = dinv.models.TVDenoiser(n_it_max=10)

    u = torch.randn((4, 3, *spatial_dims)).type(torch.DoubleTensor)
    Au = model.nabla(u)
    v = torch.randn(*Au.shape).type(Au.dtype)
    Atv = model.nabla_adjoint(v)
    e = v.flatten() @ Au.flatten() - Atv.flatten() @ u.flatten()

    assert torch.allclose(e, torch.tensor([0.0], dtype=torch.float64))

    # Test TGVDenoiser nabla/nabla_adjoint
    model = dinv.models.TGVDenoiser(n_it_max=10)

    u = torch.randn((4, 3, *spatial_dims)).type(torch.DoubleTensor)
    Au = model.nabla(u)
    v = torch.randn(*Au.shape).type(Au.dtype)
    Atv = model.nabla_adjoint(v)
    e = v.flatten() @ Au.flatten() - Atv.flatten() @ u.flatten()

    assert torch.allclose(e, torch.tensor([0.0], dtype=torch.float64))

    # Test TGVDenoiser epsilon/epsilon_adjoint
    u = torch.randn((2, 3, *spatial_dims, n_spatial)).type(torch.DoubleTensor)
    Au = model.epsilon(u)
    v = torch.randn(*Au.shape).type(Au.dtype)
    Atv = model.epsilon_adjoint(v)
    e = v.flatten() @ Au.flatten() - Atv.flatten() @ u.flatten()

    assert torch.allclose(e, torch.tensor([0.0], dtype=torch.float64))


def test_wavelet_adjoints():
    pytest.importorskip(
        "ptwt",
        reason="This test requires ptwt. It should be "
        "installed with `pip install ptwt`",
    )

    torch.manual_seed(0)

    def gen_function(Au, wvdim=2):
        r"""
        A helper function to generate a random tensor of the same shape as a wavelet decomposition.
        """
        out = [torch.randn_like(Au[0])]

        if wvdim == 2:
            for l in range(1, len(Au)):
                out = out + [[torch.randn_like(Aul) for Aul in Au[l]]]

        elif wvdim == 3:
            for l in range(1, len(Au)):
                out = out + [{key: torch.randn_like(Au[l][key]) for key in Au[l]}]
        return out

    for dimension in ["2d", "3d"]:
        wvdim = 2 if dimension == "2d" else 3

        model = dinv.models.WaveletDenoiser(wvdim=wvdim)

        def A_f(x):
            dx = model.dwt(x)
            Ax = model.flatten_coeffs(dx)
            return dx, Ax

        def gen_rand(Au):
            v = gen_function(Au, wvdim=wvdim)
            v_flat = model.flatten_coeffs(v)
            return v, v_flat

        # Note: we only check the adjointness for square tensors as a reshape is performed in our proximal solvers
        # to handle non-square tensors.
        if wvdim == 2:
            u = torch.randn((2, 3, 20, 20)).type(torch.DoubleTensor)
        else:
            u = torch.randn((2, 3, 20, 20, 20)).type(torch.DoubleTensor)

        Au, Au_flat = A_f(u)
        v, v_flat = gen_rand(Au)
        Atv = model.iwt(v)
        e = v_flat.flatten() @ Au_flat.flatten() - Atv.flatten() @ u.flatten()

        assert torch.allclose(e, torch.tensor([0.0], dtype=torch.float64))


def test_wavelet_models_identity():
    # We check that variational models yield identity when regularization parameter is set to 0.

    pytest.importorskip(
        "ptwt",
        reason="This test requires pytorch_wavelets. It should be "
        "installed with `pip install "
        "git+https://github.com/fbcotter/pytorch_wavelets.git`",
    )

    # 1. Wavelet denoiser (single & dictionary)
    for dimension in ["2d", "3d"]:
        wvdim = 2 if dimension == "2d" else 3
        x = (
            torch.randn((4, 3, 31, 27))
            if dimension == "2d"
            else torch.randn((4, 3, 31, 27, 29))
        )
        for non_linearity in ["soft", "hard"]:
            model = dinv.models.WaveletDenoiser(
                non_linearity=non_linearity, wvdim=wvdim
            )
            ths = (
                0.0 if non_linearity in ["soft", "hard"] else 1.0
            )  # topk counts the number of coefficients to keep
            x_hat = model(x, ths)
            assert x_hat.shape == x.shape
            assert torch.allclose(
                x, x_hat, atol=1e-5
            )  # The model should be the identity

        model = dinv.models.WaveletDictDenoiser(
            list_wv=["haar", "db3", "db8"], non_linearity="soft", wvdim=wvdim
        )
        x_hat = model(x, 0.0)
        assert x_hat.shape == x.shape
        assert torch.allclose(x, x_hat, atol=1e-5)  # The model should be the identity

    # 2. Wavelet Prior
    for dimension in ["2d", "3d"]:
        wvdim = 2 if dimension == "2d" else 3
        x = (
            torch.ones((4, 3, 31, 27))
            if dimension == "2d"
            else torch.ones((4, 3, 31, 27, 29))
        )
        level = 3
        prior = dinv.optim.prior.WaveletPrior(wvdim=wvdim, p=1, level=level)
        g_nonflat = prior(x, reduce=False)
        g_flat = prior(x, reduce=True)
        assert g_nonflat.dim() > 0
        assert g_nonflat.size(1) == 3 * level if wvdim == 2 else 7 * level
        assert g_flat.dim() == 1  # Batch dimension

        assert torch.allclose(g_nonflat.abs().sum(dim=1), g_flat)


def test_TV_models_identity():
    # Next priors are checked for 2D only
    x = torch.randn((4, 3, 31, 27))

    # 3. TV
    model = dinv.models.TVDenoiser(n_it_max=10)
    x_hat = model(x, 0.0)
    assert x_hat.shape == x.shape
    assert torch.allclose(x, x_hat, atol=1e-5)  # The model should be the identity

    # 4. TGV
    model = dinv.models.TGVDenoiser(n_it_max=10)
    x_hat = model(
        x, 1e-6
    )  # There is some numerical instability when the regularization parameter is 0
    assert x_hat.shape == x.shape
    assert torch.allclose(x, x_hat, atol=1e-5)  # The model should be the identity


def test_bm3d_consistency(load_example_image):
    pytest.importorskip(
        "ptwt",
        reason="This test requires pytorch_wavelets. It should be "
        "installed with `pip install "
        "git+https://github.com/fbcotter/pytorch_wavelets.git`",
    )
    pytest.importorskip(
        "bm3d",
        reason="This test requires bm3d. It should be "
        "installed with `pip install bm3d`",
    )
    # Load 2 example images
    x1 = load_example_image(
        "butterfly.png",
        img_size=64,
        resize_mode="resize",
    )
    x2 = load_example_image(
        "celeba_example.jpg",
        img_size=64,
        resize_mode="resize",
    )
    x = torch.cat([x1, x2, x1], dim=0)
    sigma = torch.tensor([0.1, 0.1, 0.1])
    rng = torch.Generator().manual_seed(123)
    y = x + sigma.view(-1, 1, 1, 1) * torch.randn(x.shape, generator=rng)
    # Load BM3D
    model_legacy = dinv.models.BM3D(use_legacy=True)
    model_new = dinv.models.BM3D(use_legacy=False)
    x_hat_legacy = model_legacy(y, sigma)
    x_hat_new = model_new(y, sigma)
    print(torch.max(torch.abs(x_hat_legacy - x_hat_new)))
    assert torch.allclose(x_hat_legacy, x_hat_new, atol=1e-1)


def test_restormer_reflect_padding(device):
    r"""
    Test that Restormer in eval mode pads the input with reflection (as in the official
    Restormer test scripts) when the spatial dimensions are not multiples of 8.
    """
    torch.manual_seed(0)
    model = (
        dinv.models.Restormer(in_channels=1, out_channels=1, pretrained=None)
        .to(device)
        .eval()
    )
    x = torch.rand((1, 1, 37, 31), device=device)  # 37 and 31 are not multiples of 8
    with torch.no_grad():
        out = model(x)
        h, w = x.shape[-2:]
        padded = torch.nn.functional.pad(x, (0, (-w) % 8, 0, (-h) % 8), mode="reflect")
        ref = model.forward_restormer(padded)[..., :h, :w]
    assert out.shape == x.shape
    assert torch.allclose(out, ref, atol=1e-5)


@pytest.mark.parametrize("denoiser", MODEL_LIST)
def test_denoiser_color(imsize, device, denoiser):
    # NCSNpp, Adinv.modelsUnet and MPRNet only support imsize that divisible by 8
    if denoiser in ["ncsnpp", "adinv.modelsunet", "mprnet"]:
        imsize = (imsize[0], (imsize[1] // 8) * 8, (imsize[2] // 8) * 8)

    # FFDNet requires spatial size divisble 2
    if denoiser in ["ffdnet"]:
        imsize = (imsize[0], (imsize[1] // 2) * 2, (imsize[2] // 2) * 2)

    model = choose_denoiser(denoiser, imsize).to(device)
    torch.manual_seed(0)
    sigma = 0.2
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
    x = torch.ones(imsize, device=device).unsqueeze(0)
    y = physics(x)
    x_hat = model(y, sigma)

    assert x_hat.shape == x.shape


@pytest.mark.parametrize("denoiser", MODEL_LIST + ["lpn"])
def test_denoiser_gray(imsize_1_channel, device, denoiser):
    # except scunet and dsccp, all models support 1 channel
    if denoiser not in ["scunet", "dsccp"]:
        # NCSNpp, Adinv.modelsUnet and MPRNet only support imsize that divisible by 8
        if denoiser in ["ncsnpp", "adinv.modelsunet", "mprnet"]:
            imsize_1_channel = (
                imsize_1_channel[0],
                (imsize_1_channel[1] // 8) * 8,
                (imsize_1_channel[2] // 8) * 8,
            )
        # FFDNet requires spatial size divisble 2
        if denoiser in ["ffdnet"]:
            imsize_1_channel = (
                imsize_1_channel[0],
                (imsize_1_channel[1] // 2) * 2,
                (imsize_1_channel[2] // 2) * 2,
            )
        model = choose_denoiser(denoiser, imsize_1_channel).to(device)

        torch.manual_seed(0)
        sigma = 0.2
        physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
        x = torch.ones(imsize_1_channel, device=device).unsqueeze(0)
        y = physics(x)
        x_hat = model(y, sigma)

        assert x_hat.shape == x.shape


@pytest.mark.parametrize("batch_size", [1, 2])
def test_equivariant(imsize, device, batch_size):
    # 1. Check that the equivariance module is compatible with a denoiser
    model = dinv.models.DRUNet(in_channels=imsize[0], out_channels=imsize[0])

    model = (
        dinv.models.EquivariantDenoiser(model, random=True)  # Roto-reflections
        .to(device)
        .eval()
    )

    torch.manual_seed(0)
    sigma = 0.2
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
    x = torch.ones((batch_size, *imsize), device=device)
    y = physics(x)
    x_hat = model(y, sigma)

    assert x_hat.shape == x.shape

    # 2. Check that the equivariance module yields the identity when the denoiser is the identity
    model_id = DummyModel()

    list_transforms = [
        dinv.transform.Rotate(
            multiples=90, positive=True, n_trans=4, constant_shape=False
        ),  # full group
        dinv.transform.Rotate(
            multiples=90, positive=True, n_trans=1, constant_shape=False
        ),  # subsampled
        dinv.transform.Reflect(dim=[-1], n_trans=2),  # full group
        dinv.transform.Reflect(dim=[-1], n_trans=2)
        * dinv.transform.Rotate(
            multiples=90, positive=True, n_trans=3, constant_shape=False
        ),  # compound group
    ]

    # constant_shape False as imsize is rectangular. For square images, ignore constant_shape.

    for transform in list_transforms:
        model = dinv.models.EquivariantDenoiser(model_id, transform=transform).to(
            device
        )

        x = torch.ones((batch_size, *imsize), device=device)
        y = physics(x)
        y_hat = model(y, sigma)

        assert torch.allclose(y, y_hat)


@pytest.mark.parametrize("denoiser", MODEL_LIST_1_CHANNEL)
def test_denoiser_1_channel(imsize_1_channel, device, denoiser):
    if denoiser in ["ncsnpp", "adinv.modelsunet", "mprnet"]:
        imsize_1_channel = list(imsize_1_channel)
        if imsize_1_channel[1] % 8 > 0:
            imsize_1_channel[1] = 32
        if imsize_1_channel[2] % 8 > 0:
            imsize_1_channel[2] = 32
    # FFDNet requires spatial size divisble 2
    if denoiser in ["ffdnet"]:
        imsize_1_channel = (
            imsize_1_channel[0],
            (imsize_1_channel[1] // 2) * 2,
            (imsize_1_channel[2] // 2) * 2,
        )
    model = choose_denoiser(denoiser, imsize_1_channel).to(device)

    torch.manual_seed(0)
    sigma = 0.2
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
    x = torch.ones(imsize_1_channel, device=device).unsqueeze(0)
    y = physics(x)

    x_hat = model(y, sigma)

    assert x_hat.shape == x.shape


@pytest.mark.parametrize("denoiser", MODEL_LIST_1_CHANNEL)
@pytest.mark.parametrize("batch_size", [1, 2])
def test_denoiser_sigma_gray(batch_size, denoiser, device):
    img_size = (1, 16, 16)
    model = choose_denoiser(denoiser, img_size).to(device)
    noiser = dinv.physics.GaussianNoise()

    x = torch.ones((batch_size,) + img_size, device=device, dtype=torch.float32)
    # Same sigma for all image in the batch
    sigma = torch.tensor(0.1)
    y = noiser(x, sigma=sigma)
    with torch.no_grad():
        x_hat = model(y, sigma)
    assert x_hat.shape == x.shape

    # Same sigma but a float
    with torch.no_grad():
        x_hat = model(y, sigma)
    assert x_hat.shape == x.shape

    # Each sigma for each image in the batch
    if batch_size > 1:
        sigma = torch.linspace(0.1, 0.3, batch_size, device=device)
        with torch.no_grad():
            y = noiser(x, sigma=sigma)
            x_hat = model(y, sigma)
        assert x_hat.shape == x.shape


@pytest.mark.parametrize("denoiser", MODEL_LIST)
@pytest.mark.parametrize("batch_size", [1, 2])
def test_denoiser_sigma_color(batch_size, denoiser, device):
    img_size = (3, 16, 16)
    model = choose_denoiser(denoiser, img_size).to(device)
    noiser = dinv.physics.GaussianNoise()
    x = torch.ones((batch_size,) + img_size, device=device, dtype=torch.float32)
    # Same sigma for all image in the batch
    sigma = torch.tensor(0.1)
    y = noiser(x, sigma=sigma)
    with torch.no_grad():
        x_hat = model(y, sigma)
    assert x_hat.shape == x.shape

    # Same sigma but a float
    with torch.no_grad():
        x_hat = model(y, sigma)
    assert x_hat.shape == x.shape

    # Each sigma for each image in the batch
    if batch_size > 1:
        sigma = torch.linspace(0.1, 0.3, batch_size, device=device)
        with torch.no_grad():
            y = noiser(x, sigma=sigma)
            x_hat = model(y, sigma)
        assert x_hat.shape == x.shape


DENOISERS_3D = {
    dinv.models.DnCNN: {
        "depth": 2,
        "nf": 8,
        "pretrained": None,
    },
    dinv.models.DRUNet: {
        "in_channels": 1,
        "out_channels": 1,
        "nc": [8, 8, 8, 8],
        "nb": 2,
        "pretrained": None,
    },
    dinv.models.UNet: {"scales": 2},
    dinv.models.BM4D: {},
    dinv.models.MPRNet: {
        "n_feat": 10,
        "scale_orsnetfeats": 10,
        "scale_unetfeats": 10,
        "num_cab": 1,
    },
}


@pytest.mark.parametrize("model", DENOISERS_3D.items())
def test_3d_denoisers(model, device):
    default_args = {"in_channels": 1, "out_channels": 1, "dim": "3d", "device": device}
    model, args = model
    if model == dinv.models.BM4D:
        pytest.importorskip(
            "bm4d",
            reason="This test requires bm4d. It should be "
            "installed with `pip install bm4d`",
        )
    else:
        args.update(default_args)
    net = model(**args)
    test_tensor = torch.randn((1, 1, 32, 32, 32), device=device)
    out = net(test_tensor, sigma=0.1)
    assert out.shape == test_tensor.shape


@pytest.mark.parametrize("level", [3, 5, 6])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("non_linearity", ["soft", "hard", "topk"])
def test_wavelet_denoiser_ths(
    level, channels, dimension, non_linearity, batch_size, device
):
    pytest.importorskip(
        "ptwt",
        reason="This test requires pytorch_wavelets. It should be "
        "installed with `pip install "
        "git+https://github.com/fbcotter/pytorch_wavelets.git`",
    )
    model = dinv.models.WaveletDenoiser(
        level=level, wvdim=dimension, non_linearity=non_linearity
    ).to(device)
    img_size = (batch_size, channels, 64, 64)
    y = torch.randn(img_size, dtype=torch.float32).to(device)

    # Test with a float threshold
    ths = 0.1
    x_hat = model(y, ths)
    assert x_hat.shape == y.shape
    # Test with a tensor threshold
    ths_tensor = torch.tensor([ths] * batch_size, device=device)
    x_hat = model(y, ths_tensor)
    assert x_hat.shape == y.shape
    # Test with a tensor for each level
    ths_tensor = torch.rand((batch_size, level), device=device)
    x_hat = model(y, ths_tensor)
    assert x_hat.shape == y.shape

    # Test with a tensor for batch, level and wavelet dimension
    numel = 3 if dimension == 2 else 7
    ths_tensor = torch.rand((batch_size, level, numel), device=device)
    x_hat = model(y, ths_tensor)
    assert x_hat.shape == y.shape


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("is_complex", [False, True])
def test_wavelet_decomposition(channels, dimension, is_complex, batch_size, device):
    pytest.importorskip(
        "ptwt",
        reason="This test requires pytorch_wavelets. It should be "
        "installed with `pip install "
        "git+https://github.com/fbcotter/pytorch_wavelets.git`",
    )
    model = dinv.models.WaveletDenoiser(
        level=1, wvdim=dimension, is_complex=is_complex
    ).to(device)
    img_size = (
        (batch_size, channels, 64, 64)
        if dimension == 2
        else (batch_size, channels, 8, 64, 64)
    )
    # Test the wavelet decomposition and reconstruction
    base = torch.float32
    dtype = base.to_complex() if is_complex else base
    x = torch.randn(img_size, dtype=dtype, device=device)
    # 1 decomposition
    out = model.dwt(x)
    x_hat = model.iwt(out)

    # For some reason the precision is more than 100x lower on GPU.
    tol = 1e-3 if torch.device(device).type == "cuda" else 1e-5

    # NOTE: Tensors are broadcasted in torch.allclose so
    # they might pass the test even if they have different shapes. For this
    # reason we also check the shapes.
    assert x_hat.shape == x.shape
    assert torch.allclose(x, x_hat, rtol=tol, atol=tol)

    # 2 decomposition
    cA1, cD1 = model.dwt(x)
    cA2, cD2 = model.dwt(cA1)

    x_hat = model.iwt((cA2, cD2, cD1))
    assert torch.allclose(x, x_hat, rtol=tol, atol=tol)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("spatial_size", [31, 32, 37, 40, 65])
def test_drunet_inputs(dim, spatial_size, device):
    f = dinv.models.DRUNet(
        in_channels=1,
        out_channels=1,
        nc=(4, 4, 4, 4),
        nb=2,
        dim=dim,
        device=device,
        pretrained=None,
    ).eval()

    imsize = [1, *(spatial_size for _ in range(dim))]
    torch.manual_seed(0)
    sigma = 0.2
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
    x = torch.ones(imsize, device=device).unsqueeze(0)
    y = physics(x)

    # Case 1: sigma is a float
    if dim == 3 and (spatial_size == 65):
        with pytest.raises(NotImplementedError) as exc_info:
            x_hat = f(y, sigma)
        assert (
            str(exc_info.value)
            == "test_onesplit is not implemented yet for 3D. Please pass images with spatial shape smaller than 64, or multiple of 8 and larger than 31 to DRUNet."
        )
        return
    x_hat = f(y, sigma)
    assert x_hat.shape == x.shape

    # Case 2: sigma is a torch tensor with batch dimension
    batch_size = 3
    x = torch.ones((batch_size, *imsize), device=device)
    y = physics(x)
    sigma_tensor = torch.tensor([sigma] * batch_size).to(device)
    x_hat = f(y, sigma_tensor)
    assert x_hat.shape == x.shape

    # Case 3: sigma is a torch tensor with shape (batch, 1, *x.shape[2:])
    x = torch.ones((batch_size, *imsize), device=device)
    sigma_tensor = torch.full((batch_size, 1, *imsize[1:]), sigma, device=device)
    y = physics(x)
    x_hat = f(y, sigma_tensor)
    assert x_hat.shape == x.shape

    # Case 4: sigma is a tensor with no dimension
    sigma_tensor = torch.tensor(sigma).to(device)
    x_hat = f(y, sigma_tensor)
    assert x_hat.shape == x.shape

    # Case 5: sigma is a nn.Parameter with no dimension
    sigma_param = torch.nn.Parameter(
        torch.tensor(sigma, requires_grad=True, device=device)
    )
    x_hat = f(y, sigma_param)
    assert x_hat.shape == x.shape

    loss = x_hat.pow(2).mean()
    loss.backward()
    assert sigma_param.grad is not None


@pytest.mark.parametrize(
    "drunet_args",
    [
        {"act_mode": "L", "downsample_mode": "avgpool", "upsample_mode": "upconv"},
        {
            "act_mode": "E",
            "downsample_mode": "maxpool",
            "upsample_mode": "pixelshuffle",
        },
        {"act_mode": "s"},
    ],
)
def test_drunet_options(drunet_args, device):
    args = {"pretrained": None, "nc": (4, 4, 4, 4), "nb": 2, "device": device, "dim": 2}
    args.update(drunet_args)
    drunet_2d = dinv.models.DRUNet(**args)
    out = drunet_2d(torch.randn([1, 3, 64, 64], device=device), 0.1)
    assert out.shape == (1, 3, 64, 64)
    args["dim"] = 3
    if args.get("upsample_mode", None) == "pixelshuffle":
        args.pop("upsample_mode")
    drunet_3d = dinv.models.DRUNet(**args)
    out = drunet_3d(torch.randn([1, 3, 64, 64, 64], device=device), 0.1)
    assert out.shape == (1, 3, 64, 64, 64)


def test_diffunetmodel(imsize, device):
    # This model is a bit different from others as not strictly a denoiser as such.
    # The Ho et al. diffusion model only works for color, square image with powers of two in w, h.
    # Smallest size accepted so far is (3, 32, 32), but probably not meaningful at that size since trained at 256x256.

    from deepinv.models import DiffUNet

    model = DiffUNet(in_channels=1, out_channels=1, use_fp16=True, pretrained=None).to(
        device
    )

    torch.manual_seed(0)
    y = torch.ones((1, 32, 32), device=device).unsqueeze(0)

    timestep = torch.tensor([1]).to(
        device
    )  # We pick a random timestep, goal is to check that model inference is ok.
    x_hat = model(y, timestep, type_t="timestep")
    x_hat = x_hat[:, :1, ...]

    assert x_hat.shape == y.shape

    # Now we check that the denoise_forward method works
    x_hat = model(y, timestep, type_t="noise_level")
    assert x_hat.shape == y.shape

    # Check forward patch
    x_hat = model.patch_forward(y, timestep, type_t="timestep", patch_size=16)
    assert x_hat.shape == y.shape
    x_hat = model.patch_forward(y, timestep, type_t="noise_level", patch_size=16)

    with pytest.raises(Exception):
        # The following should raise an exception because type_t is not in ['noise_level', 'timestep'].
        x_hat = model(y, timestep, type_t="wrong_type")


@pytest.mark.parametrize("image_volume_shape", [[1, 37, 31], [1, 16, 16, 16]])
def test_PDNet(image_volume_shape, device):
    # Tests the PDNet algorithm - this is an unfolded algorithm so it is tested on its own here.
    from deepinv.optim.optim_iterators import CPIteration, fStep, gStep
    from deepinv.optim import Prior, DataFidelity
    from deepinv.models import PDNet_PrimalBlock, PDNet_DualBlock
    from deepinv.unfolded import unfolded_builder

    sigma = 0.2
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
    x = torch.ones(image_volume_shape, device=device).unsqueeze(0)
    y = physics(x)

    class PDNetIteration(CPIteration):
        r"""Single iteration of learned primal dual.
        We only redefine the fStep and gStep classes.
        The forward method is inherited from the CPIteration class.
        """

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.g_step = gStepPDNet(**kwargs)
            self.f_step = fStepPDNet(**kwargs)

    class fStepPDNet(fStep):
        r"""
        Dual update of the PDNet algorithm.
        We write it as a proximal operator of the data fidelity term.
        This proximal mapping is to be replaced by a trainable model.
        """

        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def forward(self, x, w, cur_data_fidelity, y, *args):
            r"""
            :param torch.Tensor x: Current first variable :math:`u`.
            :param torch.Tensor w: Current second variable :math:`A z`.
            :param deepinv.optim.data_fidelity cur_data_fidelity: Instance of the DataFidelity class defining the current data fidelity term.
            :param torch.Tensor y: Input data.
            """
            return cur_data_fidelity.prox(x, w, y)

    class gStepPDNet(gStep):
        r"""
        Primal update of the PDNet algorithm.
        We write it as a proximal operator of the prior term.
        This proximal mapping is to be replaced by a trainable model.
        """

        def __init__(self, **kwargs):
            super().__init__(**kwargs)

        def forward(self, x, w, cur_prior, *args):
            r"""
            :param torch.Tensor x: Current first variable :math:`x`.
            :param torch.Tensor w: Current second variable :math:`A^\top u`.
            :param deepinv.optim.prior cur_prior: Instance of the Prior class defining the current prior.
            """
            return cur_prior.prox(x, w)

    class PDNetPrior(Prior):
        def __init__(self, model, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model = model

        def prox(self, x, w):
            return self.model(x, w[:, 0:1])

    class PDNetDataFid(DataFidelity):
        def __init__(self, model, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model = model

        def prox(self, x, w, y):
            return self.model(x, w[:, 1:2], y)

    # Unrolled optimization algorithm parameters

    dim = len(image_volume_shape) - 1

    max_iter = 5  # number of unfolded layers

    # Set up the data fidelity term. Each layer has its own data fidelity module.
    data_fidelity = [
        PDNetDataFid(model=PDNet_DualBlock(depth=2, nf=16, dim=dim).to(device))
        for i in range(max_iter)
    ]

    # Set up the trainable prior. Each layer has its own prior module.
    prior = [
        PDNetPrior(model=PDNet_PrimalBlock(depth=2, nf=16, dim=dim).to(device))
        for i in range(max_iter)
    ]

    n_primal = 5  # extend the primal space
    n_dual = 5  # extend the dual space

    def custom_init(y, physics):
        x0 = physics.A_dagger(y).repeat(1, n_primal, *tuple(1 for i in range(dim)))
        u0 = torch.zeros_like(y).repeat(1, n_dual, *tuple(1 for i in range(dim)))
        return {"est": (x0, x0, u0)}

    def custom_output(X):
        return X["est"][0][:, 1].unsqueeze(1)

    # Define the unfolded trainable model.
    model = unfolded_builder(
        iteration=PDNetIteration(),
        params_algo={"K": physics.A, "K_adjoint": physics.A_adjoint, "beta": 1.0},
        data_fidelity=data_fidelity,
        prior=prior,
        max_iter=max_iter,
        custom_init=custom_init,
        get_output=custom_output,
    )

    x_hat = model(y, physics)

    assert x_hat.shape == x.shape


@pytest.mark.parametrize("dims", [2, 3])
def test_icnn(dims, device, rng):
    from deepinv.models import ICNN

    num_filters = 64 if dims == 2 else 4
    num_layers = 10 if dims == 2 else 3
    model = ICNN(
        num_filters=num_filters,
        num_layers=num_layers,
        in_channels=3,
        device=device,
        dim=dims,
    )
    physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(0.1, rng=rng))
    x = torch.ones((1, 3, *tuple(128 for i in range(dims))), device=device)
    y = physics(x)
    potential = model(y)
    grad = model.grad(y)
    assert grad.shape == x.shape


@pytest.mark.parametrize(
    "shape", [(1, 1, 64, 64), (2, 1, 17, 23), (1, 1, 65, 81), (1, 1, 1, 1)]
)
def test_lpn(shape, device):
    model = dinv.models.LPN(pretrained=None, device=device)
    x = torch.rand(shape, device=device)
    original = x.clone()
    with torch.no_grad():
        output = model(x)
        torch.testing.assert_close(model(x, torch.tensor(0.1, device=device)), output)
    assert output.shape == x.shape
    assert not output.requires_grad and not x.requires_grad
    torch.testing.assert_close(x, original)


@pytest.mark.parametrize("pretrained", ["bsd", "ct"])
@pytest.mark.parametrize(
    "settings",
    [
        {"in_channels": 3},
        {"hidden_channels": 32},
        {"beta": 50.0},
        {"alpha": 1e-4},
        {"beta": -1},
    ],
)
def test_lpn_pretrained_parameters(pretrained, settings):
    state = dinv.models.LPN(pretrained=None).state_dict()
    with patch(
        "deepinv.models.lpn.load_state_dict_from_url", return_value=state
    ) as download:
        with pytest.warns(UserWarning, match="overrides architecture parameters"):
            model = dinv.models.LPN(pretrained=pretrained, stride=16, **settings)
        download.assert_called_once()
    assert model.in_channels == 1
    assert model.lin[0].out_channels == 256
    assert model.act.beta == 100.0
    assert model.alpha == 1e-6
    assert model.stride == 16
    assert model.lin[0].weight.device == torch.device("cpu")


def test_lpn_custom_parameters(device, tmp_path):
    settings = dict(in_channels=3, hidden_channels=8, beta=20.0, alpha=1e-4)
    model = dinv.models.LPN(3, 8, 20.0, 1e-4, pretrained=None, device=device)
    x = torch.rand(2, 3, 17, 23, device=device, requires_grad=True)
    expected = torch.autograd.grad(model.convex_potential(x).sum(), x)[0]
    with torch.no_grad():
        output = model(x)
        torch.testing.assert_close(output, expected)
        model.alpha *= 2
        torch.testing.assert_close(
            model(x) - output, settings["alpha"] * (2 * x - 1), atol=1e-7, rtol=1e-3
        )
        model.alpha = settings["alpha"]
    assert model.act.beta == settings["beta"]
    checkpoint = tmp_path / "lpn.pt"
    torch.save(model.state_dict(), checkpoint)
    restored = dinv.models.LPN(pretrained=checkpoint, device=device, **settings)
    with torch.no_grad():
        torch.testing.assert_close(restored(x), output)


@pytest.mark.parametrize(
    "settings", [{"beta": 0}, {"beta": -1}, {"alpha": 0}, {"alpha": -1}]
)
def test_lpn_invalid_parameters(settings):
    with pytest.raises(ValueError, match="must be positive"):
        dinv.models.LPN(pretrained=None, **settings)


def test_lpn_potential(device):
    model = dinv.models.LPN(pretrained=None, device=device)
    x = torch.rand(1, 1, 9, 13, device=device, requires_grad=True)
    expected = torch.autograd.grad(model.convex_potential(x).sum(), x)[0]
    output = model(x)
    torch.testing.assert_close(output, expected)
    output.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for name, parameter in model.named_parameters()
        if name != "lin.7.bias"
    )
    with torch.no_grad():
        model.lin[1].weight.fill_(-1)
    model.zero_clip_weights()
    assert all((layer.weight >= 0).all() for layer in model.lin[1:])


@pytest.mark.parametrize("shape", [(1, 1, 64, 64), (2, 1, 65, 81), (1, 1, 1, 1)])
def test_lpn_prior(shape, device):
    model = dinv.models.LPN(pretrained=None, device=device).double()
    # A known convex potential gives an analytic oracle for the inverse solver,
    # coordinate normalization and whole-image overlap handling.
    with patch.object(
        model, "_scalar", side_effect=lambda x: x.square().flatten(1).sum(1) / 4
    ):
        x = torch.rand(shape, device=device, dtype=torch.float64)
        with torch.no_grad():
            torch.testing.assert_close(model(x), x / 2 + 0.25)
            values = model.prior(x, max_iter=10, tol=1e-8)
        expected = (2 * x - 1).square().flatten(1).sum(1) / 8
        torch.testing.assert_close(values, expected)
        assert not values.requires_grad
        assert all(parameter.grad is None for parameter in model.parameters())
    with patch.object(
        model, "_scalar", side_effect=lambda x: x.pow(4).flatten(1).sum(1) / 4
    ):
        with pytest.warns(UserWarning, match="inversion did not reach"):
            model.prior(torch.full_like(x, 0.75), max_iter=1, tol=1e-12)


@pytest.mark.parametrize("pretrained", ["bsd", "ct"])
def test_lpn_perf(pretrained, device, load_example_image):
    model = dinv.models.LPN(pretrained=pretrained, device=device)
    x = load_example_image(
        "butterfly.png", img_size=64, grayscale=True, resize_mode="resize"
    ).to(device)
    rng = torch.Generator(device=device).manual_seed(123)
    noisy = x + 0.1 * torch.randn(x.shape, generator=rng, device=device)
    with torch.no_grad():
        output = model(noisy)
    psnr = PSNR(max_pixel=1)
    assert torch.all(psnr(output, x) > psnr(noisy, x) + 1)


@pytest.mark.parametrize("model_kind", ["DIP", "Poisson2Sparse"])
def test_dip_like(model_kind, imsize, device):
    torch.manual_seed(0)
    if model_kind == "DIP":
        physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(0.2))
        channels = 64
        f = dinv.models.DeepImagePrior(
            generator=dinv.models.ConvDecoder(
                img_size=imsize, layers=3, channels=channels
            ).to(device),
            img_size=(channels, imsize[1], imsize[2]),
            iterations=30,
        )
    elif model_kind == "Poisson2Sparse":
        physics = dinv.physics.Denoising(
            dinv.physics.PoissonNoise(gain=0.05, normalize=True)
        )
        backbone = dinv.models.ConvLista(
            in_channels=imsize[0],
            out_channels=imsize[0],
            kernel_size=3,
            num_filters=512,
            num_iter=10,
            stride=2,
            threshold=0.01,
        )
        f = dinv.models.Poisson2Sparse(
            backbone=backbone,
            lr=1e-4,
            num_iter=100,
            weight_n2n=2.0,
            weight_l1_regularization=1e-5,
            verbose=True,
        ).to(device)
    x = torch.ones(imsize, device=device).unsqueeze(0)
    y = physics(x)
    mse_in = (y - x).pow(2).mean()
    x_net = f(y, physics)
    mse_out = (x_net - x).pow(2).mean()

    assert mse_out < mse_in


def test_time_agnostic_net():
    backbone_net = dinv.models.UNet(scales=2)
    net = dinv.models.TimeAgnosticNet(backbone_net)
    y = torch.rand(1, 1, 2, 4, 4)  # B,C,T,H,W
    x_net = net(y, None)
    assert x_net.shape == y.shape


@pytest.mark.parametrize("varnet_type", ("varnet", "e2e-varnet", "modl"))
def test_varnet(varnet_type, device):
    torch.manual_seed(0)  # set seed for reproducibility

    def dummy_dataset(imsize):
        return DummyCircles(samples=1, imsize=imsize)

    x = dummy_dataset((2, 8, 8))[0]["x"].unsqueeze(0).to(device)
    physics = dinv.physics.MRI(
        mask=dinv.physics.generator.GaussianMaskGenerator(
            x.shape[1:], acceleration=2, device=device
        ).step()["mask"],
        device=device,
    )
    y = physics(x)

    class DummyMRIDataset(ImageDataset):
        def __init__(self):
            super().__init__(use_dict_output=True)

        def __getitem__(self, i):
            return {"x": x[0], "y": y[0]}

        def __len__(self):
            return 1

    denoiser = dinv.models.DnCNN(2, 2, 7, pretrained=None, device=device)
    if varnet_type == "modl":
        model = dinv.models.MoDL(denoiser=denoiser, num_iter=3).to(device)
    else:
        model = dinv.models.VarNet(
            num_cascades=3,
            mode=varnet_type,
            denoiser=denoiser,
        ).to(device)

    model = dinv.Trainer(
        model=model,
        physics=physics,
        optimizer=torch.optim.Adam(model.parameters()),
        train_dataloader=DataLoader(DummyMRIDataset()),
        epochs=50,
        save_path=None,
        plot_images=False,
        compare_no_learning=True,
        device=device,
        optimizer_step_multi_dataset=True,
    ).train()

    x_hat = model(y, physics)
    x_init = physics.A_adjoint(y)

    assert x_hat.shape == x_init.shape

    psnr = dinv.metric.PSNR()
    assert psnr(x_init, x) < psnr(x_hat, x)


@pytest.mark.parametrize("use_physics", [True, False])
@pytest.mark.parametrize("scale", [1e-5, 1e5])
def test_ram_scale(scale, device, use_physics):
    model = dinv.models.RAM(device=device)
    imsize = (1, 64, 64)

    batch_size = 2
    sigma = torch.ones(batch_size, device=device) * 0.1  # batch
    if use_physics:
        physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma))
    else:
        physics = dinv.physics.Blur(
            filter=dinv.physics.functional.gaussian_blur(),
            noise_model=dinv.physics.GaussianNoise(sigma),
            device=device,
        )

    # make batch with 2 elements to test batch processing
    x = (
        DummyCircles(imsize=imsize, samples=1)[0]["x"]
        .unsqueeze(0)
        .repeat(batch_size, 1, 1, 1)
        .to(device)
    )
    y = physics(x)

    if use_physics:
        x_hat1 = model(y, physics)
        # scale first element only
        sigma[0] = sigma[0] * scale
        y[0] = y[0] * scale
        physics.update(sigma=sigma)
        x_hat2 = model(y, physics)
        # rescale back the first element
        x_hat2[0] = x_hat2[0] / scale
    else:
        x_hat1 = model(y, sigma=sigma)
        # scale first element only
        sigma[0] = sigma[0] * scale
        y[0] = y[0] * scale
        x_hat2 = model(y, sigma=sigma)
        # rescale back the first element
        x_hat2[0] = x_hat2[0] / scale

    psnr = dinv.metric.PSNR()(x_hat1, x_hat2)
    assert torch.all(psnr > 30)  # they should be almost equal


LIST_IMAGE_WHSIZE = [(32, 37), (25, 129)]


@pytest.mark.parametrize("pretrained", [True, None])
@pytest.mark.parametrize("whsize", LIST_IMAGE_WHSIZE)
# @pytest.mark.parametrize("model_name", REST_MODEL_LIST)
@pytest.mark.parametrize("model_name", ["ram"])
@pytest.mark.parametrize("physics_name", LINEAR_OPERATORS + [None])
@pytest.mark.parametrize("channels", CHANNELS)
def test_restoration_models(
    device,
    pretrained,
    model_name,
    physics_name,
    channels,
    rng,
    whsize,
    load_example_image,
):

    if channels == 1 and physics_name in ["demosaicing", "MRI", "MultiCoilMRI"]:
        pytest.skip(f"Skipping {model_name} with {physics_name} for 1 channel input.")

    if channels == 2 and physics_name == "demosaicing":
        pytest.skip(f"Skipping {model_name} with {physics_name} for 2 channel input.")

    if channels == 3 and physics_name in ["MRI", "MultiCoilMRI"]:
        pytest.skip(f"Skipping {model_name} with {physics_name} for 3 channel input.")

    if model_name == "varnet" or model_name == "modl" or model_name == "pannet":
        pytest.skip(f"Skipping {model_name} with {physics_name}. TODO: fix.")

    if model_name != "ram" and physics_name is None:
        pytest.skip(f"Skipping {model_name} with {physics_name}.")

    model = choose_restoration_model(
        model_name, in_channels=channels, out_channels=channels, pretrained=pretrained
    ).to(device)
    torch.manual_seed(0)

    imsize = (channels, whsize[0], whsize[1])

    if physics_name is not None:
        physics, imsize, _, dtype = find_operator(physics_name, device, imsize=imsize)
    else:
        physics = None

    sigma = 0.02

    if physics is not None:
        # Recursively set the noise model sigma in the physics (and sub-physics)
        for p in physics.modules():
            if not isinstance(p, dinv.physics.Physics) or not hasattr(p, "noise_model"):
                continue

            if hasattr(p.noise_model, "sigma"):
                p.noise_model.sigma = torch.tensor(
                    [max(p.noise_model.sigma, sigma)], device=device, dtype=dtype
                )
            else:
                p.noise_model = dinv.physics.GaussianNoise(sigma)

    x = DummyCircles(imsize=imsize, samples=2)

    # make batch with > 1 element to test batch processing
    x = next(iter(DataLoader(x, batch_size=2)))["x"].to(device)

    if physics is not None:
        y = physics(x)
    else:
        y = torch.randn_like(x)

    if physics_name is not None:
        with torch.no_grad():
            x_hat = model(y, physics)
    else:
        if model_name == "ram":
            # ram model should output an error if no sigma and gain is provided
            with pytest.raises(ValueError):
                x_hat = model(y, physics)
            x_hat = model(y, sigma=sigma, gain=1.0)

    assert x_hat.shape == x.shape

    psnr_fn = PSNR(max_pixel=1)

    if (  # RAM performance test
        not (physics_name == "super_resolution_circular" and channels == 2)
        and model_name == "ram"
        and pretrained == True
        and physics is not None
    ):
        psnr_in = psnr_fn(physics.A_dagger(y), x)
        psnr_out = psnr_fn(x_hat, x)
        assert torch.all(psnr_out > psnr_in)
        if physics_name == LINEAR_OPERATORS[0]:
            butterfly = load_example_image("butterfly.png").to(device)
            _physics = dinv.physics.Downsampling(
                filter="bicubic",
                noise_model=dinv.physics.GaussianNoise(0.01),
                device=device,
            )
            with torch.no_grad():
                assert (
                    dinv.metric.PSNR()(model(_physics(butterfly), _physics), butterfly)
                    > 29.75
                )

    else:
        pytest.skip(f"Skipping PSNR test for {model_name} with {physics_name}.")

    if physics is not None and whsize == LIST_IMAGE_WHSIZE[0]:
        # Test backward pass
        l = dinv.loss.SupLoss()(x=x, x_net=model(y, physics))
        l.backward()
    else:
        pytest.skip(f"Skipping backward test for {physics_name} physics and {imsize}.")


def test_pannet():
    hrms_shape = (8, 16, 16)  # C,H,W

    physics = dinv.physics.Pansharpen(hrms_shape, factor=4)
    model = dinv.models.PanNet(hrms_shape=hrms_shape, scale_factor=4)

    x = torch.rand((1,) + hrms_shape)  # B,C,H,W
    y = physics(x)  # (MS, PAN)

    x_net = model(y, physics)

    assert x_net.shape == x.shape


@pytest.mark.parametrize("image_size", [32, 64])
@pytest.mark.parametrize("n_channels", [1, 3])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("precond", [True, False])
@pytest.mark.parametrize("use_fp16", [True, False])
def test_ncsnpp_net(device, image_size, n_channels, batch_size, precond, use_fp16):
    # Load the pretrained model
    model = dinv.models.NCSNpp(
        img_resolution=image_size,
        in_channels=n_channels,
        out_channels=n_channels,
        pretrained=None,
    )
    if precond:
        model = dinv.models.EDMPrecond(model, use_fp16=use_fp16).to(device)
    else:
        model = model.to(device)
    x = torch.rand(batch_size, n_channels, image_size, image_size, device=device)

    y = model(x, 0.01)
    # Check the output tensor shape
    assert y.shape == x.shape

    y = model(x, torch.tensor(0.01))
    # Check the output tensor shape
    assert y.shape == x.shape

    y = model(x, torch.tensor([0.01]))
    # Check the output tensor shape
    assert y.shape == x.shape


@pytest.mark.parametrize("n_channels", [3])
@pytest.mark.parametrize("spatials", [(37, 28), (32, 32, 32)])
def test_dsccp_net(device, n_channels, spatials):
    image_size = (n_channels, *spatials)
    d = len(spatials)

    depth = 20 if d == 2 else 3
    n_c_per_layer = 64 if d == 2 else 8

    model = dinv.models.DScCP(
        depth=depth,
        n_channels_per_layer=n_c_per_layer,
        pretrained="download" if d == 2 else None,
        dim=d,
    ).to(device)
    x = torch.rand(image_size, device=device).unsqueeze(0)

    y = model(x, 0.01)
    # Check the output tensor shape
    assert y.shape == x.shape

    y = model(x, torch.tensor(0.01))
    # Check the output tensor shape
    assert y.shape == x.shape

    # batch of sigma
    x = x.expand(4, *tuple(-1 for i in range(d + 1)))
    y = model(x, torch.linspace(0.01, 0.1, 4, device=device))
    assert y.shape == x.shape


def test_denoiser_perf(device, load_example_image):
    pytest.importorskip(
        "diffusers",
        reason="This test requires diffusers. It should be "
        "installed with `pip install diffusers`",
    )
    # Load 2 example images
    x1 = load_example_image(
        "butterfly.png",
        img_size=64,
        resize_mode="resize",
    ).to(device)

    x2 = load_example_image(
        "celeba_example.jpg",
        img_size=64,
        resize_mode="resize",
    ).to(device)

    x = torch.cat([x1, x2, x1], dim=0)
    # three different noise levels
    sigma = torch.tensor([0.05, 0.1, 0.2]).to(device)
    rng = torch.Generator(device=device).manual_seed(123)
    y = x + sigma.view(-1, 1, 1, 1) * torch.randn(x.shape, generator=rng, device=device)

    psnr_fn = PSNR(max_pixel=1)

    # Only test the trained denoisers and the corresponding expected performance
    learned_denoisers = [
        (dinv.models.DnCNN(pretrained="download").to(device), (0.1, 0.03, 0.001)),
        (dinv.models.DRUNet(pretrained="download").to(device), (7.0, 10.5, 11.0)),
        (dinv.models.GSDRUNet(pretrained="download").to(device), (6.5, 10.5, 10.5)),
        (dinv.models.SCUNet(pretrained="download").to(device), (3.5, 9.5, 8.5)),
        (dinv.models.SwinIR(pretrained="download").to(device), (7.5, 3.4, 1.0)),
        (dinv.models.PromptIR(pretrained="download").to(device), (6.0, 8.0, 8.0)),
        (dinv.models.DiffUNet(pretrained="download").to(device), (6.5, 10.5, 10.0)),
        (
            dinv.models.Restormer(
                in_channels=3, out_channels=3, pretrained="denoising"
            ).to(device),
            (7.0, 9.5, 10.0),
        ),
        (dinv.models.NCSNpp(pretrained="download").to(device), (7.0, 11.5, 10.5)),
        (dinv.models.ADMUNet(pretrained="download").to(device), (7.0, 11.5, 11.0)),
        (dinv.models.DScCP(pretrained="download").to(device), (4.5, 9.0, 3.0)),
        (
            dinv.models.FFDNet(
                n_conv_layers=12,
                nf=96,
                img_channels=3,
                norm=None,
                last_conv_bias=True,
                pretrained="download",
            ).to(device),
            (5.5, 10.0, 9.5),
        ),
        (
            dinv.models.DiffusersDenoiserWrapper(
                mode_id="google/ddpm-ema-celebahq-256"
            ).to(device),
            (2.5, 7, 7),
        ),
    ]

    for denoiser, expected_perf in learned_denoisers:
        kwargs = {}

        # It's a conditional denoiser
        if isinstance(denoiser, dinv.models.ADMUNet):
            class_labels = torch.eye(1000, device=device)[
                0 : x.size(0)
            ]  # Take random class labels
            kwargs["class_labels"] = class_labels
        with torch.no_grad():
            x_hat = denoiser(y, sigma, **kwargs)
        assert torch.all(
            psnr_fn(x_hat, x) >= psnr_fn(y, x) + torch.tensor(expected_perf).to(device)
        )

    # Classical denoisers
    classical_denoisers = [
        (dinv.models.BM3D(use_legacy=True).to(device), (2.7, 7.5, 6.5)),
        (dinv.models.BM3D(use_legacy=False).to(device), (2.7, 7.5, 6.5)),
        (dinv.models.MedianFilter(kernel_size=5), (-9, 4.25, 2.5)),
        (dinv.models.TVDenoiser(), (1.5, 6.0, 4.0)),
        (dinv.models.TGVDenoiser(), (1.75, 6, 5.0)),
        (
            dinv.models.WaveletDenoiser(non_linearity="hard", device=device),
            (0.05, 2.5, 2.5),
        ),
        (
            dinv.models.WaveletDictDenoiser(non_linearity="hard", device=device),
            (0.2, 4.0, 2.5),
        ),
        (
            dinv.models.EPLLDenoiser(pretrained="download", channels=3, device=device),
            (2.5, 6, 7.5),
        ),
    ]
    for denoiser, expected_perf in classical_denoisers:
        kwargs = {}

        # Some denoisers require specific sigma scaling
        if isinstance(denoiser, dinv.models.TVDenoiser):
            _sigma = sigma.clone() * torch.tensor([0.5, 1.0, 1.0]).to(device)
        elif isinstance(denoiser, dinv.models.TGVDenoiser):
            _sigma = sigma.clone() * torch.tensor([4.0, 5.0, 5.0]).to(device)
        elif isinstance(
            denoiser, (dinv.models.WaveletDenoiser, dinv.models.WaveletDictDenoiser)
        ):
            _sigma = sigma.clone() * torch.tensor([1.05, 2.0, 3.0]).to(device)
        else:
            _sigma = sigma
        with torch.no_grad():
            x_hat = denoiser(y, _sigma, **kwargs)
        assert torch.all(
            psnr_fn(x_hat, x) >= psnr_fn(y, x) + torch.tensor(expected_perf).to(device)
        )

    # Test denoisers on complex data
    x = x.to(torch.complex64)
    y = y.to(torch.complex64)
    denoiser = dinv.models.WaveletDenoiser(
        level=1,
        wvdim=2,
        is_complex=True,
    ).to(device)
    x_hat = denoiser(y)
    psnr_orig = dinv.metric.PSNR()(y, x).mean().item()
    psnr_denoised = dinv.metric.PSNR()(x_hat, x).mean().item()
    assert psnr_denoised > psnr_orig + 0.5, "Denoiser did not improve performance"


@pytest.mark.parametrize("mode", ["real_imag", "abs_angle"])
@pytest.mark.parametrize(
    "denoiser",
    ["drunet", "ram"],
)
def test_denoiser_perf_noise_map(device, mode, denoiser):
    denoiser = choose_denoiser(denoiser, imsize=(3, 64, 64)).to(device)
    # Save deterministic setting to restore it after the test
    prev_deterministic = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)

    # Load 2 example images
    x1 = dinv.utils.load_example(
        "butterfly.png",
        img_size=64,
        resize_mode="resize",
    ).to(device)

    x2 = dinv.utils.load_example(
        "celeba_example.jpg",
        img_size=64,
        resize_mode="resize",
    ).to(device)

    x = torch.cat([x1, x2, x1], dim=0)
    # three different noise levels
    sigma_values = torch.tensor([0.05, 0.1, 0.2]).to(device).view((3, 1, 1, 1))
    sigma_cst_map = torch.ones(x.shape, device=device)[:, 0].unsqueeze(1) * sigma_values
    # non uniform noise, gaussian amplitude along the width
    sigma_filter = 25
    gaussian_x = torch.ones(x.shape, device=device)[:, 0].unsqueeze(1) * torch.exp(
        -torch.arange(-x.shape[-1] // 2, x.shape[-1] // 2, device=device) ** 2
        / sigma_filter**2
    ).view((1, 1, 1, -1))

    rng = torch.Generator(device=device).manual_seed(123)
    sigma_map = sigma_cst_map * gaussian_x
    y = x + sigma_map * torch.randn(x.shape, generator=rng, device=device)

    psnr_fn = PSNR(max_pixel=1)

    # Only test the trained denoisers and the corresponding expected performance

    kwargs = {}

    with torch.no_grad():
        x_hat_map = denoiser(y, sigma=sigma_map, **kwargs)
        x_hat_cst_map = denoiser(y, sigma=sigma_cst_map, **kwargs)
        x_hat_values = denoiser(y, sigma=sigma_values, **kwargs)

    assert torch.all(
        psnr_fn(x_hat_map, x) >= psnr_fn(x_hat_cst_map, x)
    ), f"denoiser={type(denoiser).__name__} didn't perform better with a noise map : psnr_map={psnr_fn(x_hat_map, x).tolist()}, psnr_cst_map={psnr_fn(x_hat_cst_map, x).tolist()}"

    assert torch.all(
        x_hat_values == x_hat_cst_map
    ), f"denoiser={type(denoiser).__name__} don't behave the same way with noise level and map of constant noise. max diff : {torch.max(torch.abs(x_hat_values - x_hat_cst_map)).item()}"

    kwargs = {}
    # Test denoisers on complex data
    denoiser_cpx = dinv.models.ComplexDenoiserWrapper(denoiser=denoiser, mode=mode).to(
        device
    )
    x_cpx = x.to(torch.complex64)
    y_cpx = y.to(torch.complex64)
    with torch.no_grad():
        x_hat_map_cpx = denoiser_cpx(y_cpx, sigma=sigma_map)
        x_hat_cst_map_cpx = denoiser_cpx(y_cpx, sigma=sigma_cst_map)
    psnr_map = dinv.metric.PSNR()(x_hat_map_cpx, x_cpx).mean().item()
    psnr_cst_map = dinv.metric.PSNR()(x_hat_cst_map_cpx, x_cpx).mean().item()
    assert psnr_map > psnr_cst_map, (
        f"Mode={mode}, denoiser={type(denoiser).__name__}, "
        f"psnr_map={psnr_map:.2f}, psnr_no_map={psnr_cst_map:.2f}"
    )

    # Restore previous deterministic setting
    torch.use_deterministic_algorithms(prev_deterministic)


@pytest.mark.parametrize("return_metadata", [False, True])
def test_client_mocked(return_metadata):
    model = dinv.models.Client(
        endpoint="http://example.com",
        api_key="test_key",
        return_metadata=return_metadata,
    )

    y = torch.ones(1, 3, 16, 16)

    # First test just serialize/deserialize
    assert isinstance(dinv.models.Client.serialize(y), str)
    assert torch.allclose(
        dinv.models.Client.deserialize(dinv.models.Client.serialize(y)), y
    )

    # Test mocked API
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "output": {"file": dinv.models.Client.serialize(y), "metadata": {"time": 0.1}}
    }

    with patch("deepinv.models.client.requests.post", return_value=resp) as post:
        out = model(
            y, physics="denoising", mask=torch.tensor([1, 2]), sigma=0.3, another=[1, 2]
        )

        if return_metadata:
            x_hat, metadata = out
            assert metadata["time"] == 0.1
        else:
            x_hat = out

        assert torch.allclose(x_hat, y)

        # Verify request payload structure
        called_args, called_kwargs = post.call_args
        assert called_args[0] == "http://example.com"
        assert called_kwargs["headers"]["Authorization"] == f"Bearer test_key"

        sent_payload = json.loads(called_kwargs["data"])
        assert "input" in sent_payload
        assert "file" in sent_payload["input"]
        assert "metadata" in sent_payload["input"]
        assert sent_payload["input"]["metadata"]["physics"] == "denoising"

        input_file = sent_payload["input"]["file"]
        assert isinstance(input_file, str)
        assert torch.allclose(dinv.models.Client.deserialize(input_file), y)

        assert sent_payload["input"]["metadata"]["sigma"] == 0.3
        assert torch.allclose(
            dinv.models.Client.deserialize(sent_payload["input"]["metadata"]["mask"]),
            torch.tensor([1, 2]),
        )

        with pytest.raises(TypeError):
            _ = model(y, a={"a": 3})

        with pytest.raises(TypeError):
            _ = model(y, a=[{"a": 3}, 3])

        with pytest.raises(ValueError):
            model.train()

    resp.status_code = 404
    with patch("deepinv.models.client.requests.post", return_value=resp) as post:
        with pytest.raises(RuntimeError, match="404"):
            _ = model(y)

    resp.status_code = 200
    resp.json.return_value = {"output": {"xxx": 0.0}}
    with patch("deepinv.models.client.requests.post", return_value=resp) as post:
        with pytest.raises(ValueError, match="file"):
            _ = model(y)

    resp.json.return_value = {"other": {"xxx": 0.1}}
    with patch("deepinv.models.client.requests.post", return_value=resp) as post:
        with pytest.raises(ValueError, match="output"):
            _ = model(y)


# SwinIR has two parameters related to usampling, upscale which specifies the
# upsampling rate and upsampler which specifies how the upsampling is
# performed. In this test, we verify that a warning is raised when specifying
# an upsampling rate > 1 but not the upsampling method, or conversely when
# specifying an upsampling without specifying an upsampling rate > 1.
@pytest.mark.parametrize("upscale", [None, 1, 2])
@pytest.mark.parametrize("upsampler", [None, "pixelshuffle"])
def test_swinir_upsample_without_upsampler(upscale, upsampler):
    kwargs = {}

    if upscale is not None:
        kwargs["upscale"] = upscale

    if upsampler is not None:
        kwargs["upsampler"] = upsampler

    should_warn = (upscale is not None and upscale > 1 and upsampler is None) or (
        (upscale is None or upscale == 1) and upsampler is not None
    )

    ctx = (
        pytest.warns(
            UserWarning,
            match="upscale",
        )
        if should_warn
        else contextlib.nullcontext()
    )

    with ctx:
        _ = dinv.models.SwinIR(in_chans=3, upsample=1, pretrained=None, **kwargs)


@pytest.mark.parametrize("clip_output", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_diffuser_wrapper(batch_size, clip_output, device):
    pytest.importorskip(
        "diffusers",
        reason="This test requires diffusers. It should be "
        "installed with `pip install diffusers`",
    )
    pytest.importorskip(
        "transformers",
        reason="This test requires transformers. It should be "
        "installed with `pip install transformers`",
    )
    model = dinv.models.DiffusersDenoiserWrapper(
        mode_id="google/ddpm-cifar10-32", clip_output=clip_output, device=device
    )

    x = torch.randn(batch_size, 3, 32, 32, device=device)
    sigma = torch.tensor([0.01 * (i + 1) for i in range(batch_size)], device=device)
    with torch.no_grad():
        output = model(x, sigma.squeeze())

    assert output.shape == x.shape
    if clip_output:
        assert torch.all(output <= 1.0) and torch.all(output >= 0.0)


@pytest.mark.parametrize("mode", ["real_imag", "abs_angle"])
def test_complex_wrapper(mode, device, load_example_image):
    model = dinv.models.DRUNet(pretrained="download").to(device)
    complex_model = dinv.models.ComplexDenoiserWrapper(model, mode=mode).to(device)

    # Create complex input
    x = load_example_image(
        "butterfly.png",
        img_size=64,
        resize_mode="resize",
    ).to(device)

    x_complex = x + 1j * x
    sigma = torch.tensor(0.1, device=device)
    y = x_complex + sigma * torch.randn_like(x_complex)

    # Forward pass through complex wrapper
    with torch.no_grad():
        output = complex_model(y, sigma)

    # Check output shape
    assert output.shape == x_complex.shape
    assert torch.is_complex(output)
    psnr_fn = dinv.metric.PSNR()
    # Check that denoising improves PSNR
    assert psnr_fn(output, x_complex) > psnr_fn(y, x_complex) + 1.0


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("filters", [5, 6])
@pytest.mark.parametrize("blur_kernel_size", [33, 65])
def test_kernel_identification(channels, filters, blur_kernel_size, device):
    model = dinv.models.KernelIdentificationNetwork(
        filters=filters,
        blur_kernel_size=blur_kernel_size,
        pretrained=None,
    ).to(device)

    pix = 60
    b = 2
    y = torch.randn(b, channels, pix, pix, device=device)

    with torch.no_grad():
        params = model(y)

    assert params["filters"].shape == (
        b,
        1,
        filters,
        blur_kernel_size,
        blur_kernel_size,
    )
    assert params["multipliers"].shape == (b, 1, filters, pix, pix)


@pytest.mark.parametrize("model_name", ["DRUNet", "DnCNN", "DScCP"])
@pytest.mark.parametrize("n_channels", [1, 3])
@pytest.mark.parametrize("pretrained_2d_isotropic", [True, False])
def test_initialize_3d_from_2d(device, model_name, n_channels, pretrained_2d_isotropic):

    torch.manual_seed(0)
    if model_name == "DRUNet":
        model = dinv.models.DRUNet(
            in_channels=n_channels,
            out_channels=n_channels,
            pretrained="download_2d",
            pretrained_2d_isotropic=pretrained_2d_isotropic,
            dim="3d",
        )
        model_noinit = dinv.models.DRUNet(
            in_channels=n_channels,
            out_channels=n_channels,
            pretrained=None,
            dim="3d",
        )
    elif model_name == "DnCNN":
        model = dinv.models.DnCNN(
            in_channels=n_channels,
            out_channels=n_channels,
            pretrained="download_2d",
            pretrained_2d_isotropic=pretrained_2d_isotropic,
            dim="3d",
        )
        model_noinit = dinv.models.DnCNN(
            in_channels=n_channels,
            out_channels=n_channels,
            pretrained=None,
            dim="3d",
        )
    elif model_name == "DScCP":
        if n_channels != 3:
            pytest.skip("DScCP 3D pretrained model is only available for 3 channels.")
        model = dinv.models.DScCP(
            dim="3d",
            pretrained="download_2d",
            pretrained_2d_isotropic=pretrained_2d_isotropic,
        )
    model = model.eval().to(device)

    # Test output tensor shape
    image_size = (n_channels, 32, 32, 32)
    x = torch.rand(image_size, device=device)[None]
    with torch.no_grad():
        out = model(x, 0.01)
    assert (
        out.shape == x.shape
    ), f"Output shape {out.shape} does not match input shape {x.shape}"

    # Check that the initialized model performs better than the non-initialized one
    if model_name in ("DRUNet", "DnCNN") and n_channels == 1:
        volume_data = (
            dinv.utils.load_np_url(
                "https://huggingface.co/datasets/deepinv/images/resolve/main/brainweb_t1_ICBM_1mm_subject_0.npy?download=true"
            )
            .flip(0)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        x = volume_data / volume_data.max()

        # crop to smaller size for faster testing: [181,217,181] -> [32,64,64]
        x_crop = x[
            :, :, 100 - 16 : 100 + 16, 100 - 32 : 100 + 32, 100 - 32 : 100 + 32
        ].to(device)
        sigma = 0.1
        y = x_crop + sigma * torch.randn_like(x_crop)

        psnr_fn = dinv.metric.PSNR()
        improvement = 10 if model_name == "DRUNet" else 8

        model = model.eval().to(device)
        with torch.no_grad():
            y_denoised = model(y, sigma=sigma)

        model_noinit = model_noinit.eval().to(device)
        y_denoised_noinit = model_noinit(y, sigma=sigma)

        psnr_init = psnr_fn(y_denoised, x_crop).item()
        psnr_noinit = psnr_fn(y_denoised_noinit, x_crop).item()

        assert (
            psnr_init > psnr_noinit + improvement
        ), f"PSNR with init {psnr_init} not better than without init {psnr_noinit} + {improvement}"


@pytest.mark.parametrize("model_name", ["pca"])
@pytest.mark.parametrize("mode", ["image", "synthetic"])
@pytest.mark.parametrize("channels", [1, 2, 3])
@pytest.mark.parametrize("sigma", [0.1, 0.5, 0.01])
def test_gaussian_noise_estimators(
    model_name, mode, channels, sigma, device, rng, load_example_image
):
    if model_name == "pca":
        model = dinv.models.PatchCovarianceNoiseEstimator().to(device)
    elif model_name == "wavelets":
        model = dinv.models.WaveletNoiseEstimator().to(device)
    else:
        raise NotImplementedError()

    if model_name == "wavelets":
        pytest.importorskip(
            "ptwt",
            reason="This test requires pytorch_wavelets. It should be "
            "installed with `pip install "
            "git+https://github.com/fbcotter/pytorch_wavelets.git`",
        )

    if mode == "image":
        x = load_example_image("butterfly.png").to(device)
        x = x[:, :channels, :, :]
    else:
        x = torch.zeros((1, channels, 256, 256), device=device)

    y = x + sigma * torch.empty_like(x).normal_(generator=rng).to(device)

    sigma_est = model(y)

    if mode == "synthetic":
        assert (sigma_est - sigma).abs() / sigma < 5e-2  # 5 % error
    elif mode == "image":
        assert (
            sigma_est - sigma
        ) < sigma + 0.01  # error less than 2 * sigma + quantization std

    # Test batching is correct
    x = torch.cat([x, x, x])
    sigma = torch.tensor([sigma, sigma * 2, sigma * 3], device=device)
    y = x + sigma.view(-1, 1, 1, 1) * torch.empty_like(x).normal_(generator=rng).to(
        device
    )

    assert torch.allclose(
        model(y), torch.cat([model(_y.unsqueeze(0)) for _y in y]), rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("sigma", [0.0, 0.05])
@pytest.mark.parametrize("gain", [0.05, 0.5])
def test_anscombe_transform(sigma, gain, device, rng, load_example_image):
    x = torch.ones((1000, 1, 16, 16), device=device)
    physics = dinv.physics.Denoising(
        dinv.physics.PoissonGaussianNoise(sigma=sigma, gain=gain)
    )
    y = physics(x).clamp(0)
    z = dinv.models.generalized_anscombe_transform(y, sigma=sigma, gain=gain)

    # std(GAT(y)) \approx gain
    torch.testing.assert_close(
        z.std(), torch.tensor(gain, device=device), atol=0.05, rtol=0.05
    )

    # IGAT(GAT(y))\approx y
    y_inv = dinv.models.inverse_generalized_anscombe_transform(
        z, sigma=sigma, gain=gain
    )
    torch.testing.assert_close(y, y_inv, atol=0.1, rtol=0.1)

    x = load_example_image(
        "butterfly.png",
        img_size=64,
    ).to(device)
    y = physics(x)
    metric = dinv.metric.PSNR()
    denoiser = dinv.models.DRUNet(device=device)
    ans_denoiser = dinv.models.AnscombeDenoiser(denoiser)
    with torch.no_grad():
        x_base = denoiser(y, sigma=(sigma**2 + gain) ** (0.5))
        x_ans = ans_denoiser(y, sigma=sigma, gain=gain)
        psnr_ans = metric(x_ans, x)
        psnr_raw = metric(y, x)
        psnr_base = metric(x_base, x)
        assert torch.all(psnr_ans > psnr_raw)
        assert torch.all(psnr_ans > psnr_base)


@pytest.mark.parametrize("upscale_factor", [2, 4])
@pytest.mark.parametrize("n_channels", [1, 3])
@pytest.mark.parametrize(
    "model, option",
    [
        ("srresnet", {}),
        ("swinir", {"upsampler": "pixelshuffle"}),
        ("swinir", {"upsampler": "pixelshuffledirect"}),
        ("swinir", {"upsampler": "nearest+conv"}),
    ],
    ids=[
        "srresnet",
        "swinir-pixelshuffle",
        "swinir-pixelshuffledirect",
        "swinir-nearest+conv",
    ],
)
def test_super_resolution_nets(upscale_factor, n_channels, model, option):
    if model == "srresnet":
        kwargs = {
            "num_blocks": 2,
            "im_c": n_channels,
            "feats": 4,
            "upscale": upscale_factor,
            "final_kernel_size": 3,
        }
        model_cls = dinv.models.SRResNet
    elif model == "swinir":
        kwargs = {
            "upscale": upscale_factor,
            "in_chans": n_channels,
            "embed_dim": 6,
            "depths": (2, 2),
            "num_heads": (2, 2),
            "window_size": 4,
            "img_size": 8,
            "pretrained": None,
        } | option
        model_cls = dinv.models.SwinIR
    else:
        raise RuntimeError(f"Unknown super-resolution model {model}")
    super_resolver = model_cls(**kwargs)
    test_input = torch.ones([2, n_channels, 8, 8])
    model_output = super_resolver(
        test_input, physics=dinv.physics.Downsampling(filter=None)
    )
    assert tuple(model_output.shape) == (
        2,
        n_channels,
        8 * upscale_factor,
        8 * upscale_factor,
    )


def test_srresnet_inputs():
    with pytest.raises(ValueError) as exc_info:
        net = dinv.models.SRResNet(upscale=6)
    assert str(exc_info.value) == "upscale must be a power of two (e.g. 2, 4, 8), got 6"
    with pytest.raises(ValueError) as exc_info:
        net = dinv.models.SRResNet(final_kernel_size=4)
    assert str(exc_info.value) == "final_kernel_size must be odd, got 4"
    with pytest.raises(ValueError) as exc_info:
        net = dinv.models.SRResNet(norm="adaptive")
    assert (
        str(exc_info.value)
        == "norm must be one of (batch_norm, instance_norm, layer_norm, None), got adaptive"
    )
    # test no errors on any norm
    for norm in ("batch_norm", "layer_norm", "instance_norm", None):
        super_resolver = dinv.models.SRResNet(
            num_blocks=2,
            im_c=3,
            feats=4,
            upscale=2,
            norm=norm,
            final_kernel_size=3,
        )
        test_input = torch.ones([2, 3, 8, 8])
        model_output = super_resolver(
            test_input, physics=dinv.physics.Downsampling(filter=None)
        )
        assert tuple(model_output.shape) == (
            2,
            3,
            16,
            16,
        )


# ---------------------------------------------------------------------------
# WienerDeconvolution tests
# ---------------------------------------------------------------------------


def test_wiener_deconvolution(device):
    """Wiener deconvolution: shapes, priors, limits and buffer semantics.

    The image grids are deliberately non-square.  A square grid cannot detect a
    transposition of the spatial dimensions when the Laplacian power spectrum is
    built, since the result is then identical either way.
    """
    box = torch.ones(1, 1, 3, 3, device=device) / 9.0
    impulse = torch.zeros(1, 1, 3, 3, device=device)
    impulse[0, 0, 1, 1] = 1.0

    # A 3x3 box filter has spectral nulls exactly when a grid dimension is a
    # multiple of 3.  16 and 10 avoid that, because the pseudo-inverse-limit
    # section below needs an operator with no nulls.  The clamp section needs
    # the opposite and builds its own 12x9 operator.
    blur_h, blur_w = 16, 10
    blur = dinv.physics.BlurFFT(img_size=(1, blur_h, blur_w), filter=box, device=device)
    # Denoising expressed as a deconvolution: a unit-impulse filter gives A = I
    # together with a Fourier SVD basis, so the Laplacian prior and a
    # frequency-dependent tensor lambda_reg both work.
    dn_h, dn_w = 8, 12
    denoise = dinv.physics.BlurFFT(
        img_size=(1, dn_h, dn_w), filter=impulse, device=device
    )

    # --- Shape and device are preserved across priors, batches and channels ---
    # The Laplacian gamma is (1, 1, H, W // 2 + 1) and broadcasts against a mask
    # of (1, C, H, W // 2 + 1, 2), so a broadcast error would surface in the batch
    # and channel dimensions.  The Laplacian kernel takes its device from
    # physics.mask, while a tensor lambda_reg carries whichever device the
    # caller built it on, so the device fixture exercises both paths.
    batch, channels = 4, 3
    physics_3ch = dinv.physics.BlurFFT(
        img_size=(channels, blur_h, blur_w), filter=box, device=device
    )
    x = torch.randn(batch, channels, blur_h, blur_w, device=device)
    for prior in [None, "laplacian", "tensor"]:
        if prior == "tensor":
            model = dinv.models.WienerDeconvolution(
                lambda_reg=torch.full(
                    (1, 1, blur_h, blur_w // 2 + 1), 0.5, device=device
                )
            )
        else:
            model = dinv.models.WienerDeconvolution(lambda_reg=1.0, prior=prior)
        with torch.no_grad():
            x_hat = model(physics_3ch.A(x), physics_3ch)
        assert x_hat.shape == x.shape, f"Shape not preserved with prior={prior}"
        assert x_hat.device.type == torch.device(device).type
        assert torch.isfinite(x_hat).all(), f"Non-finite output with prior={prior}"

    # --- Zero entries in a tensor lambda_reg are clamped, not divided by zero ---
    # The clamp changes the result only where a zero NSR coincides with a spectral
    # null of the operator: without it gamma is infinite, so prox_l2's 1 / gamma
    # term vanishes and the scaling reduces to |H(f)|^2.  This section therefore
    # builds its own 12x9 operator, whose dimensions are multiples of 3 and so
    # produce nulls, instead of reusing the 16x10 operator above.
    null_h, null_w = 12, 9
    physics_null = dinv.physics.BlurFFT(
        img_size=(1, null_h, null_w), filter=box, device=device
    )
    assert (
        physics_null.mask[..., 0].abs() == 0
    ).any(), "Fixture has no spectral null, so the clamp would not be exercised"

    lambda_tensor = torch.zeros(1, 1, null_h, null_w // 2 + 1, device=device)
    lambda_tensor[..., 0] = 0.5  # mix of zero and non-zero entries
    model = dinv.models.WienerDeconvolution(lambda_reg=lambda_tensor)
    x_null = torch.randn(1, 1, null_h, null_w, device=device)
    with torch.no_grad():
        x_hat = model(physics_null.A(x_null), physics_null)
    assert torch.isfinite(
        x_hat
    ).all(), "Zero entries in a tensor lambda_reg produced non-finite output"

    # --- A frequency-dependent NSR attenuates high frequencies more than low ---
    # This is the Wiener smoothing behaviour requested in issue #897 ("Wiener
    # filtering from pre-computed PSDs"), which Denoising physics cannot express.
    # A low NSR marks a frequency where the measurement is reliable; a high NSR
    # marks a frequency dominated by noise.
    nsr = torch.full((1, 1, dn_h, dn_w // 2 + 1), 0.01, device=device)
    nsr[..., dn_w // 4 :] = 100.0
    model = dinv.models.WienerDeconvolution(lambda_reg=nsr)
    y = torch.randn(1, 1, dn_h, dn_w, device=device)
    with torch.no_grad():
        x_hat = model(y, denoise)

    # With A = I the filter is Y(f) / (1 + lambda(f)), so compare spectra.
    Y = torch.fft.rfft2(y, norm="ortho")
    X = torch.fft.rfft2(x_hat, norm="ortho")
    cut = dn_w // 4
    kept = (X[..., :cut].abs() / Y[..., :cut].abs().clamp(min=1e-12)).mean()
    killed = (X[..., cut:].abs() / Y[..., cut:].abs().clamp(min=1e-12)).mean()
    assert kept > 0.9, f"Low frequencies should be preserved, got {kept:.4f}"
    assert killed < 0.1, f"High frequencies should be suppressed, got {killed:.4f}"

    # --- prior applies to a scalar or 0-dim lambda_reg, and is ignored above rank 0 ---
    # The rank test is on dimension, not type: a 0-dim tensor holds a single
    # value, so it must behave exactly like the equivalent float, including how
    # prior is applied.  A tensor of rank >= 1 is the frequency-dependent NSR
    # and supplies lambda(f) itself, leaving prior nothing to set.
    x = torch.randn(1, 1, blur_h, blur_w, device=device)
    y = blur.A(x)
    lambda_tensor = torch.ones(1, 1, blur_h, blur_w // 2 + 1, device=device) / 3.0
    for prior in [None, "laplacian"]:
        # Rank 0: same result as the equivalent float.
        with torch.no_grad():
            x_float = dinv.models.WienerDeconvolution(lambda_reg=0.5, prior=prior)(
                y, blur
            )
            x_tensor = dinv.models.WienerDeconvolution(
                lambda_reg=torch.tensor(0.5, device=device), prior=prior
            )(y, blur)
        assert torch.allclose(x_float, x_tensor, atol=1e-6), (
            f"0-dim tensor lambda_reg differs from the equivalent float: max diff = "
            f"{(x_float - x_tensor).abs().max()}"
        )

        # Rank 0, value zero: short-circuits to the pseudo-inverse, as the float does.
        with torch.no_grad():
            x_zero = dinv.models.WienerDeconvolution(
                lambda_reg=torch.tensor(0.0, device=device), prior=prior
            )(y, blur)
        assert torch.equal(
            x_zero, blur.A_dagger(y)
        ), "lambda_reg=tensor(0.0) should delegate exactly to the pseudo-inverse"

        # Rank 1 and above: prior has no effect.
        with torch.no_grad():
            x_with_prior = dinv.models.WienerDeconvolution(
                lambda_reg=lambda_tensor, prior=prior
            )(y, blur)
            x_without_prior = dinv.models.WienerDeconvolution(
                lambda_reg=lambda_tensor, prior=None
            )(y, blur)
        assert torch.allclose(x_with_prior, x_without_prior, atol=1e-7), (
            f"Prior should be ignored when lambda_reg is a tensor, but outputs "
            f"differ: max diff = {(x_with_prior - x_without_prior).abs().max()}"
        )

    # --- With a unit-impulse filter and a flat lambda_reg, x_hat = y / (1 + lambda) ---
    lambda_val = 0.2
    model = dinv.models.WienerDeconvolution(lambda_reg=lambda_val, prior=None)
    y_dn = torch.randn(2, 1, dn_h, dn_w, device=device)
    with torch.no_grad():
        x_hat = model(y_dn, denoise)
    # prox_l2(z=0, y, gamma) with A = I, so |H(f)| = 1 at every frequency:
    #   scaling = |H|^2 + 1/gamma = 1 + lambda
    #   x = V(F(y) / (1 + lambda)) = y / (1 + lambda), since F is unitary and
    #   the scaling is constant, so it commutes with the inverse transform.
    expected = y_dn / (1.0 + lambda_val)
    assert torch.allclose(
        x_hat, expected, atol=1e-6
    ), f"Analytical solution mismatch: max diff = {(x_hat - expected).abs().max()}"

    # --- lambda_reg -> 0 approaches A_dagger; lambda_reg == 0 returns it exactly ---
    with torch.no_grad():
        x_pinv = blur.A_dagger(y)
        x_small = dinv.models.WienerDeconvolution(lambda_reg=1e-8, prior=None)(y, blur)
        x_zero = dinv.models.WienerDeconvolution(lambda_reg=0.0, prior="laplacian")(
            y, blur
        )
    assert torch.allclose(
        x_small, x_pinv, atol=1e-3
    ), f"Small-lambda convergence failed: max diff = {(x_small - x_pinv).abs().max()}"
    assert torch.equal(
        x_zero, x_pinv
    ), "lambda_reg=0 should delegate exactly to the pseudo-inverse"

    # --- A tensor lambda_reg is a non-persistent buffer; a scalar stays a float ---
    # lambda_reg is built on the CPU on purpose, without device=, so that .to()
    # below has something to move.  Passing device= here would make the first
    # assertion vacuous.
    tensor_model = dinv.models.WienerDeconvolution(
        lambda_reg=torch.full((1, 1, blur_h, blur_w // 2 + 1), 0.1)
    ).to(device)
    assert tensor_model.lambda_reg.device.type == torch.device(device).type
    # Non-persistent: the model has no trainable state to checkpoint.
    assert "lambda_reg" not in tensor_model.state_dict()

    scalar_model = dinv.models.WienerDeconvolution(lambda_reg=0.5).to(device)
    assert scalar_model.lambda_reg == 0.5
    assert not isinstance(scalar_model.lambda_reg, torch.Tensor)


@pytest.mark.parametrize(
    "model_name",
    [
        f"{arch}_{accel}"
        for arch in (
            "jointicnet",
            "recurrentvarnet",
            "varnet",
            "conjgradnet",
            "iterdualnet",
            "kikinet",
            "lpdnet",
            "unet",
            "xpdnet",
        )
        for accel in ("5x", "10x")
    ]
    + [
        "multidomainnet",
        "vsharp_brain",
        "vsharp_cardiac",
        "vsharp_knee",
        "vsharp_prostate",
    ],
)
def test_direct_model(model_name, device):
    """Check each pretrained DIRECT model reconstructs multicoil k-space."""
    pytest.importorskip(
        "direct",
        reason="This test requires DIRECT. It should be installed with "
        "`pip install deepinv[direct]` (requires Python >=3.12).",
    )
    torch.manual_seed(0)
    img_size = (64, 64)

    x = dinv.utils.phantoms.generate_shepp_logan(img_size[0]).to(device)
    x = x / x.max()
    x = torch.cat([x[None, None], torch.zeros_like(x)[None, None]], dim=1)

    coil_maps = torch.ones(1, 2, *img_size, dtype=torch.complex64, device=device)
    coil_maps /= coil_maps.abs().pow(2).sum(1, keepdim=True).sqrt()
    physics = dinv.physics.MultiCoilMRI(
        img_size=img_size, coil_maps=coil_maps, device=device
    )
    y = physics(x)

    mock = bool(os.environ.get("DEEPINV_MOCK_TESTS", False))
    weights = (
        patch(
            "deepinv.models.direct_mri.load_state_dict_from_url",
            return_value={"model": {}},
        )
        if mock
        else contextlib.nullcontext()
    )
    with weights:
        model = dinv.models.DIRECTModel(model_name, pretrained=True, device=device)

    # Mock test just shape
    x_hat = model(y, physics)
    assert x_hat.shape == (1, 2, *img_size)

    if not mock:
        # Real test with downloaded models
        psnr = dinv.metric.PSNR(complex_abs=True, norm_inputs="min_max")(x_hat, x)
        assert psnr.mean().item() > 10
