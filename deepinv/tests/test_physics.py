from __future__ import annotations
import os
import shutil
import copy
import math
from math import sqrt
import pytest
import warnings
import torch

import numpy as np
from deepinv.physics.forward import adjoint_function
import deepinv as dinv
from deepinv.optim.data_fidelity import L2
from deepinv.physics.mri import (
    MRI,
    DynamicMRI,
    MultiCoilMRI,
    DynamicMultiCoilMRI,
    SequentialMultiCoilMRI,
)
from deepinv.physics.phase_retrieval import build_probe
from deepinv.physics.nufft import NonCartesianMRI
from deepinv.utils.mixins import MRIMixin
from deepinv.utils import TensorList
from deepinv.transform.rotate import Rotate
from deepinv.transform.shift import Shift

# Linear forward operators to test (make sure they appear in find_operator as well)
# We do not include operators for which padding is involved, they are tested separately
OPERATORS = [
    "CS",
    "inpainting",
    "inpainting_clone",
    "demosaicing",
    "denoising",
    "colorize",
    "fftdeblur",
    "singlepixel",
    "deblur_valid",
    "deblur_circular",
    "deblur_reflect",
    "pet_2d",
    "pet_2d_tof",
    "pet_3d",
    "pet_3d_tof",
    "deblur_replicate",
    "deblur_constant",
    "composition",
    "composition2",
    "space_deblur_valid",
    "space_deblur_circular",
    "space_deblur_reflect",
    "space_deblur_replicate",
    "space_deblur_constant",
    "space_deblur_maskafter_valid",
    "space_deblur_maskafter_circular",
    "tiled_space_deblur_valid",
    "tiled_space_deblur_maskfirst_valid",
    "hyperspectral_unmixing",
    "3Ddeblur_valid",
    "3Ddeblur_circular",
    "super_resolution_valid",
    "super_resolution_circular",
    "super_resolution_reflect",
    "super_resolution_replicate",
    "super_resolution_constant",
    "down_resolution_circular",
    "down_resolution_reflect",
    "down_resolution_replicate",
    "down_resolution_constant",
    "aliased_super_resolution",
    "super_resolution_matlab",
    "fast_singlepixel",
    "fast_singlepixel_cake_cutting",
    "fast_singlepixel_zig_zag",
    "fast_singlepixel_xy",
    "MRI",
    "DynamicMRI",
    "DynamicMultiCoilMRI",
    "3DDynamicMultiCoilMRI",
    "SequentialMultiCoilMRI",
    "DynamicMultiCoilMRIShift",
    "SequentialMultiCoilMRIShift",
    "MultiCoilMRI",
    "MultiCoilMRIBirdcage",
    "NonCartesianMRI",
    "3DMRI",
    "3DMultiCoilMRI",
    "aliased_pansharpen",
    "pansharpen_valid",
    "pansharpen_circular",
    "pansharpen_reflect",
    "pansharpen_replicate",
    "complex_compressed_sensing",
    "radio",
    "radio_weighted",
    "structured_random",
    "cassi-ss",
    "cassi-sd",
    "ptychography_linear",
    "2DParallelBeamCT",
    "2DFanBeamCT",
    "3DCryoET",
    "3DCryoET_deformed",
    "3DMissingWedge",
    "VirtualLinearPhysics",
    "ultrasound_planewave",
    "ultrasound_planewave_pulse",
    "ultrasound_zea",
    "angular_spectrum_propagation",
    "fresnel_propagation",
]

NONLINEAR_OPERATORS = [
    "haze",
    "lidar",
    "spatial_unwrapping_round",
    "spatial_unwrapping_floor",
    "scattering",
]

PHASE_RETRIEVAL_OPERATORS = [
    "random_phase_retrieval",
    "structured_random_phase_retrieval",
    "ptychography",
    "fresnel_phase_retrieval",
]

NOISES = [
    "Gaussian",
    "Poisson",
    "PoissonGaussian",
    "UniformGaussian",
    "Uniform",
    "Neighbor2Neighbor",
    "LogPoisson",
    "Gamma",
    "FisherTippett",
    "SaltPepper",
]


WRAPPERS = [
    None,
    "LinearPhysicsMultiScaler",
    "PhysicsCropper",
]


def find_operator(name, device, imsize=None, get_physics_param=False):
    r"""
    Chooses operator

    :param name: operator name
    :param device: (torch.device) cpu or cuda
    :return: (:class:`deepinv.physics.Physics`) forward operator.
    """
    img_size = (3, 16, 8) if imsize is None else imsize
    norm = 1
    dtype = torch.float
    padding = next(
        (
            p
            for p in ["valid", "circular", "reflect", "replicate", "constant"]
            if p in name
        ),
        None,
    )

    rng = torch.Generator(device).manual_seed(0)
    if name == "CS":
        m = 30
        p = dinv.physics.CompressedSensing(
            m=m, img_size=img_size, device=device, rng=rng
        )
        norm = (
            1 + np.sqrt(np.prod(img_size) / m)
        ) ** 2 - 0.75  # Marcenko-Pastur law, second term is a small n correction
        params = []
    elif name == "colorize":
        p = dinv.physics.Decolorize(device=device)
        norm = 0.4468
        params = ["srf"]
    elif name == "cassi-ss":
        img_size = (7, 37, 31) if imsize is None else imsize
        p = dinv.physics.CompressiveSpectralImaging(
            img_size, device=device, rng=rng, mode="ss"
        )
        norm = 1 / img_size[0]
        params = ["mask"]
    elif name == "cassi-sd":
        img_size = (7, 37, 31) if imsize is None else imsize
        p = dinv.physics.CompressiveSpectralImaging(
            img_size, device=device, rng=rng, mode="sd"
        )
        norm = 1 / img_size[0]
        params = ["mask"]
    elif name == "inpainting":
        p = dinv.physics.Inpainting(img_size=img_size, mask=0.5, device=device, rng=rng)
        params = ["mask"]
    elif name == "inpainting_clone":
        p = dinv.physics.Inpainting(img_size=img_size, mask=0.5, device=device, rng=rng)
        p = p.clone()
        params = ["mask"]
    elif name == "demosaicing":
        p = dinv.physics.Demosaicing(img_size=img_size, device=device)
        norm = 1.0
        params = []
    elif name == "MRI":
        img_size = (2, 17, 11) if imsize is None else imsize  # C,H,W
        p = MRI(img_size=img_size, device=device)
        params = ["mask"]
    elif name == "3DMRI":
        img_size = (
            (2, 5, 17, 11) if imsize is None else imsize
        )  # C,D,H,W where D is depth
        p = MRI(img_size=img_size, three_d=True, device=device)
        params = ["mask"]
    elif name == "DynamicMRI":
        img_size = (
            (2, 5, 17, 11) if imsize is None else imsize
        )  # C,T,H,W where T is time
        p = DynamicMRI(img_size=img_size, device=device)
        params = ["mask"]
    elif name in ("DynamicMultiCoilMRI", "DynamicMultiCoilMRIShift"):
        img_size = (
            (2, 3, 17, 11) if imsize is None else imsize
        )  # C,T,H,W where T is time
        n_coils = 7
        maps = torch.ones(
            (1, n_coils, img_size[-2], img_size[-1]),
            dtype=torch.complex64,
            device=device,
        ) / sqrt(n_coils)
        p = DynamicMultiCoilMRI(coil_maps=maps, img_size=img_size, device=device)
        if name == "DynamicMultiCoilMRIShift":
            p.transform = Shift()
            p.transform_params = {"x_shift": torch.tensor([[0, 3, -2]], device=device)}
        params = ["mask", "coil_maps"]
    elif name == "3DDynamicMultiCoilMRI":
        img_size = (
            (2, 3, 5, 17, 11) if imsize is None else imsize
        )  # C,T,D,H,W where T is time and D is depth
        n_coils = 7
        maps = torch.ones(
            (1, n_coils, img_size[-3], img_size[-2], img_size[-1]),
            dtype=torch.complex64,
            device=device,
        ) / sqrt(n_coils)
        p = DynamicMultiCoilMRI(
            coil_maps=maps,
            img_size=img_size,
            three_d=True,
            device=device,
        )
        params = ["mask", "coil_maps"]
    elif name in ("SequentialMultiCoilMRI", "SequentialMultiCoilMRIShift"):
        img_size = (2, 17, 11) if imsize is None else imsize  # C,H,W
        n_coils = 7
        maps = torch.ones(
            (1, n_coils, img_size[-2], img_size[-1]),
            dtype=torch.complex64,
            device=device,
        ) / sqrt(n_coils)
        mask = dinv.physics.generator.SequentialMaskGenerator(
            dinv.physics.generator.RandomMaskGenerator(
                img_size, acceleration=2, device=device
            ),
            T=3,
        ).step()["mask"]
        p = SequentialMultiCoilMRI(mask=mask, coil_maps=maps, device=device)
        if name == "SequentialMultiCoilMRIShift":
            p.transform = Shift()
            p.transform_params = {"y_shift": torch.tensor([[1, -4, 0]], device=device)}
        params = ["mask", "coil_maps"]
    elif name == "MultiCoilMRI":
        img_size = (2, 17, 11) if imsize is None else imsize  # C,H,W
        n_coils = 7
        maps = torch.ones(
            (1, n_coils, img_size[-2], img_size[-1]),
            dtype=torch.complex64,
            device=device,
        ) / sqrt(
            n_coils
        )  # B,N,H,W where N is coil dimension
        p = MultiCoilMRI(coil_maps=maps, img_size=img_size, device=device)
        params = ["mask", "coil_maps"]
    elif name == "MultiCoilMRIBirdcage":
        pytest.importorskip(
            "sigpy",
            reason="This test requires sigpy. It should be "
            "installed with `pip install "
            "sigpy`",
        )
        img_size = (2, 17, 11) if imsize is None else imsize  # C,H,W
        p = MultiCoilMRI(coil_maps=7, img_size=img_size, device=device)
        params = ["mask", "coil_maps"]
    elif name == "3DMultiCoilMRI":
        img_size = (
            (2, 5, 17, 11) if imsize is None else imsize
        )  # C,D,H,W where D is depth
        n_coils = 15
        maps = torch.ones(
            (1, n_coils, img_size[-3], img_size[-2], img_size[-1]),
            dtype=torch.complex64,
            device=device,
        ) / sqrt(
            n_coils
        )  # B,N,D,H,W where N is coils and D is depth
        p = MultiCoilMRI(coil_maps=maps, img_size=img_size, three_d=True, device=device)
        params = ["mask"]
    elif name == "pet_2d_tof":
        pytest.importorskip(
            "parallelproj",
            reason="This test requires parallelproj. It should be "
            "installed with `conda install -c conda-forge parallelproj`",
        )
        img_size = (1, 16, 16) if imsize is None else imsize  # C,H,W
        attenuation = torch.full(img_size, 0.01, device=device)
        import parallelproj

        tof_info = parallelproj.tof.TOFParameters(
            num_tofbins=5,
            tofbin_width=80.0,
            sigma_tof=10.0,
            num_sigmas=3.0,
        )
        p = dinv.physics.PET(
            img_size,
            normalize=True,
            device=device,
            attenuation=attenuation,
            tof_info=tof_info,
        )
        assert not torch.allclose(p.attenuation, torch.ones_like(p.attenuation))
        p.update(attenuation=torch.ones_like(p.attenuation))
        p.noise_model = dinv.physics.ZeroNoise()
        p.normalize = False  # stop auto-normalize to compute gradients wrt to attn
        params = ["background", "attenuation"]
    elif name == "pet_2d":
        pytest.importorskip(
            "parallelproj",
            reason="This test requires parallelproj. It should be "
            "installed with `conda install -c conda-forge parallelproj`",
        )
        img_size = (1, 16, 16) if imsize is None else imsize  # C,H,W
        attenuation = torch.full(img_size, 0.01, device=device)
        p = dinv.physics.PET(
            img_size,
            normalize=True,
            device=device,
            attenuation=attenuation,
        )
        assert not torch.allclose(p.attenuation, torch.ones_like(p.attenuation))
        p.update(attenuation=torch.ones_like(p.attenuation))
        p.noise_model = dinv.physics.ZeroNoise()
        p.normalize = False  # stop auto-normalize to compute gradients wrt to attn
        params = ["background", "attenuation"]
    elif name == "pet_3d_tof":
        pytest.importorskip(
            "parallelproj",
            reason="This test requires parallelproj. It should be "
            "installed with `conda install -c conda-forge parallelproj`",
        )
        import parallelproj
        from array_api_compat import torch as torch_namespace

        if device.type == "cpu":
            pytest.skip("DeepInv does not support 3D PET on CPU")
        img_size = (1, 4, 8, 6) if imsize is None else imsize  # C,D,H,W

        tof_info = parallelproj.tof.TOFParameters(
            num_tofbins=3,
            tofbin_width=80.0,
            sigma_tof=10.0,
            num_sigmas=3.0,
        )

        p = dinv.physics.PET(
            img_size,
            normalize=True,
            device=device,
            tof_info=tof_info,
            scanner=parallelproj.pet_scanners.DemoPETScannerGeometry(
                torch_namespace,
                device,
                num_sides=8,
                num_lor_endpoints_per_side=8,
                num_rings=4,
            ),
        )
        p.noise_model = dinv.physics.ZeroNoise()
        p.normalize = False  # stop auto-normalize to compute gradients wrt to attn
        params = ["attenuation", "background"]
    elif name == "pet_3d":
        pytest.importorskip(
            "parallelproj",
            reason="This test requires parallelproj. It should be "
            "installed with `conda install -c conda-forge parallelproj`",
        )
        import parallelproj
        from array_api_compat import torch as torch_namespace

        if device.type == "cpu":
            pytest.skip("DeepInv does not support 3D PET on CPU")
        img_size = (1, 4, 8, 6) if imsize is None else imsize  # C,D,H,W
        p = dinv.physics.PET(
            img_size,
            normalize=True,
            device=device,
            scanner=parallelproj.pet_scanners.DemoPETScannerGeometry(
                torch_namespace,
                device,
                num_sides=8,
                num_lor_endpoints_per_side=8,
                num_rings=4,
            ),
        )
        p.noise_model = dinv.physics.ZeroNoise()
        p.normalize = False  # stop auto-normalize to compute gradients wrt to attn
        params = ["attenuation", "background"]
    elif name == "2DParallelBeamCT":
        img_size = (1, 16, 16) if imsize is None else imsize  # C,H,W
        p = dinv.physics.Tomography(
            img_width=img_size[-1], angles=img_size[-1], fan_beam=False, device=device
        )

        params = []
    elif name == "2DFanBeamCT":
        img_size = (1, 16, 16) if imsize is None else imsize  # C,H,W
        p = dinv.physics.Tomography(
            img_width=img_size[-1],
            angles=img_size[-1],
            fan_beam=True,
            device=device,
        )
        params = []
    elif name == "3DCryoET":
        img_size = (1, 8, 12, 12) if imsize is None else imsize  # C,D,H,W
        p = dinv.physics.CryoET(
            img_size=img_size,
            angles=7,
            angle_range=(-60, 60),
            pixel_size=10.0,
            defocus=1.0,
            amplitude_contrast=0.3,
            normalize=True,
            device=device,
        )
        params = ["angles", "defocus", "dose_per_tilt", "ice_thickness"]
    elif name == "3DCryoET_deformed":
        img_size = (1, 8, 12, 12) if imsize is None else imsize  # C,D,H,W
        n_tilts = 5
        g = torch.Generator(device).manual_seed(0)
        p = dinv.physics.CryoET(
            img_size=img_size,
            angles=n_tilts,
            angle_range=(-45, 45),
            pixel_size=10.0,
            defocus=torch.linspace(0.8, 1.2, n_tilts),
            amplitude_contrast=0.3,
            n_defocus_planes=3,
            tilt_axis_angle=5.0,
            projection_shift=0.5 * torch.randn(n_tilts, 2, generator=g, device=device),
            projection_rotation=torch.randn(n_tilts, generator=g, device=device),
            volume_shift=0.5 * torch.randn(n_tilts, 3, generator=g, device=device),
            volume_rotation=torch.randn(3, generator=g, device=device),
            volume_shear=0.02 * torch.randn(3, generator=g, device=device),
            volume_displacement=0.3
            * torch.randn(3, 3, 3, 3, generator=g, device=device),
            projection_displacement=0.3
            * torch.randn(n_tilts, 2, 3, 3, generator=g, device=device),
            fft_padding=2,
            normalize=True,
            device=device,
        )
        params = [
            "angles",
            "defocus",
            "tilt_axis_angle",
            "projection_shift",
            "projection_rotation",
            "volume_shift",
            "volume_rotation",
            "volume_shear",
            "volume_displacement",
            "projection_displacement",
        ]
    elif name == "3DMissingWedge":
        img_size = (1, 10, 10, 10) if imsize is None else imsize  # C,D,H,W
        p = dinv.physics.MissingWedge(
            img_size=img_size, angle_range=(-72, 48), padding_factor=1, device=device
        )
        params = ["mask"]
    elif name == "VirtualLinearPhysics":
        base_physics = dinv.physics.Inpainting(
            img_size=img_size, mask=0.5, device=device, rng=rng
        )
        transform = Rotate(n_trans=4, multiples=90, positive=True)
        x0 = torch.zeros(1, *img_size, device=device)
        G_params = transform.get_params(x0)
        G_params = transform.iterate_params(G_params)
        g_params = next(iter(G_params))
        p = dinv.physics.VirtualLinearPhysics(
            physics=base_physics,
            transform=transform,
            g_params=g_params,
        )
        params = []
    elif name.startswith("ultrasound_planewave"):
        img_size = (1, 16, 16) if imsize is None else imsize
        with_pulse = name.endswith("_pulse")
        p = dinv.physics.UltrasoundPlaneWave(
            img_size=img_size[-2:],
            angles=torch.deg2rad(torch.linspace(-16.0, 16.0, 3)),
            element_positions=torch.stack(
                [(torch.arange(8) - 3.5) * 3e-4, torch.zeros(8)], dim=-1
            ),
            n_samples=128,
            sampling_frequency=20e6,
            sound_speed=1540.0,
            pixel_size=(1540.0 / 5e6 / 2, 1540 / 5e6 / 2),
            t0=0.0,
            pulse=torch.randn(15, generator=rng, device=device) if with_pulse else None,
            f_number=1.5 if with_pulse else None,
            receive_apod_window="hann" if with_pulse else "rect",
            transmit_apod_window="hann" if with_pulse else None,
            normalize=True,
            device=device,
        )
        params = []
    elif name == "ultrasound_zea":
        img_size = (2, 16, 16) if imsize is None else imsize  # I/Q, Z, X
        pipeline, parameters = zea_ultrasound_setup(device, img_size)
        p = dinv.physics.UltrasoundWithZea(pipeline, parameters)
        norm = 51.558  # empirical squared norm for this grid
        params = []
    elif name == "composition":
        img_size = (3, 16, 16) if imsize is None else imsize
        p1 = dinv.physics.Downsampling(
            img_size=img_size, factor=2, device=device, padding="same", filter=None
        )
        p2 = dinv.physics.BlurFFT(
            img_size=img_size,
            device=device,
            filter=dinv.physics.functional.gaussian_blur(sigma=(1.0, 1.0)),
        )
        p = p1 * p2
        norm = 1 / 2**2
        params = ["filter"]
    elif name == "composition2":
        img_size = (3, 16, 16) if imsize is None else imsize
        p1 = dinv.physics.Downsampling(
            img_size=img_size, factor=2, device=device, filter=None
        )
        p2 = dinv.physics.BlurFFT(
            img_size=(3, 8, 8),
            device=device,
            filter=dinv.physics.functional.gaussian_blur(sigma=(0.5, 0.5)),
        )
        p = p2 * p1
        params = ["filter"]
    elif name == "denoising":
        p = dinv.physics.Denoising(dinv.physics.GaussianNoise(0.1, rng=rng))
        params = []
    elif name.startswith("pansharpen"):
        img_size = (3, 30, 32)
        p = dinv.physics.Pansharpen(
            img_size=img_size,
            device=device,
            padding=padding,
            filter="bilinear",
            use_brovey=False,
        )
        norm = 0.4
        params = []
    elif name == "aliased_pansharpen":
        img_size = (3, 30, 32) if imsize is None else imsize
        p = dinv.physics.Pansharpen(
            img_size=img_size, device=device, filter=None, use_brovey=False
        )
        norm = 1.4
        params = []  # no filter in aliased case
    elif name == "fast_singlepixel":
        p = dinv.physics.SinglePixelCamera(
            m=20, fast=True, img_size=img_size, device=device, rng=rng
        )
        params = ["mask"]
    elif name == "fast_singlepixel_cake_cutting":
        p = dinv.physics.SinglePixelCamera(
            m=20,
            fast=True,
            img_size=img_size,
            device=device,
            rng=rng,
            ordering="cake_cutting",
        )
        params = ["mask"]
    elif name == "fast_singlepixel_zig_zag":
        p = dinv.physics.SinglePixelCamera(
            m=20,
            fast=True,
            img_size=img_size,
            device=device,
            rng=rng,
            ordering="zig_zag",
        )
        params = ["mask"]
    elif name == "fast_singlepixel_xy":
        p = dinv.physics.SinglePixelCamera(
            m=20, fast=True, img_size=img_size, device=device, rng=rng, ordering="xy"
        )
        params = []
    elif name == "singlepixel":
        m = 20
        p = dinv.physics.SinglePixelCamera(
            m=m, fast=False, img_size=img_size, device=device, rng=rng
        )
        norm = (
            1 + np.sqrt(np.prod(img_size) / m)
        ) ** 2 - 3.7  # Marcenko-Pastur law, second term is a small n correction
        params = ["mask"]
    elif name.startswith("deblur"):
        img_size = (3, 17, 19) if imsize is None else imsize
        p = dinv.physics.Blur(
            filter=dinv.physics.functional.gaussian_blur(sigma=(0.25, 0.1), angle=0.0),
            padding=padding,
            device=device,
        )
        params = ["filter"]
    elif name == "fftdeblur":
        img_size = (3, 17, 19) if imsize is None else imsize
        p = dinv.physics.BlurFFT(
            img_size=img_size,
            filter=dinv.physics.functional.bicubic_filter(),
            device=device,
        )
        params = ["filter"]
    elif name.startswith("space_deblur"):
        img_size = (3, 20, 13) if imsize is None else imsize
        h = dinv.physics.functional.bilinear_filter(factor=2).unsqueeze(0).to(device)
        h /= torch.sum(h)
        h = torch.cat([h, h], dim=2)
        # if the masks are applied after the convolutions with 'valid' padding,
        # they live on the (smaller) convolution output
        mask_first = "maskafter" not in name
        if not mask_first and padding == "valid":
            mult_size = (
                img_size[-2] - h.shape[-2] + 1,
                img_size[-1] - h.shape[-1] + 1,
            )
        else:
            mult_size = tuple(img_size[-2:])
        p = dinv.physics.SpaceVaryingBlur(
            filters=h,
            multipliers=torch.ones(
                (
                    1,
                    img_size[0],
                    2,
                )
                + mult_size,
                device=device,
            ).to(device)
            * 0.5,
            padding=padding,
            mask_first=mask_first,
            device=device,
        )
        params = ["filters", "multipliers"]
    elif name.startswith("tiled_space_deblur"):
        img_size = (3, 20, 13) if imsize is None else imsize
        h = dinv.physics.functional.bilinear_filter(factor=2).to(device)
        h = h.unsqueeze(2)  # shape (1,1,1,Hf,Wf)
        num_filters = dinv.physics.TiledSpaceVaryingBlur.num_filters(
            img_size=img_size[-2:],
            patch_size=(8, 5),
            stride=(4, 3),
        )
        h = h.repeat(1, 3, num_filters[0] * num_filters[1], 1, 1)  # shape (1,3,K,Hf,Wf)
        p = dinv.physics.TiledSpaceVaryingBlur(
            filters=h,
            patch_size=(8, 5),
            stride=(4, 3),
            device=device,
            mask_first="maskfirst" in name,
        )

        params = ["filters", "multipliers"]

    elif name == "hyperspectral_unmixing":
        img_size = (15, 32, 32) if imsize is None else imsize  # x (E, H, W)
        p = dinv.physics.HyperSpectralUnmixing(E=15, C=64, device=device)
        params = ["M"]
    elif name.startswith("3Ddeblur"):
        img_size = (1, 7, 6, 8) if imsize is None else imsize  # C,D,H,W
        h_size = (1, 1, 4, 3, 5)
        h = torch.rand(h_size)
        h /= h.sum()
        p = dinv.physics.Blur(
            filter=h,
            padding=padding,
            device=device,
        )
        params = ["filter"]
    elif name == "aliased_super_resolution":
        img_size = (1, 32, 32) if imsize is None else imsize
        factor = 2
        norm = 1.0
        p = dinv.physics.Downsampling(
            img_size=img_size,
            factor=factor,
            padding=padding,
            device=device,
            filter=None,
        )
        params = []
    elif name == "super_resolution_matlab":
        img_size = (1, 32, 32)
        factor = 2
        norm = 1.0 / factor**2
        p = dinv.physics.DownsamplingMatlab(factor=factor)
        params = []
    elif name.startswith("super_resolution"):
        img_size = (1, 32, 32) if imsize is None else imsize
        factor = 2
        norm = 1.0 / factor**2
        p = dinv.physics.Downsampling(
            img_size=img_size,
            factor=factor,
            padding=padding,
            device=device,
            filter="bilinear",
            dtype=dtype,
        )
        params = ["filter"]
    elif name.startswith("down_resolution"):
        img_size = (1, 32, 32) if imsize is None else imsize
        factor = 2
        norm = 1.0 / factor**2
        p = dinv.physics.Upsampling(
            img_size=(img_size[0], img_size[1] * factor, img_size[2] * factor),
            factor=factor,
            padding=padding,
            device=device,
            filter="bilinear",
            dtype=dtype,
        )
        params = ["filter"]
    elif name == "complex_compressed_sensing":
        img_size = (1, 8, 8) if imsize is None else imsize
        m = 50
        p = dinv.physics.CompressedSensing(
            m=m,
            img_size=img_size,
            dtype=torch.cdouble,
            device=device,
            compute_inverse=True,
            rng=rng,
        )
        dtype = p.dtype
        norm = (1 + np.sqrt(np.prod(img_size) / m)) ** 2
        params = ["mask"]
    elif "radio" in name:
        dtype = torch.cfloat
        img_size = (1, 64, 64) if imsize is None else imsize
        pytest.importorskip(
            "torchkbnufft",
            reason="This test requires torchkbnufft. It should be "
            "installed with `pip install torchkbnufft`",
        )

        # Generate regular grid for sampling
        y = torch.linspace(-1, 1, img_size[-2])
        x = torch.linspace(-1, 1, img_size[-1])
        grid_y, grid_x = torch.meshgrid(y, x)
        uv = torch.stack((grid_y, grid_x), dim=-1) * torch.pi  # normalize [-pi, pi]

        # Reshape to [nb_points x 2]
        uv = uv.view(-1, 2)
        uv = uv.to(device)

        if "weighted" in name:
            dataWeight = torch.linspace(
                0.01, 0.99, uv.shape[0], device=device
            )  # take a non-trivial weight
        else:
            dataWeight = torch.tensor(
                [
                    1.0,
                ]
            )

        p = dinv.physics.RadioInterferometry(
            img_size=img_size[1:],
            samples_loc=uv.permute((1, 0)),
            dataWeight=dataWeight,
            real_projection=False,
            dtype=dtype,
            device=device,
            noise_model=dinv.physics.GaussianNoise(0.0, rng=rng),
        )
        params = []
    elif name == "structured_random":
        img_size = (1, 8, 8) if imsize is None else imsize
        p = dinv.physics.StructuredRandom(
            img_size=img_size, output_size=img_size, device=device
        )
        params = []
    elif name == "ptychography_linear":
        img_size = (1, 32, 32) if imsize is None else imsize
        dtype = torch.complex64
        norm = 1.32

        # adds a probe and makes sure there is non-zero imag part for catching
        # probe.conj() bug
        probe = build_probe(img_size, probe_radius=10, device=device)
        probe = probe * (1 + 1j)

        p = dinv.physics.PtychographyLinearOperator(
            img_size=img_size,
            probe=probe,
            shifts=None,
            device=device,
        )
        params = ["probe", "shifts"]
    elif name == "NonCartesianMRI":
        mrinufft = pytest.importorskip(
            "mrinufft",
            reason="This test requires mri-nufft. Install with "
            "`pip install mri-nufft[finufft]` (CPU/MPS) or `mri-nufft[cufinufft]` (GPU).",
        )
        if torch.device(device).type == "cuda":
            backend = "cufinufft"
        elif torch.backends.mps.is_available():
            backend = "mps"
        else:
            backend = "finufft"

        picked_backend = "finufft" if backend == "mps" else backend
        if not mrinufft.operators.check_backend(picked_backend):
            pytest.skip(f"mri-nufft backend for '{device.type}' is not installed.")

        img_size = (2, 16, 16) if imsize is None else imsize  # C,H,W
        n_coils = 4
        maps = torch.ones(
            (1, n_coils, img_size[-2], img_size[-1]),
            dtype=torch.complex64,
            device=device,
        ) / sqrt(n_coils)

        p = NonCartesianMRI(
            img_size=img_size,
            num_shots=16,
            num_samples_per_shot=64,
            coil_maps=maps,
            backend=backend,
            normalize=True,
            device=device,
        )
        params = []
    elif name == "angular_spectrum_propagation":
        img_size = (1, 16, 16) if imsize is None else imsize
        p = dinv.physics.AngularSpectrumPropagation(
            img_size=img_size[-2:],
            wavelength=500e-9,
            distance=0.1,
            H=lambda fx, fy: torch.exp(-1j * 1e-10 * (fx.square() + fy.square())),
            pixel_size=(10e-6, 10e-6),
            device=device,
        )
        params = []
        dtype = torch.cfloat
    elif name == "fresnel_propagation":
        img_size = (1, 16, 16) if imsize is None else imsize
        p = dinv.physics.FresnelPropagation(
            img_size=img_size[-2:],
            wavelength=500e-9,
            distance=0.1,
            pixel_size=(10e-6, 10e-6),
            device=device,
        )
        params = []
        dtype = torch.cfloat
    else:
        raise ValueError("The inverse problem chosen doesn't exist")

    if not get_physics_param:
        return p, img_size, norm, dtype
    else:
        return p, img_size, norm, dtype, params


def find_nonlinear_operator(name, device):
    r"""
    Chooses operator

    :param name: operator name
    :param device: (torch.device) cpu or cuda
    :return: (:class:`deepinv.physics.Physics`) forward operator.
    """
    if name == "haze":
        x = dinv.utils.TensorList(
            [
                torch.randn(1, 1, 16, 16, device=device),
                torch.randn(1, 1, 16, 16, device=device),
                torch.randn(1, device=device),
            ]
        )
        p = dinv.physics.Haze()

    elif name == "scattering":
        try:
            import scipy  # noqa: F401
        except ImportError:
            pytest.skip(
                "This test requires scipy. It should be "
                "installed with `pip install scipy`"
            )
        dtype = torch.complex128
        transmitters, receivers = dinv.physics.scattering.circular_sensors(
            8, radius=1.0, device=device
        )
        p = dinv.physics.Scattering(
            img_width=32,
            device=device,
            background_wavenumber=5 * (2 * torch.pi),
            wave_type="plane_wave",
            transmitters=transmitters,
            receivers=receivers,
            verbose=False,
        )
        x = torch.rand(1, 1, 32, 32, dtype=dtype, device=device) * 0.1  # low contrast
    elif name == "lidar":
        x = torch.rand(1, 3, 16, 16, device=device)
        p = dinv.physics.SinglePhotonLidar(device=device)
    elif name == "spatial_unwrapping_round":
        x = torch.randn(1, 3, 16, 16, device=device)
        p = dinv.physics.SpatialUnwrapping(threshold=1.0, mode="round", device=device)
    elif name == "spatial_unwrapping_floor":
        x = torch.randn(1, 3, 16, 16, device=device)
        p = dinv.physics.SpatialUnwrapping(threshold=1.0, mode="floor", device=device)
    else:
        raise ValueError("The inverse problem chosen doesn't exist")
    return p, x


def wrap_physics(wrapper_name, physics, img_size, device):
    if wrapper_name == "LinearPhysicsMultiScaler":
        factors = [2, 4, 8]
        p = dinv.physics.LinearPhysicsMultiScaler(
            physics=physics, img_shape=img_size, factors=factors, device=device
        )
        img_size_out = (img_size[0], img_size[-2] // 4, img_size[-1] // 4)
    elif wrapper_name == "PhysicsCropper":
        crop = (2, 4)
        p = dinv.physics.PhysicsCropper(physics=physics, crop=crop, device=device)
        img_size_out = (
            *img_size[:-2],
            img_size[-2] + crop[-2],
            img_size[-1] + crop[-1],
        )
    else:
        raise Exception(
            f"The wrapper {wrapper_name} is not in the `wrap_physics` function"
        )
    return p, img_size_out


def find_phase_retrieval_operator(name, device):
    r"""
    Chooses operator

    :param name: operator name
    :param device: (torch.device) cpu or cuda
    :return: (deepinv.physics.PhaseRetrieval) forward operator.
    """
    if name == "random_phase_retrieval":
        img_size = (1, 10, 10)
        p = dinv.physics.RandomPhaseRetrieval(m=500, img_size=img_size, device=device)
    elif name == "ptychography":
        img_size = (1, 32, 32)
        p = dinv.physics.Ptychography(
            img_size=img_size,
            probe=None,
            shifts=None,
            device=device,
        )
    elif name == "structured_random_phase_retrieval":
        img_size = (1, 10, 10)
        p = dinv.physics.StructuredRandomPhaseRetrieval(
            img_size=img_size, output_size=img_size, n_layers=2, device=device
        )
    elif name == "fresnel_phase_retrieval":
        img_size = (1, 10, 10)
        fresnel = dinv.physics.FresnelPropagation(
            img_size=img_size,
            distance=1.0,
            wavelength=500e-9,
            pixel_size=(1e-5, 1e-5),
            device=device,
        )
        p = dinv.physics.PhaseRetrieval(B=fresnel)
    else:
        raise ValueError("The inverse problem chosen doesn't exist")
    return p, img_size


def test_stacking(device):
    r"""
    Tests if stacking physics operators is consistent with applying them sequentially.

    :param device: (torch.device) cpu or cuda:x
    :return: asserts error is less than 1e-3
    """
    imsize = (2, 5, 5)
    p1 = dinv.physics.Inpainting(mask=0.5, img_size=imsize, device=device)
    p2 = dinv.physics.Physics(A=lambda x: x**2)
    p3 = p1.stack(p2)

    x = torch.randn(imsize, device=device).unsqueeze(0)
    y1 = p1.A(x)
    y2 = p2.A(x)
    y = p3.A(x)

    assert torch.allclose(y[0], y1)
    assert torch.allclose(y[1], y2)

    assert not isinstance(p3, dinv.physics.StackedLinearPhysics)
    assert isinstance(p3, dinv.physics.StackedPhysics)

    p4 = p1.stack(p1)
    y = p4(x)
    assert isinstance(p4, dinv.physics.StackedLinearPhysics)
    assert len(y) == 2
    assert p4.A_adjoint(y).shape == x.shape

    p5 = p4.stack(p4)
    y = p5(x)
    assert len(p5) == 4
    assert len(y) == 4


@pytest.mark.parametrize("name", OPERATORS)
def test_operators_adjointness(name, device, rng):
    r"""
    Tests if a linear forward operator has a well-defined adjoint.
    Warning: Only test linear operators, non-linear ones will fail the test.

    :param name: operator name (see find_operator)
    :param device: (torch.device) cpu or cuda:x
    :return: asserts adjointness
    """
    physics, imsize, _, dtype = find_operator(name, device)

    if name == "radio":
        dtype = torch.cfloat

    x = torch.randn(imsize, device=device, dtype=dtype, generator=rng).unsqueeze(0)
    error = physics.adjointness_test(x)
    assert error < 1e-3

    if (
        "pansharpen" in name or "radio" in name or "pet" in name
    ):  # automatic adjoint does not work for inputs that are not torch.tensors
        pytest.skip()
    f = adjoint_function(physics.A, x.shape, x.device, x.dtype)

    y = physics.A(x)
    error2 = (f(y) - physics.A_adjoint(y)).flatten().mean().abs()

    assert error2 < 1e-3


@pytest.mark.parametrize("num_samples", [1, 3])
@pytest.mark.parametrize("name", ["deblur_valid", "pansharpen_valid"])
def test_adjointness_test(name, num_samples, device, rng):
    # test that the adjointness test works for multiple samples
    physics, imsize, _, dtype = find_operator(name, device)

    x = torch.randn((1,) + imsize, device=device, dtype=dtype, generator=rng)

    # test with x input
    assert physics.adjointness_test(x, num_samples=num_samples, device=device) < 1e-3

    # test with img_size input
    assert (
        physics.adjointness_test(
            img_size=imsize, num_samples=num_samples, device=device
        )
        < 1e-3
    )


LIST_DOWN_OP = [
    "down_resolution_circular",
    "down_resolution_reflect",
    "down_resolution_replicate",
    "down_resolution_constant",
]


@pytest.mark.parametrize("name", LIST_DOWN_OP)
@pytest.mark.parametrize("kernel", ["bilinear", "bicubic", "sinc", "gaussian"])
def test_upsampling(device, rng, name, kernel):
    r"""
    This function tests that the Upsampling and Downsampling operators are effectively adjoint to each other.

    Note that the test does not hold when the padding is not 'valid', as the Upsampling operator
    does not support 'valid' padding.
    """
    padding = name.split("_")[-1]  # get padding type from name
    physics, imsize, _, dtype = find_operator(name, device)
    physics_adjoint, _, _, dtype = find_operator(
        "super_resolution_" + padding, device, imsize=imsize
    )

    # physics.register_buffer("filter", None)
    physics.update_parameters(filter=kernel)

    # physics_adjoint.register_buffer("filter", None)
    physics_adjoint.update_parameters(filter=kernel)

    factor = physics.factor

    x = torch.randn(
        (1, imsize[0], imsize[1], imsize[2]),
        device=device,
        dtype=dtype,
        generator=rng,
    )

    out = physics(x)
    assert out.shape == (1, imsize[0], imsize[1] * factor, imsize[2] * factor)

    y = physics(x)
    err1 = (physics.A_adjoint(y) - physics_adjoint(y)).flatten().mean().abs()
    assert err1 < 1e-6

    imsize_new = (*imsize[:1], imsize[1] * factor, imsize[2] * factor)
    physics_adjoint, _, _, dtype = find_operator(
        "super_resolution_" + padding, device, imsize=imsize_new
    )  # we need to redefine the adjoint operator with the new image size

    # physics_adjoint.register_buffer("filter", None)
    physics_adjoint.update_parameters(filter=kernel)

    x = torch.randn(imsize_new, device=device, dtype=dtype, generator=rng).unsqueeze(0)
    y = physics_adjoint(x)
    err2 = (physics.A(y) - physics_adjoint.A_adjoint(y)).flatten().mean().abs()
    assert err2 < 1e-6


@pytest.mark.parametrize("name", OPERATORS)
def test_operator_multiscale_wrapper(name, device, rng):
    r"""
    Tests if a linear physics operator can be wrapped with a multi-scale wrapper.
    """

    # defining a list of exceptions to skip  # TODO: fix for those?
    list_exceptions = [
        "pansharpen",  # shape handling
        "radio",  # data type (complex)
        "3d",  # shape handling
        "ptychography",  # ?
        "composition2",  # shape handling
        "dynamicmri",  # shape handling
        "dynamicmulticoilmri",  # shape handling
        "complex_compressed_sensing",  # data type (complex)
    ]

    if any(exc in name.lower() for exc in list_exceptions):
        pytest.skip(f"Skipping test for operator '{name}' as it matches an exception.")

    base_shape = (32, 32)
    scale = 2

    _, img_size_orig, _, _ = find_operator(
        name,
        device=device,
    )  # get img_size for the operator
    physics, img_size_orig, _, dtype = find_operator(
        name,
        device=device,
        imsize=(*img_size_orig[:-2], base_shape[-2], base_shape[-1]),
    )  # get physics for the operator with base img size

    image_shape = (
        *img_size_orig[:-2],
        base_shape[-2] // (scale**2),
        base_shape[-1] // (scale**2),
    )
    x = torch.rand((1, *image_shape), dtype=dtype, device=device)  # add batch dim

    new_physics = dinv.physics.LinearPhysicsMultiScaler(
        physics,
        (*image_shape[:-2], *base_shape),
        factors=[2, 4, 8],
        dtype=dtype,
        device=device,
    )  # define a multi-scale physics with base img size (1, 32, 32)
    y = new_physics(x, scale=scale)
    Aty = new_physics.A_adjoint(y, scale=scale)

    assert Aty.shape == x.shape


@pytest.mark.parametrize("name", OPERATORS)
def test_operator_cropper(name, device, rng):
    r"""
    Tests if a linear physics operator can be wrapped with a crop wrapper.
    """

    physics, image_shape, _, dtype = find_operator(
        name,
        device,
    )  # get physics for the operator with base img size

    x = torch.rand((1, *image_shape), dtype=dtype, device=device)  # add batch dim
    padding_shape = (2, 5)
    x_new = torch.nn.functional.pad(x, (padding_shape[1], 0, padding_shape[0], 0))

    new_physics = dinv.physics.PhysicsCropper(physics, padding_shape, device=device)
    y = new_physics(x_new)
    Aty = new_physics.A_adjoint(y)

    assert Aty.shape == x_new.shape


@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("verbose", [True, False])
def test_operators_norm(name, verbose, device, rng):
    r"""
    Tests if a linear physics operator has a norm close to 1.
    Warning: Only test linear operators, non-linear ones will fail the test.

    :param name: operator name (see find_operator)
    :param imsize: (tuple) image size tuple in (C, H, W)
    :param device: (torch.device) cpu or cuda:x
    :return: asserts norm is in (.8,1.2)
    """
    if name == "radio_weighted":  # weighted nufft norm is not tested
        return

    if name == "singlepixel" or name == "CS":
        device = torch.device("cpu")
        rng = torch.Generator("cpu")

    torch.manual_seed(0)
    physics, imsize, norm_ref, dtype = find_operator(name, device)
    x = torch.randn(imsize, device=device, dtype=dtype, generator=rng).unsqueeze(0)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        physics.compute_sqnorm(x, max_iter=1, tol=1e-9, verbose=verbose)
        assert len(w) == 1

    norm = physics.compute_sqnorm(x, max_iter=1000, tol=1e-6, verbose=verbose)
    bound = 1e-2
    # if theoretical bound relies on Marcenko-Pastur law, or if pansharpening, relax the bound
    if (
        name in ["singlepixel", "CS", "complex_compressed_sensing", "radio"]
        or "pansharpen" in name
    ):
        bound = 0.2
    # convolution norm is not simple in those cases
    if (
        "reflect" in name
        or "replicate" in name
        or "constant" in name
        or "valid" in name
    ):
        pass
    else:
        assert torch.abs(norm - norm_ref) < bound


@pytest.mark.parametrize("name", NONLINEAR_OPERATORS)
def test_nonlinear_operators(name, device):
    r"""
    Tests if a linear physics operator has a norm close to 1.
    Warning: Only test linear operators, non-linear ones will fail the test.

    :param name: operator name (see find_operator)
    :param device: (torch.device) cpu or cuda:x
    :return: asserts correct shapes
    """
    physics, x = find_nonlinear_operator(name, device)
    y = physics(x)
    xhat = physics.A_dagger(y)
    assert x.shape == xhat.shape


@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("implicit_backward_solver", [True, False])
def test_pseudo_inverse(name, device, rng, implicit_backward_solver):
    r"""
    Tests if a linear physics operator has a well-defined pseudoinverse.
    Warning: Only test linear operators, non-linear ones will fail the test.

    :param name: operator name (see find_operator)
    :param imsize: (tuple) image size tuple in (C, H, W)
    :param device: (torch.device) cpu or cuda:x
    :return: asserts error is less than 1e-3
    """
    physics, imsize, _, dtype = find_operator(name, device)
    physics.implicit_backward_solver = implicit_backward_solver

    x = torch.randn(imsize, device=device, dtype=dtype, generator=rng).unsqueeze(0)

    r = physics.A_adjoint(physics.A(x))  # project to range of A^T
    y = physics.A(r)
    error = torch.linalg.vector_norm(
        physics.A_dagger(y, solver="lsqr", tol=0.0001, max_iter=50, verbose=True) - r
    ) / torch.linalg.vector_norm(r)
    assert error < 0.05


@pytest.mark.parametrize("name", OPERATORS)
def test_decomposable(name, device, rng):
    physics, imsize, _, dtype = find_operator(name, device)
    if isinstance(physics, dinv.physics.DecomposablePhysics):
        x = torch.randn(imsize, device=device, dtype=dtype, generator=rng).unsqueeze(0)

        proj = lambda u: physics.V(physics.V_adjoint(u))
        r = proj(x)  # project
        assert (
            torch.linalg.vector_norm(proj(r) - r) / torch.linalg.vector_norm(r) < 1e-3
        )

        y = physics.A(x)
        proj = lambda u: physics.U(physics.U_adjoint(u))
        r = proj(y)
        assert (
            torch.linalg.vector_norm(proj(r) - r) / torch.linalg.vector_norm(r) < 1e-3
        )


@pytest.fixture
def mri_img_size():
    return 1, 2, 3, 16, 16  # B, C, T, H, W


@pytest.mark.parametrize("index_params_into_batch", [False, True])
def test_motion_mri(device, index_params_into_batch):
    """Motion-compensated multi-coil MRI, with motion params varying over time, either shared across the batch or per batch element."""
    B, N, T, H, W = 2, 3, 3, 16, 16
    x = torch.randn(B, 2, H, W, device=device)
    mask = torch.zeros(B, 2, T, H, W, device=device)
    for t in range(T):
        mask[:, :, t, :, t * 5 : (t + 1) * 5] = 1
    coil_maps = torch.randn(B, N, H, W, device=device, dtype=torch.complex64)
    theta = torch.tensor([[0.0, 90.0, 180.0], [270.0, 180.0, 90.0]], device=device)
    theta = theta if index_params_into_batch else theta[:1]
    transform = Rotate(
        multiples=90, index_params_into_batch=index_params_into_batch
    )  # exact 90-degree rotations
    physics = SequentialMultiCoilMRI(
        mask=mask,
        coil_maps=coil_maps,
        transform=transform,
        transform_params={"theta": theta},
        device=device,
    )
    y = physics.A(x)
    assert y.shape == (B, 2, N, T, H, W)

    # transform params can be updated by name along with other params
    physics.update(theta=theta.flip(-1), mask=mask)
    assert not torch.allclose(physics.A(x), y, atol=1e-3)
    physics.update(theta=theta)
    assert torch.allclose(physics.A(x), y)

    # theta[:, t] is applied to frame t, of every batch element or of each batch element respectively
    for t in range(T):
        frame = MultiCoilMRI(mask=mask[:, :, t], coil_maps=coil_maps, device=device)
        expected = frame.A(transform.transform(x, theta=theta[:, t]))
        assert torch.allclose(y[:, :, :, t], expected, atol=1e-5)

    # motion-compensated adjoint differs from the motion-blind one
    assert not torch.allclose(
        physics.A_adjoint(y), physics.A_adjoint(y, blind=True), atol=1e-3
    )
    # per-frame adjoint sums to the motion-compensated adjoint
    assert torch.allclose(
        physics.A_adjoint(y, keep_time_dim=True).sum(dim=2),
        physics.A_adjoint(y),
        atol=1e-5,
    )


@pytest.mark.parametrize("mri", [MRI, DynamicMRI, MultiCoilMRI])
def test_MRI(mri, mri_img_size, device, rng):
    r"""
    Test MRI and DynamicMRI functions

    Assert mask is applied to physics wherever it is passed.

    :param mri_img_size: (tuple) image size tuple (B, C, T, H, W)
    :param device: (torch.device) cpu or cuda:x
    :param rng: (torch.Generator)
    """
    if mri is MultiCoilMRI:
        pytest.importorskip(
            "sigpy",
            reason="This test requires sigpy. It should be "
            "installed with `pip install "
            "sigpy`",
        )

    B, C, T, H, W = mri_img_size
    if rng.device != device:
        rng = torch.Generator(device=device).manual_seed(0)
    x, y = (
        torch.rand(mri_img_size, generator=rng, device=device) + 1,
        torch.rand(mri_img_size, generator=rng, device=device) + 1,
    )

    coil_maps_kwarg = {}

    if mri is MRI:
        x = x[:, :, 0, :, :]
        y = y[:, :, 0, :, :]
    elif mri is MultiCoilMRI:
        # y treat T as coil dim for tests
        x = x[:, :, 0, :, :]
        coil_maps_kwarg = {"coil_maps": T}

    for mask_size in [(H, W), (T, H, W), (C, T, H, W), (B, C, T, H, W)]:
        # Remove time dim for static MRI
        _mask_size = mask_size if mri is DynamicMRI else mask_size[:-3] + mask_size[-2:]

        mask, mask2 = (
            torch.ones(_mask_size, device=device)
            - torch.eye(*_mask_size[-2:], device=device),
            torch.zeros(_mask_size, device=device)
            + torch.eye(*_mask_size[-2:], device=device),
        )

        # Empty mask
        physics = mri(img_size=x.shape, device=device, **coil_maps_kwarg)
        y1 = physics(x)
        x1 = physics.A_adjoint(y)
        assert torch.sum(y1 == 0) == 0
        assert torch.sum(x1 == 0) == 0

        # Set mask in constructor
        physics = mri(
            mask=mask, img_size=mri_img_size, device=device, **coil_maps_kwarg
        )
        y1 = physics(x)
        if isinstance(physics, MultiCoilMRI):
            y1 = y1[:, :, 0]  # check 0th coil
        assert torch.all((y1 == 0) == (physics.mask == 0))

        # Set mask in forward
        y1 = physics(x, mask=mask2)
        if isinstance(physics, MultiCoilMRI):
            y1 = y1[:, :, 0]  # check 0th coil
        assert torch.all((y1 == 0) == (mask2 == 0))

        # Mask retained in previous forward
        y1 = physics(x)
        if isinstance(physics, MultiCoilMRI):
            y1 = y1[:, :, 0]  # check 0th coil
        assert torch.all((y1 == 0) == (mask2 == 0))

        # Set mask via update
        physics.update(mask=mask)
        y1 = physics(x)
        if isinstance(physics, MultiCoilMRI):
            y1 = y1[:, :, 0]  # check 0th coil
        assert torch.all((y1 == 0) == (mask == 0))

        # Check mag/rss reduces channel dim
        x_hat = physics.A_adjoint(
            y, **{("rss" if isinstance(physics, MultiCoilMRI) else "mag"): True}
        )
        # (B, 2, ...) -> (B, 1, ...)
        assert x_hat.shape[:2] == (x.shape[0], 1) and y.shape[1] == 2

        # Check rss works for multi-coil
        if isinstance(physics, MultiCoilMRI):
            assert y.shape[:3] == (x.shape[0], 2, T)  # B,C,N(=T)
            xrss = physics.A_adjoint(y, rss=True)
            assert xrss.shape == (x.shape[0], 1, *x.shape[2:])  # B,1,H,W

            # Check rss matches manual root-sum-square
            assert torch.allclose(
                physics.rss(y), y.pow(2).sum(dim=1, keepdim=True).sum(dim=2).sqrt()
            )
            assert torch.allclose(physics.rss(y, mag=False), y.pow(2).sum(dim=2).sqrt())

            y_sc = y[:, :, 0]
            assert torch.allclose(
                physics.rss(y_sc, multicoil=False),
                y_sc.pow(2).sum(dim=1, keepdim=True).sqrt(),
            )
            assert torch.allclose(
                physics.rss(y_sc, multicoil=False, mag=False), y_sc.pow(2).sqrt()
            )

        if isinstance(physics, MultiCoilMRI):
            old_maps = physics.coil_maps.clone()
            new_maps = physics.phase_correct_maps(x)
            assert not torch.all(old_maps == new_maps)


@pytest.mark.parametrize("mri", [MRI, DynamicMRI, MultiCoilMRI])
def test_MRI_noise_domain(mri, mri_img_size, device, rng):
    r"""
    Test that MRI noise addition is 0 where mask is 0

    :param mri_img_size: (tuple) image size tuple (B, C, T, H, W)
    :param device: (torch.device) cpu or cuda:x
    :param rng: (torch.Generator)
    """
    if mri is MultiCoilMRI:
        pytest.importorskip(
            "sigpy",
            reason="This test requires sigpy. It should be "
            "installed with `pip install "
            "sigpy`",
        )

    B, C, T, H, W = mri_img_size
    if rng.device != device:
        rng = torch.Generator(device=device).manual_seed(0)
    x, y = (
        torch.rand(mri_img_size, generator=rng, device=device) + 1,
        torch.rand(mri_img_size, generator=rng, device=device) + 1,
    )

    coil_maps_kwarg = {}

    if mri is MRI:
        x = x[:, :, 0, :, :]
        y = y[:, :, 0, :, :]
    elif mri is MultiCoilMRI:
        # y treat T as coil dim for tests
        x = x[:, :, 0, :, :]
        coil_maps_kwarg = {"coil_maps": T}

    for mask_size in [(H, W), (T, H, W), (C, T, H, W), (B, C, T, H, W)]:
        # Remove time dim for static MRI
        _mask_size = mask_size if mri is DynamicMRI else mask_size[:-3] + mask_size[-2:]

        mask = torch.ones(_mask_size, device=device) - torch.eye(
            *_mask_size[-2:], device=device
        )

        # Set mask in constructor
        physics = mri(
            mask=mask,
            img_size=mri_img_size,
            device=device,
            noise_model=dinv.physics.noise.GaussianNoise(sigma=0.1).to(device),
            **coil_maps_kwarg,
        )
        y1 = physics(x)
        if isinstance(physics, MultiCoilMRI):
            y1 = y1[:, :, 0]  # check 0th coil

        assert torch.all((y1 == 0) == (physics.mask == 0))


def test_NonCartesianMRI_density_compensation(device):
    physics, imsize, _, dtype = find_operator("NonCartesianMRI", device)
    x = (
        dinv.utils.phantoms.generate_shepp_logan(imsize[-1])
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device=device, dtype=dtype)
    )
    x = torch.cat([x, torch.zeros_like(x)], dim=1)

    with torch.no_grad():
        y = physics.A(x)
        x_dc = physics.A_dagger(y, density_compensate=True)
        x_adj = physics.A_adjoint(y)
        x_cg = physics.A_dagger(y)

    metric = dinv.metric.PSNR(max_pixel=None)
    assert metric(x_cg, x) > metric(x_dc, x) > metric(x_adj, x) > 10

    assert torch.allclose(
        x_dc,
        physics.A_adjoint(y * physics.density)
        * physics.operator_norm**2
        / physics.density.abs().max(),
    )


@pytest.mark.parametrize("name", OPERATORS)
def test_concatenation(name, device):
    if "pansharpen" in name:  # TODO: fix pansharpening
        return
    physics, imsize, _, dtype = find_operator(name, device)

    x = torch.rand(imsize, device=device, dtype=dtype).unsqueeze(0)
    y = physics(x)
    physics = (
        dinv.physics.Inpainting(
            img_size=y.size()[1:], mask=0.5, pixelwise=False, device=device
        )
        * physics
    )

    r = physics.A_adjoint(physics.A(x))  # project to range of A^T
    y = physics.A(r)
    error = torch.linalg.vector_norm(
        physics.A_dagger(y, solver="lsqr", tol=0.0001) - r
    ) / torch.linalg.vector_norm(r)
    assert error < 0.01


@pytest.mark.parametrize("name", PHASE_RETRIEVAL_OPERATORS)
def test_phase_retrieval(name, device):
    r"""
    Tests to ensure the phase retrieval operator is behaving as expected.

    :param device: (torch.device) cpu or cuda:x
    :return: asserts error is less than 1e-3
    """
    physics, imsize = find_phase_retrieval_operator(name, device)
    x = torch.randn(imsize, dtype=torch.cfloat, device=device).unsqueeze(0)

    y = physics(x)
    # nonnegativity
    assert (y >= 0).all()
    # same outputes for x and -x
    assert torch.equal(y, physics(-x))

    x_hat = physics.A_dagger(physics(x))
    assert x_hat.shape == x.shape


def test_ptychography_geometry(device):
    far_field = dinv.physics.FarFieldPtychographyGeometry(
        wavelength=1e-9,
        object_detector_distance=1.0,
        detector_shape=(32, 32),
        detector_pixel_size=(1e-6, 2e-6),
    )
    # Fraunhofer sampling: lambda * z / (N * detector pixel size)
    assert far_field.object_pixel_size == pytest.approx((1e-9 / 32e-6, 1e-9 / 64e-6))

    near_field = dinv.physics.NearFieldPtychographyGeometry(
        wavelength=1e-9,
        object_detector_distance=1.0,
        detector_shape=(32, 32),
        detector_pixel_size=(1e-6, 2e-6),
    )
    assert near_field.object_pixel_size == (1e-6, 2e-6)

    # Metres to pixels, centred on the scan
    dy, dx = far_field.object_pixel_size
    positions = torch.tensor([[0.0, 0.0], [4 * dy, 2 * dx]])
    assert torch.equal(
        far_field.positions_to_shifts(positions),
        torch.tensor([[-2, -1], [2, 1]], dtype=torch.int32),
    )

    physics = dinv.physics.Ptychography(
        img_size=(1, 64, 64), geometry=far_field, device=device
    )
    x = torch.randn(2, 1, 64, 64, dtype=torch.cfloat, device=device)
    assert physics(x).shape == (2, 25, 32, 32)

    with pytest.raises(NotImplementedError, match="FarFieldPtychographyGeometry"):
        dinv.physics.Ptychography(img_size=(1, 64, 64), geometry=near_field)


@pytest.mark.parametrize(
    "probe_shape, x_shape, error",
    [
        ((8, 8), None, "probe must have shape"),
        ((1, 17, 8), None, "probe spatial dimensions"),
        ((1, 16, 16), None, "detector_shape"),
        ((1, 8, 8), (2, 2, 16, 16), "input must have shape"),
    ],
)
def test_ptychography_invalid_inputs(probe_shape, x_shape, error):
    geometry = dinv.physics.FarFieldPtychographyGeometry(
        wavelength=1e-9,
        object_detector_distance=1.0,
        detector_shape=(8, 8),
        detector_pixel_size=(1e-6, 1e-6),
    )
    with pytest.raises(ValueError, match=error):
        physics = dinv.physics.Ptychography(
            img_size=(1, 16, 16),
            probe=torch.ones(probe_shape, dtype=torch.cfloat),
            shifts=torch.tensor([[0, 0]]),
            geometry=geometry,
        )
        physics(torch.ones(x_shape, dtype=torch.cfloat))


def test_generate_shifts():
    from deepinv.physics.phase_retrieval import generate_shifts

    # Default: 5x5 grid spanning the image width
    shifts = generate_shifts(img_size=(1, 64, 64))
    expected = torch.tensor([-32, -16, 0, 16, 32], dtype=torch.int32)
    assert shifts.shape == (25, 2)
    assert torch.equal(torch.unique(shifts[:, 0]), expected)
    assert torch.equal(torch.unique(shifts[:, 1]), expected)

    # overlap sets the grid step; rounding can widen it by one pixel
    shifts = generate_shifts(img_size=(1, 64, 64), overlap=0.6, probe_radius=8)
    assert torch.diff(torch.unique(shifts[:, 0])).max() <= 2 * 8 * (1 - 0.6) + 1

    with pytest.raises(ValueError, match="perfect square"):
        generate_shifts(img_size=(1, 64, 64), n_img=10)


def test_phase_retrieval_Avjp(device):
    r"""
    Tests if the gradient computed with A_vjp method of phase retrieval is consistent with the autograd gradient.

    :param device: (torch.device) cpu or cuda:x
    :return: assertion error if the relative difference between the two gradients is more than 1e-5
    """
    # essential to enable autograd
    torch.set_grad_enabled(True)
    x = torch.randn((1, 1, 3, 3), dtype=torch.cfloat, device=device, requires_grad=True)
    physics = dinv.physics.RandomPhaseRetrieval(m=10, img_size=(1, 3, 3), device=device)
    loss = L2()
    func = lambda x: loss(x, torch.ones_like(physics(x)), physics)[0]
    grad_value = torch.func.grad(func)(x)
    jvp_value = loss.grad(x, torch.ones_like(physics(x)), physics)
    assert torch.isclose(grad_value[0], jvp_value, rtol=1e-5).all()


def test_linear_physics_Avjp(device, rng):
    r"""
    Tests if the gradient computed with A_vjp method of linear physics is consistent with the autograd gradient.

    :param device: (torch.device) cpu or cuda:x
    :return: assertion error if the relative difference between the two gradients is more than 1e-5
    """
    # essential to enable autograd
    torch.set_grad_enabled(True)
    x = torch.randn(
        (1, 1, 3, 3),
        dtype=torch.float,
        device=device,
        generator=rng,
        requires_grad=True,
    )
    physics = dinv.physics.CompressedSensing(m=10, img_size=(1, 3, 3), device=device)
    loss = L2()
    func = lambda x: loss(x, torch.ones_like(physics(x)), physics)[0]
    grad_value = torch.func.grad(func)(x)
    jvp_value = loss.grad(x, torch.ones_like(physics(x)), physics)
    assert torch.isclose(grad_value[0], jvp_value, rtol=1e-5).all()


def test_physics_Avjp(device):
    r"""
    Tests if the vector Jacobian product computed by A_vjp method of physics is correct.

    :param device: (torch.device) cpu or cuda:x
    :return: assertion error if the relative difference between the computed gradients and expected values is more than 1e-5
    """
    A = torch.eye(3, dtype=torch.float64)

    def A_forward(v):
        return A @ v

    physics = dinv.physics.Physics(A=A_forward)
    for _ in range(100):
        x = torch.randn(3, dtype=torch.float64)
        v = torch.randn(3, dtype=torch.float64)
        # Jacobian in this case should be identity
        assert torch.allclose(physics.A_vjp(x, v), v)


def choose_noise(noise_type, device="cpu"):
    gain = 0.1
    sigma = 0.1
    mu = 0.2
    N0 = 1024.0
    l = torch.ones((1), device=device)
    p, s = 0.025, 0.025
    if noise_type == "PoissonGaussian":
        noise_model = dinv.physics.PoissonGaussianNoise(sigma=sigma, gain=gain)
    elif noise_type == "Gaussian":
        noise_model = dinv.physics.GaussianNoise(sigma)
    elif noise_type == "UniformGaussian":
        noise_model = dinv.physics.UniformGaussianNoise()
    elif noise_type == "Uniform":
        noise_model = dinv.physics.UniformNoise(a=gain)
    elif noise_type == "Poisson":
        noise_model = dinv.physics.PoissonNoise(gain)
    elif noise_type == "Neighbor2Neighbor":
        noise_model = dinv.physics.PoissonNoise(gain)
    elif noise_type == "LogPoisson":
        noise_model = dinv.physics.LogPoissonNoise(N0, mu)
    elif noise_type == "Gamma":
        noise_model = dinv.physics.GammaNoise(l)
    elif noise_type == "SaltPepper":
        noise_model = dinv.physics.SaltPepperNoise(p=p, s=s)
    elif noise_type == "FisherTippett":
        noise_model = dinv.physics.FisherTippettNoise(l)
    else:
        raise Exception("Noise model not found")

    return noise_model


@pytest.mark.parametrize("noise_type", NOISES)
def test_noise(device, noise_type):
    r"""
    Tests noise models.
    """
    physics = dinv.physics.DecomposablePhysics()
    physics.noise_model = choose_noise(noise_type, device)
    x = torch.ones((1, 3, 2), device=device).unsqueeze(0)

    y1 = physics(
        x
        # Note: this works but not physics.A(x) because only the noise is reset (A does not encapsulate noise)
    )
    assert y1.shape == x.shape

    # Test that negative values input are handled correctly
    if noise_type in ["Poisson", "PoissonGaussian", "Gamma"]:
        x_neg = -torch.ones((1, 3, 2), device=device).unsqueeze(0)

        with pytest.raises(ValueError):
            y_neg = physics(x_neg)


def test_noise_domain(device):
    r"""
    Tests that there is no noise outside the domain of the measurement operator, i.e. that in y = Ax+n, we have
    n=0 where Ax=0.
    """
    x = torch.ones((1, 3, 12, 7), device=device)
    mask = torch.ones_like(x[0])
    # mask[:, x.shape[-2]//2-3:x.shape[-2]//2+3, x.shape[-1]//2-3:x.shape[-1]//2+3] = 0
    mask[0, 0, 0] = 0
    mask[1, 1, 1] = 0
    mask[2, 2, 2] = 0

    physics = dinv.physics.Inpainting(img_size=x.shape, mask=mask, device=device)
    physics.noise_model = choose_noise("Gaussian")
    y1 = physics(
        x
        # Note: this works but not physics.A(x) because only the noise is reset (A does not encapsulate noise)
    )
    assert y1.shape == x.shape

    assert y1[0, 0, 0, 0] == 0
    assert y1[0, 1, 1, 1] == 0
    assert y1[0, 2, 2, 2] == 0


@pytest.mark.parametrize(
    "img_size", [(1, 64, 64), (3, 65, 65), (1, 64, 65), (3, 65, 64)]
)
@pytest.mark.parametrize("filter_size", [(1, 5, 5), (1, 6, 6), (1, 6, 5)])
@pytest.mark.parametrize("filter_type", ["random", "directional"])
def test_blur(img_size, filter_size, filter_type, device):
    r"""
    Test that :class:`deepinv.physics.Blur` with `padding="circular"` and :class:`deepinv.physics.BlurFFT` compute the same circular blur.
    """
    torch.manual_seed(0)
    x = torch.randn(*img_size, device=device).unsqueeze(0)
    if filter_type == "random":
        h = torch.rand(*filter_size, device=device).unsqueeze(0)
    elif filter_type == "directional":
        # create a directional filter
        h = torch.zeros(*filter_size, device=device).unsqueeze(0)
        diag_len = min(filter_size[-2], filter_size[-1])
        idx = torch.arange(diag_len, device=device)
        h[..., idx, idx] = 1.0

    h = h / h.sum(dim=[-2, -1], keepdim=True)  # normalize filter
    physics_blur = dinv.physics.Blur(
        filter=h,
        device=device,
        padding="circular",
    )

    physics_blurfft = dinv.physics.BlurFFT(
        img_size=img_size,
        filter=h,
        device=device,
    )

    y1 = physics_blur(x)
    y2 = physics_blurfft(x)

    back1 = physics_blur.A_adjoint(y1)
    back2 = physics_blurfft.A_adjoint(y2)

    assert y1.shape == y2.shape
    assert back1.shape == back2.shape

    assert torch.allclose(y1, y2, atol=1e-5)
    assert torch.allclose(back1, back2, atol=1e-5)


def test_reset_noise(device):
    r"""
    Tests that the reset function works.

    :param device: (torch.device) cpu or cuda:x
    :return: asserts error is > 0
    """
    x = torch.ones((1, 3, 3), device=device).unsqueeze(0)
    rng = torch.Generator(device)
    physics = dinv.physics.Denoising()
    physics.noise_model = dinv.physics.GaussianNoise(0.1, rng=rng)

    y1 = physics(x)
    y2 = physics(x, sigma=0.2)

    assert physics.noise_model.sigma == 0.2

    physics.noise_model = dinv.physics.PoissonNoise(0.1, rng=rng)

    y1 = physics(x)
    y2 = physics(x, gain=0.2)

    assert physics.noise_model.gain == 0.2

    physics.noise_model = dinv.physics.PoissonGaussianNoise(0.5, 0.3, rng=rng)
    y1 = physics(x)
    y2 = physics(x, sigma=0.2, gain=0.2)

    assert physics.noise_model.gain == 0.2
    assert physics.noise_model.sigma == 0.2


@pytest.mark.parametrize("normalize", [True, False, None])
@pytest.mark.parametrize("parallel_computation", [True, False])
@pytest.mark.parametrize("fan_beam", [True, False])
@pytest.mark.parametrize("circle", [True, False])
@pytest.mark.parametrize("adjoint_via_backprop", [True, False])
@pytest.mark.parametrize("fbp_interpolate_boundary", [True, False])
@pytest.mark.parametrize("fbp_pseudo_inverse", [True, False])
@pytest.mark.parametrize("channels", [1, 2])
def test_tomography(
    normalize,
    parallel_computation,
    fan_beam,
    circle,
    adjoint_via_backprop,
    fbp_interpolate_boundary,
    fbp_pseudo_inverse,
    channels,
    device,
):
    r"""
    Tests tomography operator which does not have a numerically precise adjoint.

    :param device: (torch.device) cpu or cuda:x
    """
    imsize = (channels, 16, 16)
    physics = dinv.physics.Tomography(
        img_width=imsize[-1],
        angles=imsize[-1],
        device=device,
        circle=circle,
        fan_beam=fan_beam,
        normalize=normalize,
        adjoint_via_backprop=adjoint_via_backprop,
        fbp_interpolate_boundary=fbp_interpolate_boundary,
        parallel_computation=parallel_computation,
    )

    x = torch.randn(
        imsize, device=device, generator=torch.Generator(device).manual_seed(0)
    ).unsqueeze(0)

    if adjoint_via_backprop:
        assert physics.adjointness_test(x) < 1e-3

    if normalize:
        assert abs(physics.compute_sqnorm(x) - 1.0) < 1e-3

    if normalize is None:
        # when normalize is not set by the user, it should default to True
        assert physics.normalize is True
        assert abs(physics.compute_sqnorm(x) - 1.0) < 1e-3

    r_tol = 0.05 if not fbp_pseudo_inverse else 0.65
    r = physics.A_adjoint(physics.A(x))
    y = physics.A(r)

    error = torch.linalg.vector_norm(
        physics.A_dagger(y, fbp=fbp_pseudo_inverse) - r
    ) / torch.linalg.vector_norm(r)
    assert (
        error < r_tol
    ), f"error: {error} > {r_tol}, fanbeam={fan_beam}, circle={circle}, fbp_interpolate_boundary={fbp_interpolate_boundary}, normalize={normalize}, adjoint_via_backprop={adjoint_via_backprop}, parallel_computation={parallel_computation}, fbp_pseudo_inverse={fbp_pseudo_inverse}"


@pytest.mark.parametrize(
    "padding", ("valid", "constant", "circular", "reflect", "replicate")
)
def test_downsampling_adjointness(padding, device):
    r"""
    Tests downsampling+blur operator adjointness for various image and filter sizes

    :param device: (torch.device) cpu or cuda:x
    """
    torch.manual_seed(0)

    nchannels = ((1, 1), (3, 1), (3, 3))

    for nchan_im, nchan_filt in nchannels:
        size_im = (
            [nchan_im, 5, 5],
            [nchan_im, 6, 6],
            [nchan_im, 5, 6],
            [nchan_im, 6, 5],
        )
        size_filt = (
            [nchan_filt, 3, 3],
            [nchan_filt, 4, 4],
            [nchan_filt, 3, 4],
            [nchan_filt, 4, 3],
        )

        for sim in size_im:
            for sfil in size_filt:
                x = torch.rand(1, *sim).to(device)
                h = torch.rand(1, *sfil).to(device)

                physics = dinv.physics.Downsampling(
                    sim, filter=h, padding=padding, device=device
                )

                Ax = physics.A(x)
                y = torch.rand_like(Ax)
                Aty = physics.A_adjoint(y)
                Axy = torch.sum(Ax * y)
                Atyx = torch.sum(Aty * x)

                assert torch.abs(Axy - Atyx) < 1e-3


def test_prox_l2_downsampling(device):
    nchannels = ((1, 1), (3, 1), (3, 3))

    for nchan_im, nchan_filt in nchannels:
        size_im = ([nchan_im, 16, 16],)
        filters = ["bicubic", "bilinear", "sinc"]

        paddings = ("circular",)

        for pad in paddings:
            for sim in size_im:
                for h in filters:
                    x = torch.rand(sim)[None].to(device)

                    physics = dinv.physics.Downsampling(
                        sim, filter=h, padding=pad, device=device
                    )

                    y = physics(x)
                    # next we test the speedup formula of prox with fft
                    x_prox1 = physics.prox_l2(
                        physics.A_adjoint(y) * 0.0, y, gamma=1e5, use_fft=True
                    )
                    x_prox2 = physics.prox_l2(
                        physics.A_adjoint(y) * 0.0, y, gamma=1e5, use_fft=False
                    )

                    assert torch.abs(x_prox1 - x_prox2).max() < 1e-2


@pytest.mark.parametrize("imsize", ((8, 16),))  # must be even here
@pytest.mark.parametrize("channels", (1, 2))
@pytest.mark.parametrize("factor", (2, 4))
@pytest.mark.parametrize(
    "downsampling", (dinv.physics.Downsampling, dinv.physics.DownsamplingMatlab)
)
def test_downsampling_imsize(imsize, channels, device, factor, downsampling):
    # Test downsampling can update imsize on the fly
    x = torch.rand(1, channels, *imsize, device=device)
    physics = downsampling(device=device, factor=factor)
    assert physics(x).shape == (1, channels, imsize[0] // factor, imsize[1] // factor)
    assert physics.A_adjoint(x).shape == (
        1,
        channels,
        imsize[0] * factor,
        imsize[1] * factor,
    )
    assert physics.adjointness_test(x) < 1e-3


def test_mri_fft():
    """
    Test that our torch FFT is the same as FastMRI FFT implementation.
    The following 5 functions are taken from
    from https://github.com/facebookresearch/fastMRI/blob/main/fastmri/fftc.py
    """

    def fft2c_new(data: torch.Tensor, norm: str = "ortho") -> torch.Tensor:
        if not data.shape[-1] == 2:
            raise ValueError("Tensor does not have separate complex dim.")

        data = ifftshift(data, dim=[-3, -2])
        data = torch.view_as_real(
            torch.fft.fftn(  # type: ignore
                torch.view_as_complex(data), dim=(-2, -1), norm=norm
            )
        )
        data = fftshift(data, dim=[-3, -2])

        return data

    def roll_one_dim(x: torch.Tensor, shift: int, dim: int) -> torch.Tensor:
        shift = shift % x.size(dim)
        if shift == 0:
            return x

        left = x.narrow(dim, 0, x.size(dim) - shift)
        right = x.narrow(dim, x.size(dim) - shift, shift)

        return torch.cat((right, left), dim=dim)

    def roll(x: torch.Tensor, shift: list[int], dim: list[int]) -> torch.Tensor:
        for s, d in zip(shift, dim, strict=True):
            x = roll_one_dim(x, s, d)

        return x

    def fftshift(x: torch.Tensor, dim: list[int] | None = None) -> torch.Tensor:
        if dim is None:
            # this weird code is necessary for toch.jit.script typing
            dim = [0] * (x.dim())
            for i in range(1, x.dim()):
                dim[i] = i

        # also necessary for torch.jit.script
        shift = [0] * len(dim)
        for i, dim_num in enumerate(dim):
            shift[i] = x.shape[dim_num] // 2

        return roll(x, shift, dim)

    def ifftshift(x: torch.Tensor, dim: list[int] | None = None) -> torch.Tensor:
        if dim is None:
            # this weird code is necessary for toch.jit.script typing
            dim = [0] * (x.dim())
            for i in range(1, x.dim()):
                dim[i] = i

        # also necessary for torch.jit.script
        shift = [0] * len(dim)
        for i, dim_num in enumerate(dim):
            shift[i] = (x.shape[dim_num] + 1) // 2

        return roll(x, shift, dim)

    x = torch.randn(4, 2, 16, 8)  # B,C,H,W

    # Our FFT
    xf1 = MRIMixin.from_torch_complex(MRIMixin.fft(MRIMixin.to_torch_complex(x)))

    # FastMRI FFT
    xf2 = fft2c_new(x.moveaxis(1, -1).contiguous()).moveaxis(-1, 1)

    assert torch.all(xf1 == xf2)


@pytest.fixture
def multispectral_channels():
    return 7


@pytest.mark.parametrize("srf", ("flat", "random", "rec601", "list"))
def test_decolorize(srf, device, imsize, multispectral_channels):
    channels = multispectral_channels
    if srf == "list":
        srf = list(range(channels))
        srf = [s / sum(srf) for s in srf]

    physics = dinv.physics.Decolorize(channels=channels, srf=srf, device=device)
    x = torch.ones((1, channels, *imsize[-2:]), device=device)
    x2 = physics.A_adjoint_A(x)

    assert x2.shape == x.shape
    assert torch.allclose(
        physics.srf.sum(), torch.tensor(1.0, device=device), rtol=1e-3
    )
    assert physics.srf.shape[1] == channels


@pytest.mark.parametrize("shear_dir", ["h", "w"])
@pytest.mark.parametrize("cassi_mode", ["ss", "sd"])
def test_CASSI(shear_dir, imsize, device, multispectral_channels, rng, cassi_mode):
    channels = multispectral_channels

    x = torch.ones(1, channels, *imsize[-2:]).to(device)
    physics = dinv.physics.CompressiveSpectralImaging(
        (channels, *imsize[-2:]),
        mask=None,
        mode=cassi_mode,
        shear_dir=shear_dir,
        device=device,
        rng=rng,
    )
    y = physics(x)
    if cassi_mode == "ss":
        assert y.shape == (x.shape[0], 1, *x.shape[2:])
    elif cassi_mode == "sd":
        if shear_dir == "h":
            assert y.shape == (x.shape[0], 1, x.shape[-2] + channels - 1, x.shape[-1])
        elif shear_dir == "w":
            assert y.shape == (x.shape[0], 1, x.shape[-2], x.shape[-1] + channels - 1)

    x_hat = physics.A_adjoint(y)
    assert x_hat.shape == x.shape


def test_unmixing(device):
    physics = dinv.physics.HyperSpectralUnmixing(
        M=torch.tensor(
            [
                [0.5, 0.5, 0.0],  # yellow endmember
                [0.0, 0.0, 1.0],  # blue endmember
            ],
            device=device,
        ),
        device=device,
    )
    # Image of shape B,C,H,W
    # Image consists of 2 pixels, one yellow and one blue
    y = (
        torch.tensor(
            [
                [1.0, 0.0],
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            device=device,
        )
        .unsqueeze(-1)
        .unsqueeze(0)
    )
    x_hat = physics.A_adjoint(y)

    assert torch.all(x_hat[:, 0].squeeze() == torch.tensor([1.0, 0.0], device=device))
    assert torch.all(x_hat[:, 1].squeeze() == torch.tensor([0.0, 1.0], device=device))


@pytest.mark.parametrize("pattern", list(dinv.physics.Demosaicing.PATTERNS))
def test_demosaicing(pattern, device):
    r"""Each pattern gives a mask that samples exactly one band per pixel, equal to the
    one-hot encoding of the tile repeated over the sensor."""
    H, W = 13, 11  # deliberately not a multiple of the tile size
    physics = dinv.physics.Demosaicing(img_size=(H, W), pattern=pattern, device=device)
    tile = torch.as_tensor(dinv.physics.Demosaicing.PATTERNS[pattern], device=device)
    c = int(tile.max()) + 1
    th, tw = tile.shape

    assert physics.img_size == (c, H, W)
    assert physics.mask.shape == (1, c, H, W)

    layout = tile.repeat((H + th - 1) // th, (W + tw - 1) // tw)[:H, :W]
    for b in range(c):
        assert torch.equal(physics.mask[0, b], (layout == b).float())
    assert torch.equal(physics.mask.sum(dim=1), torch.ones(1, H, W, device=device))

    # forward keeps the sampled entries, adjoint re-applies the mask
    x = torch.randn(1, c, H, W, device=device)
    y = physics(x)
    assert torch.equal(y, x * physics.mask)
    assert torch.equal(physics.A_adjoint(y), y * physics.mask)

    if pattern == "bayer":  # matches the original hand-coded BGGR mask
        mask = torch.zeros(c, H, W, device=device)
        mask[0, 1::2, 1::2] = 1  # red
        mask[1, 0::2, 1::2] = 1  # green
        mask[1, 1::2, 0::2] = 1  # green
        mask[2, 0::2, 0::2] = 1  # blue
        assert torch.equal(physics.mask[0], mask)

    if (
        pattern == "imec_16"
    ):  # matches the mask built by hand in the multispectral example
        mask = torch.zeros(c, H, W, device=device)
        for i in range(4):
            for j in range(4):
                mask[i * 4 + j, i::4, j::4] = 1
        assert torch.equal(physics.mask[0], mask)


def test_demosaicing_custom_pattern(device):
    r"""A custom tile is equivalent to the matching named pattern; invalid inputs raise errors."""
    p1 = dinv.physics.Demosaicing(
        img_size=(4, 6), pattern=[[0, 1], [1, 2]], device=device
    )
    p2 = dinv.physics.Demosaicing(img_size=(4, 6), pattern="rggb", device=device)
    assert torch.equal(p1.mask, p2.mask)

    with pytest.raises(ValueError, match="not implemented"):
        dinv.physics.Demosaicing(
            img_size=(4, 4), pattern="not_a_pattern", device=device
        )
    with pytest.raises(ValueError, match="bands"):
        dinv.physics.Demosaicing(img_size=(4, 4, 4), pattern="imec_16", device=device)
    with pytest.raises(ValueError, match="2D array"):
        dinv.physics.Demosaicing(img_size=(4, 4), pattern=[[0, -1]], device=device)
    with pytest.raises(ValueError, match="non-negative integers"):
        dinv.physics.Demosaicing(img_size=(4, 4), pattern=[[0.5, 1]], device=device)
    with pytest.raises(
        ValueError, match="non-negative integers"
    ):  # 1D float tile: dtype is checked first
        dinv.physics.Demosaicing(img_size=(4, 4), pattern=[0.5, 1], device=device)
    with pytest.raises(
        ValueError, match="2D array"
    ):  # 1D int tile: shape is checked after dtype
        dinv.physics.Demosaicing(img_size=(4, 4), pattern=[0, 1], device=device)
    with pytest.raises(ValueError, match="non-negative integers"):  # complex entries
        dinv.physics.Demosaicing(img_size=(4, 4), pattern=[[1 + 1j, 2]], device=device)
    with pytest.raises(ValueError, match="img_size"):
        dinv.physics.Demosaicing(img_size=(2, 3, 4, 4), device=device)
    with pytest.raises(ValueError, match="never appear"):  # band 1 missing from tile
        dinv.physics.Demosaicing(img_size=(4, 4), pattern=[[0, 2]], device=device)
    with pytest.warns(UserWarning, match="never sampled"):  # image smaller than tile
        dinv.physics.Demosaicing(img_size=(2, 2), pattern="imec_16", device=device)


def test_demosaicing_mul(device):
    r"""Multiplying a Demosaicing with an Inpainting returns an Inpainting with the product mask,
    while user-defined Inpainting subclasses keep their type (as before)."""
    d = dinv.physics.Demosaicing(img_size=(4, 4), pattern="rggb", device=device)
    p = d * d
    assert type(p) is dinv.physics.Inpainting
    assert torch.equal(p.mask, d.mask)
    x = torch.randn(1, 3, 4, 4, device=device)
    assert torch.equal(p(x), d(x))

    mask = torch.ones(1, 3, 4, 4, device=device)
    mask[..., 0, 0] = 0.0
    inp = dinv.physics.Inpainting(img_size=(3, 4, 4), mask=mask, device=device)
    for p in (inp * d, d * inp):
        assert type(p) is dinv.physics.Inpainting
        assert torch.equal(p.mask, mask * d.mask)
        assert torch.equal(p(x), inp.A(d.A(x)))

    # user-defined subclasses of Inpainting keep their type on multiplication
    class MyInpainting(dinv.physics.Inpainting):
        pass

    m1 = MyInpainting(img_size=(3, 4, 4), mask=mask, device=device)
    m2 = MyInpainting(
        img_size=(3, 4, 4), mask=torch.ones(1, 3, 4, 4, device=device), device=device
    )
    assert type(m1 * m2) is MyInpainting


@pytest.mark.parametrize("name", OPERATORS)
def test_operators_differentiability(name, device):
    r"""
    Tests if a forward operator is differentiable (can perform back-propagation)
    with respect to the input and its physics parameters (if they exist and are floating point tensors).

    :param name: operator name (see find_operator)
    :param device: (torch.device) cpu or cuda:x
    :return: asserts differentiability
    """

    physics, imsize, _, dtype, params = find_operator(
        name, device, get_physics_param=True
    )

    if name == "radio":
        dtype = torch.cfloat

    if "composition" in name:
        pytest.skip("Skip composition operators for differentiability test.")

    # Only test for floating point tensor
    valid_dtype = [torch.float16, torch.float32, torch.float64]
    if dtype in valid_dtype:
        # Differentiate w.r.t to input image
        x = torch.randn(imsize, device=device, dtype=dtype).unsqueeze(0)
        y = physics.A(x)
        x_hat = (
            torch.randn(imsize, device=device, dtype=dtype)
            .unsqueeze(0)
            .requires_grad_(True)
        )
        with torch.enable_grad():
            y_hat = physics.A(x_hat)
            if isinstance(y_hat, TensorList):
                for y_hat_item, y_item in zip(y_hat.x, y.x, strict=True):
                    loss = torch.nn.functional.mse_loss(y_hat_item, y_item)
                    loss.backward()
                    assert x_hat.requires_grad == True
                    assert x_hat.grad is not None
                    assert torch.all(~torch.isnan(x_hat.grad))
            else:
                loss = torch.nn.functional.mse_loss(y_hat, y)
                loss.backward()
                assert x_hat.requires_grad == True
                assert x_hat.grad is not None
                assert torch.all(~torch.isnan(x_hat.grad))

        # Differentiate w.r.t to physics parameters
        # if the buffers are not empty (i.e. there is a parameter)
        if len(physics.state_dict()) > 0 and len(params) > 0:
            x = torch.randn(imsize, device=device, dtype=dtype).unsqueeze(0)
            buffers = copy.deepcopy(dict(physics.named_buffers()))
            parameters = {k: v for k, v in buffers.items() if k in params}
            # Set requires grad
            for k, v in parameters.items():
                if v.dtype in valid_dtype:
                    parameters[k] = v.requires_grad_(True)

            with torch.enable_grad():
                y_hat = physics(x, **parameters)
                if isinstance(y_hat, TensorList):
                    for y_hat_item, y_item in zip(y_hat.x, y.x, strict=True):
                        loss = torch.nn.functional.mse_loss(y_hat_item, y_item)
                        loss.backward()

                        for k, v in parameters.items():
                            if v.dtype in valid_dtype:
                                assert v.requires_grad == True
                                assert v.grad is not None
                                assert torch.all(~torch.isnan(v.grad))

                else:
                    loss = torch.nn.functional.mse_loss(y_hat, y)
                    loss.backward()

                    for k, v in parameters.items():
                        if v.dtype in valid_dtype:
                            assert v.requires_grad == True
                            assert v.grad is not None
                            assert torch.all(~torch.isnan(v.grad))


@pytest.mark.parametrize(
    "name", OPERATORS + NONLINEAR_OPERATORS + PHASE_RETRIEVAL_OPERATORS
)
def test_device_consistency(name):
    r"""
    Tests if a physics can be moved properly between devices.

    :param name: operator name (see find_operator)
    :return: asserts
    """

    if "pet_3d" in name:
        pytest.skip("DeepInv does not support 3D PET on CPU")

    def try_find_operator(name):
        physics, imsize, _, dtype = find_operator(name, "cpu")
        return physics, imsize, dtype

    def try_find_nonlinear_operator(name):
        physics, x = find_nonlinear_operator(name, "cpu")
        return physics, x, x[0].dtype if isinstance(x, TensorList) else x.dtype

    def try_find_phase_retrieval_operator(name):
        (
            physics,
            imsize,
        ) = find_phase_retrieval_operator(name, "cpu")
        return physics, imsize, torch.complex64

    for finder in (
        try_find_operator,
        try_find_nonlinear_operator,
        try_find_phase_retrieval_operator,
    ):
        try:
            physics, imsize, dtype = finder(name)
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"Could not find an operator for {name}")

    # The current radio physics depends on torchkbnufft, which seems to be not compatible.
    if "radio" in name:
        pytest.skip(
            "Skip 'radio' operator for device consistency test, since the current implementation depends on torchkbnufft, which seems to be not compatible."
        )
    elif "ultrasound" in name:
        pytest.skip(
            "Skip 'ultrasound' operator for device consistency test as CUDA scatter_add is nondeterministic."
        )
    elif name == "NonCartesianMRI":
        pytest.skip("mri-nufft backend is bound to the construction device.")
    else:
        # Test CPU
        torch.manual_seed(11)
        # For non linear operators
        if not isinstance(imsize, (torch.Tensor, TensorList)):
            x = torch.randn(imsize, device="cpu", dtype=dtype).unsqueeze(0)
        else:
            x = imsize
        y1 = physics.A(x)
        assert y1.device == torch.device("cpu")
        # Move to GPU if cuda is available
        if torch.cuda.is_available():
            torch.manual_seed(11)
            cuda = torch.device("cuda:0")
            physics = physics.to(cuda)
            x = x.to(cuda)
            y2 = physics.A(x)
            assert y2.device == cuda

            # skip denoising that adds random noise in each forward call
            if not isinstance(physics, dinv.physics.Denoising):
                if isinstance(y2, TensorList):
                    for y11, y22 in zip(y1, y2, strict=True):
                        assert torch.linalg.norm(
                            (y11.to(cuda) - y22).ravel()
                        ) < 1e-5 * torch.linalg.norm(y11.ravel())
                else:
                    assert torch.linalg.norm(
                        (y1.to(cuda) - y2).ravel()
                    ) < 1e-5 * torch.linalg.norm(y1.ravel())


def get_all_tensor_attrs(module, prefix=""):
    """
    Get all tensor attributes of a module.
    """
    tensor_attrs = {}

    def full_name(name):
        return f"{prefix}.{name}" if prefix else name

    # Registered parameters
    for name, parameter in module._parameters.items():
        if parameter is not None:
            tensor_attrs[full_name(name)] = parameter

    # Persistent registered buffers
    for name, buffer in module._buffers.items():
        if buffer is not None and name not in module._non_persistent_buffers_set:
            tensor_attrs[full_name(name)] = buffer

    # Unregistered tensor attributes.
    # Including these preserves the test's ability to detect tensors that
    # should potentially have been registered.
    for name, attr in vars(module).items():
        if isinstance(attr, torch.Tensor):
            tensor_attrs[full_name(name)] = attr

    # Recurse through registered submodules
    for name, submodule in module._modules.items():
        if submodule is not None:
            tensor_attrs.update(
                get_all_tensor_attrs(
                    submodule,
                    prefix=full_name(name),
                )
            )

    return tensor_attrs


def test_get_all_tensor_attrs_is_not_vacuous():
    """
    Test that the get_all_tensor_attrs behaves as expected.
    """

    class TestModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("buffer", torch.ones(1))
            self.parameter = torch.nn.Parameter(torch.ones(1))
            self.unregistered_tensor = torch.ones(1)

        @property
        def tensor_property(self):
            return torch.ones(1)

    attrs = get_all_tensor_attrs(TestModule())

    assert set(attrs) == {
        "buffer",
        "parameter",
        "unregistered_tensor",
    }


@pytest.mark.parametrize("name", OPERATORS)
def test_physics_state_dict(name, device, tmp_path):
    r"""
    Tests if the physics state dict is well-behaved.

    :param name: operator name (see find_operator)
    :param device: (torch.device) cpu or cuda:x
    :return: asserts state dict is saved.
    """

    if "ultrasound" in name and str(device).startswith("cuda"):
        pytest.skip("CUDA scatter_add is nondeterministic.")

    physics, imsize, _, dtype = find_operator(name, device)
    if name == "radio":
        dtype = torch.cfloat

    # A cache dir for saving state dict
    cache_dir = tmp_path / "cache_test_physics"
    os.makedirs(cache_dir, exist_ok=True)

    # If the buffers are not empty (i.e. there is a parameter)
    if len(physics.state_dict()) > 0:
        state_dict = physics.state_dict()
        # Check that all tensor attributes are in the state dict
        params = get_all_tensor_attrs(physics)

        assert set(state_dict.keys()) == set(params.keys())
        for k, v in params.items():
            assert torch.allclose(state_dict[k], v)

        # Save the state_dict
        torch.save(state_dict, os.path.join(cache_dir, f"{name}.pt"))

        # Reinitialize the physics
        new_physics, _, _, _ = find_operator(name, device)
        # Change to random parameters

        loaded_state_dict = torch.load(os.path.join(cache_dir, f"{name}.pt"))
        new_physics.load_state_dict(loaded_state_dict)
        new_state_dict = new_physics.state_dict()
        # Check that the state dict are identical
        assert set(state_dict.keys()) == set(new_state_dict.keys())
        for k, v in state_dict.items():
            assert torch.equal(v, new_state_dict[k])

        # Check two physics have the same output
        x = torch.randn(imsize, device=device, dtype=dtype).unsqueeze(0)
        y1 = physics(x)
        y2 = new_physics(x)
        if isinstance(y1, TensorList):
            for y1, y2 in zip(physics(x), new_physics(x), strict=True):
                assert torch.allclose(y1, y2)
        else:
            assert torch.allclose(y1, y2)

        # Remove the cache dir
        shutil.rmtree(cache_dir)


def test_composed_physics(device):
    img_size = (3, 32, 32)
    # First physics
    mask_1 = torch.ones(img_size, device=device).unsqueeze(0)
    mask_1[..., 10:15, 13:17] = 0.0
    physics_1 = dinv.physics.Inpainting(img_size=img_size, mask=mask_1, device=device)
    # Second physics
    mask_2 = torch.ones(img_size, device=device).unsqueeze(0)
    mask_2[..., 5:7, 9:13] = 0.0
    physics_2 = dinv.physics.Inpainting(img_size=img_size, mask=mask_2, device=device)

    composed_physics = physics_1 * physics_2  # physics_1(physics_2(.))
    x = torch.randn(img_size, device=device).unsqueeze(0)
    assert torch.equal(composed_physics.A(x), physics_1.A(physics_2.A(x)))
    assert torch.equal(composed_physics.A(torch.ones_like(x)), mask_1 * mask_2)

    # A blur physics
    physics_3 = dinv.physics.BlurFFT(
        img_size=img_size,
        filter=dinv.physics.functional.bilinear_filter(2.0),
        device=device,
    )

    composed_physics = physics_1 * physics_3
    assert torch.equal(composed_physics.A(x), physics_1.A(physics_3.A(x)))
    assert torch.equal(
        composed_physics.A_adjoint(x), physics_3.A_adjoint(physics_1.A_adjoint(x))
    )

    # Compose with Transform:
    physics = dinv.physics.Blur(
        filter=dinv.physics.functional.bicubic_filter(3.0, device=device), device=device
    )
    T = dinv.transform.Shift()
    T_kwargs = {
        "x_shift": torch.tensor([1], device=device),
        "y_shift": torch.tensor([1], device=device),
    }

    physics_mul = physics * dinv.physics.LinearPhysics(
        A=lambda x: T.inverse(x, **T_kwargs),
        A_adjoint=lambda y: T(y, **T_kwargs),
    )
    rng = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(1, 3, 64, 64, device=device, generator=rng)
    assert torch.allclose(physics_mul.A(x), physics.A(T.inverse(x, **T_kwargs)))
    y = physics_mul.A(x)
    assert torch.allclose(physics_mul.A_adjoint(y), T(physics.A_adjoint(y), **T_kwargs))
    assert torch.allclose(
        physics_mul.A_dagger(y),
        T(physics.A_dagger(y), **T_kwargs),
        atol=1e-4,
        rtol=1e-4,
    )

    # test non-linear physics - checking for possible bugs in noise model
    non_lin_physics = dinv.physics.Physics(
        A=lambda x: x**2, noise_model=dinv.physics.GaussianNoise(0.0)
    )
    p = physics * non_lin_physics

    y_2 = physics(non_lin_physics.A(x))
    assert torch.allclose(y_2, p(x))

    assert isinstance(p.noise_model, dinv.physics.ZeroNoise)
    assert isinstance(p, dinv.physics.Physics) and not isinstance(
        p, dinv.physics.LinearPhysics
    )

    p = non_lin_physics * physics

    y_2 = non_lin_physics.A(physics(x))
    assert torch.allclose(y_2, p(x))
    assert p.noise_model.sigma == 0.0


@pytest.mark.parametrize("name", OPERATORS)
def test_adjoint_autograd(name, device):
    # NOTE: The current implementation of adjoint_function does not support
    # physics that return tensor lists or complex tensors. It also does not
    # support RadioInterferometry although it is not entirely clear why.
    if name in {
        "aliased_pansharpen",
        "pansharpen_valid",
        "pansharpen_circular",
        "pansharpen_reflect",
        "pansharpen_replicate",
        "complex_compressed_sensing",
        "ptychography_linear",
        "radio",
        "radio_weighted",
        "pet_2d",
        "pet_2d_tof",
        "pet_3d",
        "angular_spectrum_propagation",
        "fresnel_propagation",
        "pet_3d_tof",
    }:
        pytest.skip(f"Operator {name} is not supported by adjoint_function.")

    if "ultrasound" in name and str(device).startswith("cuda"):
        pytest.skip("CUDA scatter_add is nondeterministic.")

    physics, imsize, _, dtype = find_operator(name, device)

    x = torch.randn(imsize, device=device, dtype=dtype).unsqueeze(0)
    y = physics.A(x)

    A_adjoint = adjoint_function(physics.A, x.shape, x.device, x.dtype)

    # Compute Df^\top(z) using autograd where f(z) = A^\top z.
    y.requires_grad_()
    z = torch.randn_like(x, device=device, dtype=dtype)
    l = (z * A_adjoint(y)).sum()
    l.backward()
    # \delta y := \delta_y <z, A^\top y> = Az
    delta_y = y.grad
    Az = physics.A(z)
    assert torch.allclose(delta_y, Az, rtol=1e-5)


@pytest.mark.parametrize(
    "name", OPERATORS + NONLINEAR_OPERATORS + PHASE_RETRIEVAL_OPERATORS
)
def test_clone(name, device):
    if name in OPERATORS:
        if "pet" in name:
            pytest.skip("PET operators cannot be cloned due to parallelproj.")
        if name == "NonCartesianMRI":
            pytest.skip("mri-nufft operators cannot be cloned due to finufft.")
        if name == "ultrasound_zea":
            # TODO: remove once zea>=0.1.9 is required (fixed in tue-bmd/zea#698)
            pytest.skip("zea pipelines cannot be cloned due to Keras serialization.")
        physics, imsize, _, dtype = find_operator(name, device)
    elif name in NONLINEAR_OPERATORS:
        if name == "haze":
            pytest.skip(
                "Haze physics takes a TensorList as input, which is not supported by the current test."
            )
        physics, x = find_nonlinear_operator(name, device)
        imsize = x.shape[1:]
        dtype = x.dtype
    elif name in PHASE_RETRIEVAL_OPERATORS:
        physics, imsize = find_phase_retrieval_operator(name, device)
        dtype = torch.complex64

    # Add a dummy parameter used for further testing
    dummy_tensor = torch.randn(
        imsize,
        device=device,
        dtype=dtype,
        generator=torch.Generator(device).manual_seed(0),
    )
    dummy_parameter = torch.nn.Parameter(dummy_tensor)
    physics.register_parameter("dummy", dummy_parameter)

    physics_clone = physics.clone()

    # Test clone type (parent class)
    assert type(physics_clone) == type(physics), "Clone is not of the same type."

    # Check parameters
    parameter_names = set(name for name, _ in physics.named_parameters())
    parameter_names_clone = set(name for name, _ in physics_clone.named_parameters())

    assert parameter_names == parameter_names_clone, "Parameter names do not match."

    for name in parameter_names.intersection(parameter_names_clone):
        param = physics.get_parameter(name)
        param_clone = physics_clone.get_parameter(name)

        # Check that params have been reallocated somewhere else in the memory space
        assert (
            param.data_ptr() != param_clone.data_ptr()
        ), f"Parameter {name} has not been cloned properly."

        # Check that changing one parameter does not change the other
        # NOTE: no_grad is necessary because autograd prevents in-place modifications
        # of leaf variables.
        with torch.no_grad():
            param.fill_(0)
            param_clone.fill_(1)
        assert not torch.allclose(param, param_clone), f"Expected different values"

    # Check buffers
    buffer_names = set(name for name, _ in physics.named_buffers())
    buffer_names_clone = set(name for name, _ in physics_clone.named_buffers())

    assert buffer_names == buffer_names_clone, "Buffer names do not match."

    for name in buffer_names.intersection(buffer_names_clone):
        buffer = physics.get_buffer(name)
        buffer_clone = physics_clone.get_buffer(name)

        # Check that buffers have been reallocated somewhere else in the memory space
        assert (
            buffer.data_ptr() != buffer_clone.data_ptr()
        ), f"Buffer {name} has not been cloned properly."

        # Check that changing one buffer does not change the other
        buffer.fill_(0)
        buffer_clone.fill_(1)
        assert not torch.allclose(buffer, buffer_clone), f"Expected different values"

    # Test that RNGs have been cloned successfully
    rng = getattr(physics, "rng", None)
    rng_clone = getattr(physics_clone, "rng", None)

    assert (rng is not None) == (
        rng_clone is not None
    ), "RNGs are not both set or unset."

    if rng is not None:
        assert torch.all(
            rng.get_state() == rng_clone.get_state()
        ), "RNG state does not match."

        arr = torch.randn(16, device=rng.device, generator=rng)
        arr_clone = torch.randn(16, device=rng_clone.device, generator=rng_clone)
        assert torch.allclose(
            arr, arr_clone
        ), "RNGs do not produce the same random numbers after cloning."

    # Additional tests
    if hasattr(physics, "mask") and physics.mask.dtype != torch.bool:
        # Save original values
        saved_mask = physics.mask
        physics.mask += 7
        physics_clone = physics.clone()
        assert torch.allclose(
            physics_clone.mask, physics.mask
        ), "Mask has not been cloned properly."

        # Restore original values
        physics_clone.mask = saved_mask

    # Test other attributes than parameters and buffers
    attr_name = "img_size"
    is_attr = hasattr(physics, attr_name)
    is_parameter = attr_name in [name for name, _ in physics.named_parameters()]
    is_buffer = attr_name in [name for name, _ in physics.named_buffers()]
    if is_attr and not is_parameter and not is_buffer:
        # Save original values
        attr_val = getattr(physics, attr_name)
        attr_val_clone = getattr(physics_clone, attr_name)

        setattr(physics, attr_name, 42)
        physics_clone = physics.clone()
        assert getattr(physics_clone, attr_name) == getattr(
            physics, attr_name
        ), "Attribute has not been cloned properly."

        # Restore original values
        setattr(physics, attr_name, attr_val)
        setattr(physics_clone, attr_name, attr_val_clone)

    # Save original values
    saved_A = physics.A
    physics.A = lambda *args, **kwargs: "hi"

    x = torch.randn(
        imsize,
        device=device,
        dtype=dtype,
        generator=torch.Generator(device).manual_seed(0),
    ).unsqueeze(0)
    assert physics.A(x) == "hi"
    assert physics_clone.A(x) != "hi"

    # Restore original values
    physics.A = saved_A

    # Check requires_grad in parameters and buffers

    # Use a clone as the base to avoid mutations across different tests as it
    # may happen when modifying parameters and buffers
    physics = physics.clone()

    # with requires_grad = True

    for param in physics.parameters():
        if torch.is_floating_point(param) or torch.is_complex(param):
            param.requires_grad = True

    for buffer in physics.buffers():
        if torch.is_floating_point(buffer) or torch.is_complex(buffer):
            buffer.requires_grad = True

    physics_clone = physics.clone()

    for param in physics_clone.parameters():
        if torch.is_floating_point(param) or torch.is_complex(param):
            assert param.requires_grad, "Cloned parameter does not require grad."

    for buffer in physics_clone.buffers():
        if torch.is_floating_point(buffer) or torch.is_complex(buffer):
            assert buffer.requires_grad, "Cloned buffer does not require grad."

    # check autograd
    for param in physics.parameters():
        if torch.is_floating_point(param):
            l = param.flatten()[0]
            l.backward()
            assert param.grad is not None, "Parameter gradient is None after backward."

    for param in physics_clone.parameters():
        if torch.is_floating_point(param):
            assert param.grad is None, "Cloned parameter should not have a gradient."

    for param in physics.parameters():
        if torch.is_floating_point(param):
            param.grad = None  # Reset gradients

    for param in physics_clone.parameters():
        if torch.is_floating_point(param):
            param.grad = None  # Reset gradients

    for param in physics_clone.parameters():
        if torch.is_floating_point(param):
            l = param.flatten()[0]
            l.backward()
            assert param.grad is not None, "Parameter gradient is None after backward."

    for param in physics.parameters():
        if torch.is_floating_point(param):
            assert param.grad is None, "Original parameter should not have a gradient."

    # with requires_grad = False

    for param in physics.parameters():
        if torch.is_floating_point(param) or torch.is_complex(param):
            param.requires_grad = False

    for buffer in physics.buffers():
        buffer.requires_grad = False

    physics_clone = physics.clone()

    for param in physics_clone.parameters():
        if torch.is_floating_point(param) or torch.is_complex(param):
            assert not param.requires_grad, "Cloned parameter should not require grad."

    for buffer in physics_clone.buffers():
        assert not buffer.requires_grad, "Cloned buffer should not require grad."


def test_physics_warn_extra_kwargs():
    with pytest.warns(
        UserWarning, match="Arguments {'sigma': 0.5} are passed to Denoising"
    ):
        dinv.physics.Denoising(sigma=0.5)


MULTISCALE_EXCLUSION = [
    # NUFFT operator is tied to a fixed image grid, so it cannot be rescaled
    "NonCartesianMRI",
    # three dimensional signals are currently not supported
    "3Ddeblur_valid",
    "3Ddeblur_circular",
    "3DMRI",
    "3DMultiCoilMRI",
    "DynamicMultiCoilMRI",
    "DynamicMultiCoilMRIShift",
    "3DDynamicMultiCoilMRI",
    "pet_3d",
    "pet_3d_tof",
    "3DCryoET",
    "3DCryoET_deformed",
    "3DMissingWedge",
    "DynamicMRI",
    "fast_singlepixel",
    "fast_singlepixel_zig_zag",
    "fast_singlepixel_old_sequency",
    "fast_singlepixel_cake_cutting",
    "fast_singlepixel_xy",
    "ultrasound_planewave",
    "ultrasound_planewave_pulse",
]


@pytest.mark.parametrize(
    "name", [op for op in OPERATORS if op not in MULTISCALE_EXCLUSION]
)
def test_multiscale_coarse_adjointness(name, device):
    if (
        "MRI" in name
        or "cassi" in name
        or "pet_2d" == name
        or "pet_2d_tof" == name
        or "ptychography_linear" == name
        or "hyperspectral_unmixing" == name
        or "composition2" == name
        or "ultrasound_zea" == name
    ):
        physics, imsize, _, dtype = find_operator(name, device)
    else:
        # make sure the imsize is large enough for multi-scale tests
        imsize = (3, 16, 16)
        physics, imsize, _, dtype = find_operator(name, device, imsize=imsize)

    if not isinstance(physics, dinv.physics.LinearPhysics):
        pytest.skip("Skip " + name + " : not LinearPhysics")

    p_coarse = dinv.physics.to_multiscale(
        physics, imsize, factors=(2,), device=device, dtype=dtype
    )
    p_coarse.set_scale(1)

    assert isinstance(
        p_coarse, dinv.physics.LinearPhysics
    ), "Coarse physics is not LinearPhysics despite base physics being LinearPhysics"

    x = torch.rand(imsize, device=device, dtype=dtype).unsqueeze(0)
    x_coarse = p_coarse.downsample(x)

    error = p_coarse.adjointness_test(x_coarse).abs()
    assert error < 0.01  # 1% error


@pytest.mark.parametrize(
    "name", [op for op in OPERATORS if op not in MULTISCALE_EXCLUSION]
)
def test_multiscale_A_adjoint_A(name, device):
    if (
        "MRI" in name
        or "cassi" in name
        or "pet_2d" == name
        or "pet_2d_tof" == name
        or "ptychography_linear" == name
        or "hyperspectral_unmixing" == name
        or "composition2" == name
        or "ultrasound_zea" == name
    ):
        physics, imsize, _, dtype = find_operator(name, device)
    else:
        # make sure the imsize is large enough for multi-scale tests
        imsize = (3, 16, 16)
        physics, imsize, _, dtype = find_operator(name, device, imsize=imsize)

    if not isinstance(physics, dinv.physics.LinearPhysics):
        pytest.skip("Skip " + name + " : not LinearPhysics")

    p_coarse = dinv.physics.to_multiscale(
        physics, imsize, factors=(2,), device=device, dtype=dtype
    )
    p_coarse.set_scale(1)

    assert isinstance(
        p_coarse, dinv.physics.LinearPhysics
    ), "Coarse physics is not LinearPhysics despite base physics being LinearPhysics"

    x = torch.rand(imsize, device=device, dtype=dtype).unsqueeze(0)
    x_coarse = p_coarse.downsample(x)

    A = p_coarse.A
    A_adj = p_coarse.A_adjoint
    A_adj_A = p_coarse.A_adjoint_A

    def op_cmp(xc):
        return A_adj(A(xc)) - A_adj_A(xc)

    physics_cmp = dinv.physics.LinearPhysics(
        img_size=imsize, A=op_cmp, A_adjoint=op_cmp
    )

    error = physics_cmp.compute_sqnorm(x_coarse).abs()
    assert error < 0.2


def test_automatic_A_adjoint(device):
    x = torch.randn((2, 3, 8, 8), device=device)
    physics = dinv.physics.LinearPhysics(
        A=lambda x: x.mean(dim=1, keepdim=True), img_size=(3, 8, 8)
    )

    y = physics(x)
    x_adj = physics.A_adjoint(y)
    assert x_adj.shape == x.shape, "A_adjoint shape mismatch."
    assert (
        physics.adjointness_test(x) < 1e-4
    ), "Adjointness test failed for LinearPhysics with automatic A_adjoint."

    # test decomposable physics
    physics = dinv.physics.DecomposablePhysics(
        V_adjoint=lambda s: s.mean(dim=1, keepdim=True), img_size=(3, 8, 8)
    )

    y = physics(x)
    x_adj = physics.A_adjoint(y)

    assert torch.allclose(
        physics.U(x), physics.U_adjoint(x)
    ), "U and U_adjoint should be identity if not provided."
    assert torch.allclose(physics.U(x), x), "U should be identity if not provided."
    assert x_adj.shape == x.shape, "A_adjoint shape mismatch for DecomposablePhysics."
    assert (
        physics.adjointness_test(x) < 1e-4
    ), "Adjointness test failed for DecomposablePhysics with automatic A_adjoint."

    physics = dinv.physics.DecomposablePhysics(
        U=lambda x: x.mean(dim=1, keepdim=True), img_size=(3, 8, 8)
    )

    y = physics(x)
    x_adj = physics.A_adjoint(y)

    assert torch.allclose(
        physics.V(x), physics.V_adjoint(x)
    ), "V and V_adjoint should be identity if not provided."
    assert torch.allclose(physics.V(x), x), "V should be identity if not provided."
    assert x_adj.shape == x.shape, "A_adjoint shape mismatch for DecomposablePhysics."
    assert (
        physics.adjointness_test(x) < 1e-4
    ), "Adjointness test failed for DecomposablePhysics with automatic A_adjoint."


def test_separate_noise_models():
    physics1 = dinv.physics.Denoising()
    physics2 = dinv.physics.Denoising()
    assert id(physics1.noise_model) != id(
        physics2.noise_model
    ), "Expected distinct noise models for the distinct physics"
    assert isinstance(
        physics1.noise_model, dinv.physics.GaussianNoise
    ), f"Expected the default noise model to be GaussianNoise, got {type(physics1.noise_model).__name__}"
    sigma1 = physics1.noise_model.sigma
    sigma2 = physics2.noise_model.sigma
    sigma1_new = sigma2 + 1
    assert (
        sigma1_new != sigma2
    ), "Expected a standard deviation different from that of physics2"
    physics1.update(sigma=sigma1_new)
    assert (
        physics2.noise_model.sigma == sigma2
    ), "Expected physics2 to be unchanged after updating physics1"


@pytest.mark.parametrize("wavenumber", [21.55])
@pytest.mark.parametrize("contrast", [0.1, 1.0])
@pytest.mark.parametrize("wave_type", ["circular_wave", "plane_wave"])
def test_scattering_mie(device, wavenumber, contrast, wave_type):
    r"""
    This test uses the closed-form Mie theory solution for computing the total
    field of a single cylinder to validate our Scattering physics implementation.

    See https://opg.optica.org/oe/viewmedia.cfm?uri=oe-25-18-21786&html=true for more details.

    We limit the number of tests, since this is a rather long test
    """
    try:
        import scipy  # noqa: F401
    except ImportError:
        pytest.skip("Scipy is required for this test.")

    # skip if windows
    if os.name == "nt":
        pytest.skip("Scipy's special functions are not well supported on Windows.")

    wavenumber = torch.tensor([wavenumber])
    cylinder_contrast = contrast
    cylinder_radius = 0.25
    pixels = 64
    dtype = torch.complex128
    angles = 4
    radius_tx = 1.0

    transmitters, receivers = dinv.physics.scattering.circular_sensors(
        angles, radius=radius_tx, device=device
    )

    physics = dinv.physics.Scattering(
        img_width=pixels,
        device=device,
        background_wavenumber=wavenumber,
        wave_type=wave_type,
        transmitters=transmitters,
        receivers=receivers,
        verbose=True,
    )

    # test adjointness of the born sub-operator
    assert (
        physics.born_operator.adjointness_test(
            torch.ones((1, 1, pixels, pixels), device=device, dtype=dtype)
        ).abs()
        < 1e-4
    ), "Adjointness test failed for the Born sub-operator of the Scattering physics."

    n_coeffs = 55

    total_field_mie, incident_field_mie = dinv.physics.scattering.mie_theory(
        wavenumber,
        cylinder_radius,
        cylinder_contrast,
        pixels,
        wave_type=wave_type,
        angles=torch.linspace(0, 2 * torch.pi, angles + 1, device=device)[:-1],
        dtype=dtype,
        device=device,
        n_coeffs=n_coeffs,
        transmitter_radius=radius_tx,
    )

    # create cylinder contrast
    x = torch.zeros((pixels, pixels), device=device, dtype=dtype)
    yy, xx = torch.meshgrid(
        torch.linspace(-0.5, 0.5, pixels, device=device),
        torch.linspace(-0.5, 0.5, pixels, device=device),
        indexing="ij",
    )
    r = torch.sqrt(xx**2 + yy**2)
    x[r <= cylinder_radius] = cylinder_contrast
    x = x.unsqueeze(0).unsqueeze(0)

    total_field = physics.compute_total_field(x)
    incident_field = physics.incident_field

    assert (
        incident_field - incident_field_mie
    ).abs().mean() < 1e-3, "theoretical and empirical incident fields do not match"
    assert (
        total_field - total_field_mie
    ).abs().mean() < 1e-1, "theoretical and empirical total fields do not match"


def test_squared_or_non_squared_norms(device):
    name = "fftdeblur"
    physics, imsize, _, dtype = find_operator(name, device)
    rng = torch.Generator(device)
    x = torch.randn(imsize, device=device, dtype=dtype, generator=rng).unsqueeze(0)
    sqnorm1 = physics.compute_sqnorm(x, max_iter=1000, tol=1e-9)
    norm = physics.compute_norm(x, max_iter=1000, tol=1e-9, squared=False)

    with pytest.warns(DeprecationWarning, match="compute_sqnorm"):
        sqnorm2 = physics.compute_norm(x, max_iter=1000, tol=1e-9, squared=True)

    assert torch.allclose(sqnorm1, sqnorm2, rtol=1e-4), "squared norms do not match"
    assert torch.allclose(sqnorm1, norm**2, rtol=1e-4), "norms do not match"


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("n_channels", [1, 3])
@pytest.mark.parametrize("img_size", [(32, 32), (33, 33), (32, 33)])
@pytest.mark.parametrize("patch_size", [8, 9, (8, 9)])
@pytest.mark.parametrize("stride", [4, 5, (4, 5)])
@pytest.mark.parametrize("psf_size", [(5, 5), (6, 6), (5, 6)])
@pytest.mark.parametrize("use_fft", [False, True])
@pytest.mark.parametrize("mask_first", [False, True])
@pytest.mark.parametrize("blending_mode", ["bump", "linear"])
def test_tiled_product_physics_adjointness(
    batch_size,
    n_channels,
    img_size,
    patch_size,
    psf_size,
    stride,
    use_fft,
    mask_first,
    blending_mode,
    device,
):
    from deepinv.physics.blur import TiledSpaceVaryingBlur

    x = torch.randn(batch_size, n_channels, *img_size).to(device)

    n_filters = TiledSpaceVaryingBlur.num_filters(
        img_size=img_size, patch_size=patch_size, stride=stride
    )
    h = torch.rand(1, n_channels, n_filters[0] * n_filters[1], *psf_size).to(device)

    physics = TiledSpaceVaryingBlur(
        filters=h,
        patch_size=patch_size,
        stride=stride,
        use_fft=use_fft,
        mask_first=mask_first,
        blending_mode=blending_mode,
        device=device,
    )

    Ax = physics.A(x)
    y = torch.randn_like(Ax)
    Aty = physics.A_adjoint(y)
    # Lower a bit the tolerence on Windows. It seems that there is a small numerical error on Windows
    is_windows = os.name == "nt"
    tol = 1e-2 if is_windows else 5e-3
    lhs = torch.sum(Ax * y)
    rhs = torch.sum(Aty * x)
    assert torch.allclose(lhs, rhs, rtol=tol, atol=5e-4)


@pytest.mark.parametrize("name", ["ultrasound_planewave", "ultrasound_planewave_pulse"])
def test_ultrasound_planewave(name, device):
    """Ultrasound AtA recovers peaks"""
    physics, imsize, _, _ = find_operator(name, device)
    x = torch.zeros(1, *imsize, device=device)
    x[0, 0, imsize[1] // 2, imsize[2] // 2] = 1.0
    peak = torch.unravel_index(
        physics.A_adjoint(physics.A(x))[0, 0].abs().argmax(), imsize[1:]
    )
    assert abs(peak[0] - imsize[1] // 2) <= 1 and abs(peak[1] - imsize[2] // 2) <= 1

    # Test physics updates angles and t0
    assert physics.t0.tolist() == [0.0, 0.0, 0.0]
    angles_new = physics.angles[[0, 1]]
    physics.update(angles=angles_new)
    assert torch.all(physics.angles == angles_new)
    assert physics.t0.tolist() == [0.0, 0.0]


def zea_ultrasound_setup(device="cpu", img_size=(2, 16, 16), enable_pfield=False):
    r"""
    Small zea ultrasound acquisition (16 elements, 4 transmits) and DAS pipeline for
    testing :class:`deepinv.physics.UltrasoundWithZea`.

    :param device: device of the zea pipeline.
    :param tuple img_size: beamformed image size ``(2, Z, X)`` (IQ image).
    :param bool enable_pfield: whether the beamformer weights pixels by the pressure field.
    :return: ``(pipeline, parameters)``, a zea DAS pipeline and its ``zea.Parameters``.
    """
    os.environ.setdefault("KERAS_BACKEND", "torch")
    zea = pytest.importorskip(
        "zea", reason="This test requires zea. Install with `pip install zea`."
    )
    if __import__("keras").backend.backend() != "torch":
        pytest.skip("UltrasoundWithZea requires the torch backend of zea")
    from zea.beamform.delays import compute_t0_delays_planewave
    from zea.ops import Beamform, Demodulate, Downsample

    n_el, n_tx, center_frequency = 16, 4, 5e6
    probe_geometry = np.stack(
        [np.linspace(-4e-3, 4e-3, n_el), np.zeros(n_el), np.zeros(n_el)], axis=1
    )
    angles = np.linspace(-10, 10, n_tx) * np.pi / 180
    params = zea.Parameters(
        probe_geometry=probe_geometry,
        element_width=8e-3 / (n_el - 1),
        center_frequency=center_frequency,
        sampling_frequency=4 * center_frequency,
        sound_speed=1540.0,
        n_ax=256,
        n_el=n_el,
        n_ch=1,
        n_tx=n_tx,
        polar_angles=angles,
        t0_delays=compute_t0_delays_planewave(probe_geometry, angles, 1540.0),
        tx_apodizations=np.ones((n_tx, n_el)),
        focus_distances=np.full(n_tx, np.inf),
        initial_times=np.zeros(n_tx),
        transmit_origins=np.zeros((n_tx, 3)),
        xlims=(-4e-3, 4e-3),
        zlims=(2e-3, 8e-3),
        grid_size_z=img_size[-2],
        grid_size_x=img_size[-1],
    )
    pipeline = zea.Pipeline(
        [
            Demodulate(),
            Downsample(factor=2),
            Beamform(beamformer="delay_and_sum", enable_pfield=enable_pfield),
        ],
        jit_options=None,
        device=str(device),
    )
    return pipeline, params


@pytest.mark.parametrize(
    "scheme, expected",
    [
        ("dose_symmetric", [4, 2, 0, 1, 3]),
        ("bidirectional", [4, 3, 0, 1, 2]),
        ("unidirectional", [0, 1, 2, 3, 4]),
    ],
)
def test_cryo_et_acquisition_order(scheme, expected):
    angles = torch.tensor([-6.0, -3.0, 0.0, 3.0, 6.0])
    order = dinv.physics.functional.tilt_acquisition_order(
        angles, scheme=scheme, group_size=1
    )
    assert order.tolist() == expected

    # with groups of 2: 0, 3, 6, -3, -6
    order = dinv.physics.functional.tilt_acquisition_order(angles, group_size=2)
    assert order.tolist() == [4, 3, 0, 1, 2]


def test_cryo_et_exposure_and_background(device):
    physics = dinv.physics.CryoET(
        img_size=(4, 8, 8),
        angles=torch.tensor([-6.0, -3.0, 0.0, 3.0, 6.0]),
        dose_per_tilt=2.0,
        tilt_scheme="dose_symmetric",
        dose_symmetric_group=1,
        background=1.0,
        ice_thickness=0.0,
        pixel_size=5.0,
        device=device,
    )
    # accumulated exposure at the middle of each tilt
    expected = torch.tensor([[9.0, 5.0, 1.0, 3.0, 7.0]], device=device)
    assert torch.allclose(physics.accumulated_exposure(), expected)
    assert torch.allclose(
        physics.electrons_per_pixel, torch.tensor(50.0, device=device)
    )

    x = torch.zeros(1, 1, 4, 8, 8, device=device)
    y = physics(x)
    assert torch.allclose(y, torch.ones_like(y))
    assert torch.allclose(physics.remove_background(y), torch.zeros_like(y))

    # thicker path at high tilt attenuates the signal
    physics.update_parameters(ice_thickness=torch.tensor(1000.0, device=device))
    w = physics.tilt_weights()[0]
    assert w[2] > w[1] > w[0]


def test_cryo_et_geometry(device):
    D = H = W = 32
    zz, yy, xx = torch.meshgrid(
        *[torch.arange(n, device=device) - (n - 1) / 2 for n in (D, H, W)],
        indexing="ij",
    )
    p0 = torch.tensor([3.0, -4.0, 6.0], device=device)  # (x, y, z)
    x = torch.exp(-((xx - p0[0]) ** 2 + (yy - p0[1]) ** 2 + (zz - p0[2]) ** 2) / 2)[
        None, None
    ]
    theta = 25.0
    shift3 = torch.tensor([1.0, -2.0, 1.5], device=device)  # (dz, dy, dx)
    shift2 = torch.tensor([[1.5, -2.0]], device=device)  # (dy, dx)
    physics = dinv.physics.CryoET(
        img_size=(D, H, W),
        angles=torch.tensor([theta]),
        ctf=False,
        dose_weighting=False,
        ice_thickness=0.0,
        volume_shift=shift3,
        projection_shift=shift2,
        device=device,
    )
    y = physics.A(x)[0, 0, 0]
    coords_x = torch.arange(W, device=device) - (W - 1) / 2
    coords_y = torch.arange(H, device=device) - (H - 1) / 2
    cx = (y.sum(0) * coords_x).sum() / y.sum()
    cy = (y.sum(1) * coords_y).sum() / y.sum()

    p1 = p0 + shift3.flip(0)
    t = math.radians(theta)
    expected_x = math.cos(t) * p1[0] + math.sin(t) * p1[2] + shift2[0, 1]
    expected_y = p1[1] + shift2[0, 0]
    assert torch.allclose(cx, expected_x, atol=0.05)
    assert torch.allclose(cy, expected_y, atol=0.05)


def test_cryo_et_defocus_planes(device):
    D, H, W = 16, 16, 16
    x = torch.zeros(1, 1, D, H, W, device=device)
    x[0, 0, D // 2 + 5, H // 2, W // 2] = 1.0  # point at height 5.5 voxels
    common = dict(
        img_size=(D, H, W),
        angles=torch.tensor([0.0]),
        pixel_size=5.0,
        dose_weighting=False,
        ice_thickness=0.0,
        depth_padding=0,
        device=device,
    )
    # one depth slab per sample is equivalent to the defocus at the height of the point
    y_planes = dinv.physics.CryoET(defocus=2.0, n_defocus_planes=D, **common).A(x)
    y_shift = dinv.physics.CryoET(defocus=2.0 + 5.5 * 5e-4, **common).A(x)
    y_thin = dinv.physics.CryoET(defocus=2.0, **common).A(x)
    assert torch.allclose(y_planes, y_shift, atol=1e-5)
    assert not torch.allclose(y_planes, y_thin, atol=1e-5)


def test_cryo_et_fft_padding(device):
    D, H, W = 8, 32, 32
    x = torch.zeros(1, 1, D, H, W, device=device)
    x[0, 0, D // 2, H // 2, 1] = 1.0  # point close to the left border
    common = dict(
        img_size=(D, H, W),
        angles=torch.tensor([0.0]),
        pixel_size=4.0,
        defocus=4.0,
        dose_weighting=False,
        ice_thickness=0.0,
        device=device,
    )
    physics = dinv.physics.CryoET(**common)
    pad = physics._fft_pad()
    assert pad > 0
    # reference: larger detector, cropped to the field of view
    ref = dinv.physics.CryoET(detector_size=(H + 4 * pad, W + 4 * pad), **common).A(x)
    ref = ref[..., 2 * pad : 2 * pad + H, 2 * pad : 2 * pad + W]
    rel = lambda y: ((y - ref).norm() / ref.norm()).item()
    # without padding, the CTF wraps around to the right border
    assert rel(physics.A(x)) < 0.05
    assert rel(dinv.physics.CryoET(fft_padding=False, **common).A(x)) > 0.1


def test_cryo_et_fbp(device):
    D, H, W = 16, 24, 24
    zz, yy, xx = torch.meshgrid(
        *[torch.arange(n, device=device) - (n - 1) / 2 for n in (D, H, W)],
        indexing="ij",
    )
    x = ((zz**2 + yy**2 + (xx - 3) ** 2) < 16).float()[None, None]
    corr = lambda a, b: torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]

    physics = dinv.physics.CryoET(
        img_size=(D, H, W),
        angles=61,
        angle_range=(-90, 90),
        ctf=False,
        dose_weighting=False,
        ice_thickness=0.0,
        device=device,
    )
    assert corr(physics.A_dagger(physics.A(x), fbp=True), x) > 0.95

    # with CTF, phase flipping restores the contrast
    physics = dinv.physics.CryoET(
        img_size=(D, H, W), angles=41, pixel_size=8.0, defocus=2.5, device=device
    )
    y = physics.A(x)
    assert corr(physics.fbp(y, phase_flip=False), x) < 0
    assert corr(physics.fbp(y, phase_flip=True), x) > 0.5


@pytest.mark.parametrize("padding_factor", [1, 2])
def test_missing_wedge(padding_factor, device):
    physics = dinv.physics.MissingWedge(
        img_size=(12, 14, 16),
        angle_range=(-72, 48),
        padding_factor=padding_factor,
        device=device,
    )
    x = torch.randn(2, 1, 12, 14, 16, device=device)
    assert physics.adjointness_test(x) < 1e-5
    if padding_factor == 1:  # orthogonal projection
        assert torch.allclose(physics.A(physics.A(x)), physics.A(x), atol=1e-5)
    # Hermitian-symmetric mask: the output is real and the mask is invariant to k -> -k
    mask = physics.mask
    reflected = torch.roll(torch.flip(mask, (0, 1, 2)), (1, 1, 1), (0, 1, 2))
    assert torch.equal(mask, reflected)


def test_missing_wedge_orientation(device):
    # the tomogram reconstructed by the cryo-ET operator must lie in the missing-wedge mask built from the same tilt range
    shape = (16, 24, 24)
    angles = torch.arange(-72.0, 49.0, 3.0)
    cryoet = dinv.physics.CryoET(
        img_size=shape,
        angles=angles,
        ctf=False,
        dose_weighting=False,
        ice_thickness=0.0,
        device=device,
    )
    x = torch.randn(1, 1, *shape, generator=torch.Generator().manual_seed(0)).to(device)
    energy = torch.fft.fftn(cryoet.fbp(cryoet.A(x))[0, 0]).abs() ** 2
    inside = (
        lambda r: (
            energy
            * dinv.physics.functional.missing_wedge_mask(
                shape, r, spherical_support=False, device=device
            )
        ).sum()
        / energy.sum()
    )
    assert inside((-72, 48)) > 0.9
    assert inside((-72, 48)) > inside((-48, 72)) + 0.1
