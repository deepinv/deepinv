r"""
Plug-and-play reconstruction of CT with LPN
================================================================

This example shows how to reconstruct a LoDoPaB CT image using plug-and-play
ADMM with a pretrained Learned Proximal Network (LPN)
:footcite:p:`fang2024whats,hertrich2026learning`. We use 60 projection angles
and Gaussian measurement noise.

.. note::

    On first use, the official test archive requires a 1.6 GB download. Only
    its first HDF5 batch is extracted. To reuse existing data, put
    ``ground_truth_test_000.hdf5`` under ``get_cache_home()/datasets/LoDoPaB``.
"""

# sphinx_gallery_tags = ["Tomography"]

from zipfile import ZipFile

import h5py
import torch

import deepinv as dinv
from deepinv.datasets.utils import download_archive

# %%
# Load a LoDoPaB test image.
torch.manual_seed(0)
device = dinv.utils.get_device()
data_dir = dinv.utils.get_cache_home() / "datasets" / "LoDoPaB"
image_path = data_dir / "ground_truth_test_000.hdf5"
if not image_path.exists():
    archive_path = data_dir / "ground_truth_test.zip"
    download_archive(
        "https://zenodo.org/records/3384092/files/ground_truth_test.zip?download=1",
        archive_path,
    )
    with ZipFile(archive_path) as archive:
        archive.extract(image_path.name, data_dir)
with h5py.File(image_path, "r") as dataset:
    x = torch.from_numpy(dataset["data"][0]).unsqueeze(0).unsqueeze(0).to(device)

# %%
# Define the tomography operator with boundary interpolation for filtered backprojection.
physics = dinv.physics.Tomography(
    angles=60,
    img_width=x.shape[-1],
    circle=False,
    normalize=False,
    fbp_interpolate_boundary=True,
    noise_model=dinv.physics.GaussianNoise(sigma=0.7),
    device=device,
)
lpn = dinv.models.LPN(pretrained="ct", device=device)
max_iter = 100 if torch.cuda.is_available() else 20
reconstructor = dinv.optim.ADMM(
    data_fidelity=dinv.optim.L2(),
    prior=dinv.optim.PnP(denoiser=lpn),
    stepsize=0.02,
    sigma_denoiser=0.1,
    max_iter=max_iter,
    early_stop=True,
)

# %%
# sigma_denoiser is accepted for compatibility; this checkpoint has fixed strength.
with torch.no_grad():
    y = physics(x)
    fbp = physics.fbp(y)
    reconstructed = reconstructor(y, physics, init=(fbp, torch.zeros_like(fbp)))
psnr = dinv.metric.PSNR(max_pixel=None)
print(f"FBP PSNR: {psnr(fbp, x).item():.2f} dB")
print(f"LPN PnP PSNR: {psnr(reconstructed, x).item():.2f} dB")
dinv.utils.plot(
    {"Ground truth": x, "FBP": fbp, "LPN PnP": reconstructed},
    rescale_mode="clip",
)

# %%
# :References:
#
# .. footbibliography::
