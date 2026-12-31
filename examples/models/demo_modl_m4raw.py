"""
Reconstruct four-coil T2 brain MRI with pretrained MoDL
=======================================================

:class:`MoDL <deepinv.models.MoDL>` :footcite:p:`aggarwal2018modl` alternates
a learned denoiser with a data consistency step. We use a three-cascade
checkpoint trained with DeepInverse on low-field T2 brain scans from
M4Raw :footcite:p:`lyu2023m4raw`. We reconstruct one
validation slice and compare its magnitude with zero-filled root-sum-of-squares
(RSS) reconstruction.
"""

# %%

# sphinx_gallery_tags = ["MRI"]

import h5py
import numpy as np
import torch

import deepinv as dinv

device = dinv.utils.get_device()

# %%
# Retrospectively sample a 0.3 T acquisition
# ------------------------------------------
# Download one first-repetition T2 scan (12 MB) from
# `M4Raw <https://huggingface.co/datasets/mylyu/M4Raw_brain>`_
# (Lyu et al., CC BY 4.0). The stored RSS image is a noisy reference.
scan = 2022061203
index = 9
url = (
    "https://huggingface.co/datasets/mylyu/M4Raw_brain/resolve/"
    f"46cb84455c0d6653b3b4afe27d56b10fbd4cd424/multicoil_val/{scan}_T201.h5"
)
with h5py.File(dinv.utils.load_url(url), "r") as source:
    raw = source["kspace"][index]
    target = torch.from_numpy(source["reconstruction_rss"][index])[None, None]

# %%
# This scan has 195 acquired phase-encoding columns in a 256-column array.
# Exclude the padding. Keep 24 central columns and 25 random outer columns
# for an acceleration of 195 / 49 ≈ 3.98 relative to the available data.
rng = np.random.default_rng(np.random.SeedSequence([42, scan, index]))
available = np.flatnonzero(np.any(raw != 0, axis=(0, 1)))
center = np.arange(116, 140)
outer = rng.choice(np.setdiff1d(available, center), 25, replace=False)
mask = torch.zeros(raw.shape[-2:])
mask[:, np.r_[center, outer]] = 1
measured = torch.from_numpy(raw) * mask

# %%
# Calibrate from measured data
# ----------------------------
# Match training by applying a Hann window to the central 24 × 24 square.
# The centered orthonormal inverse FFT gives one low-resolution image per
# coil. Normalize the coils together at each pixel to estimate sensitivities.
window = torch.hann_window(24, periodic=False)
calibration = torch.zeros_like(measured)
patch = slice(116, 140)
calibration[:, patch, patch] = measured[:, patch, patch] * torch.outer(window, window)
low = dinv.physics.MultiCoilMRI.ifft(calibration)
rss = torch.linalg.vector_norm(low, dim=0).clamp_min(1e-8)
maps = low / rss

# %%
# Divide by the peak calibration RSS for this slice. The network expects
# real and imaginary parts in separate channels, with shape (B, 2, coils, H, W).
scale = rss.max()
y = dinv.physics.MultiCoilMRI.from_torch_complex(measured[None] / scale).to(device)
physics = dinv.physics.MultiCoilMRI(
    mask=mask, coil_maps=maps[None], device=device, max_iter=30, tol=1e-5
)

# %%
# Compare both reconstructions in the original intensity units
# ------------------------------------------------------------
# The checkpoint uses denoising before data consistency in every cascade.
# Multiply both magnitude images by the same scale before scoring them.
model = dinv.models.MoDL(
    pretrained="m4raw_t2_multicoil_r4", apply_denoiser_first=True
).to(device)
with torch.no_grad():
    estimate = torch.linalg.vector_norm(model(y, physics), dim=1, keepdim=True).cpu()
    zero_fill = physics.A_adjoint(y, rss=True).cpu()
estimate *= scale
zero_fill *= scale

# %%
# Use the reference peak for both PSNR values and a shared display range.
# These scores describe this slice only.
psnr = dinv.metric.PSNR(max_pixel=None)
rss_db = psnr(zero_fill, target).item()
modl_db = psnr(estimate, target).item()
print(f"Zero-filled RSS {rss_db:.2f} dB")
print(f"MoDL {modl_db:.2f} dB")
dinv.utils.plot(
    [image / target.max() for image in (zero_fill, estimate, target)],
    titles=["Zero-filled RSS", "MoDL", "Reference RSS"],
    subtitles=[f"PSNR {rss_db:.2f} dB", f"PSNR {modl_db:.2f} dB", ""],
    rescale_mode=None,
    figsize=(10, 4),
)

# %%
# :References:
#
# .. footbibliography::
