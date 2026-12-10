r"""
Cryo-electron tomography of experimental data
=============================================

Reconstruct an experimental cryo-electron tomography (cryo-ET) tilt series with the weighted back-projection (WBP), the pretrained network CryoLithe :footcite:p:`kishore2025cryolithe` and the self-supervised method Icecream :footcite:p:`kishore2026icecream`.

The aligned tilt series (EMPIAR-11830) has 41 tilts of size :math:`1024 \times 1024` with pixel size 7.84 Å, acquired in :math:`[-72^\circ, 48^\circ]`.
It is downloaded (172 MB) from the `CryoLithe training dataset <https://huggingface.co/datasets/sada-group/CryoLithe-training-dataset>`_.
See :ref:`sphx_glr_auto_examples_physics_demo_cryo_et.py` for the simulation of tilt series.
"""

# %%

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

import deepinv as dinv

device = dinv.utils.get_device()
# 3D grid sampling backward is not implemented on MPS
physics_device = torch.device("cpu") if device.type == "mps" else device
torch.manual_seed(0)

# %%
# Load and display real data
# --------------------------
#
# The aligned tilt series is stored as an MRC file: a 1024-byte header, containing the size and the data type, followed by an extended header and the data.
# The data is downloaded from the Hugging Face and is about 172 MB. The angles are stored in a text file. We read it with NumPy.
# Tilts are stored as `(B, C, N, H, W)` with the tilt axis along `H`, as in :class:`deepinv.physics.CryoET`.
#
# The tilt series comes from EMPIAR-11830 :footcite:p:`kelley2024visual`, a large-scale *in situ* cryo-ET dataset of the unicellular green alga *Chlamydomonas reinhardtii*, a model organism for photosynthesis and cilia.
# Frozen cells were thinned into lamellae by cryo-plasma focused ion beam (FIB) milling, so that the tomogram shows the native interior of a cell. The stacks of parallel membranes are likely chloroplast thylakoids, and the dense dots macromolecular complexes such as ribosomes.
# The tilt series was recorded with a pixel size of 1.96 Å and binned by 4.

repo = dict(repo_id="sada-group/CryoLithe-training-dataset", repo_type="dataset")
name = "empiar-11830/tomo_001/{}_06022023_BrnoKrios_Arctis_xe_Position_70.{}"
tilt_path = hf_hub_download(filename=name.format("tilt_series", "mrc"), **repo)
angles_path = hf_hub_download(filename=name.format("angles", "tlt"), **repo)

header = np.fromfile(tilt_path, dtype=np.int32, count=256)
nx, ny, nz, mode = header[:4]
dtype = {0: np.int8, 1: np.int16, 2: np.float32, 6: np.uint16, 12: np.float16}[mode]
data = np.fromfile(tilt_path, dtype=dtype, offset=1024 + header[23])
tilts = torch.from_numpy(data.reshape(nz, ny, nx).astype(np.float32))[None, None]
angles = torch.from_numpy(np.loadtxt(angles_path).astype(np.float32))
pixel_size = 7.84  # Å

# Display video of the tilt series
dinv.utils.plot_videos(
    tilts.cpu(),
    time_dim=2,
    titles=[f"tilt {angle:.0f}°" for angle in angles.cpu()],
    figsize=(5, 5),
    display=True,
)

# %%
# Weighted backprojection
# ------------------------

# Normalize the tilts by their mean, to remove the factors :math:`s_i` in the weak-phase approximation :math:`I_i = s_i (1 + h_i * P_{\theta_i} x)`.
# We bin the tilts in order to reduce the computational cost and improve the signal-to-noise ratio.
y_full = tilts / tilts.mean(dim=(-1, -2), keepdim=True) - 1

bin_factor = 4
y_bin = F.avg_pool3d(y_full, kernel_size=(1, bin_factor, bin_factor))


def wbp(y, angles):
    r"""WBP of a tilt series binned by `bin_factor`, in a volume of depth half the tilt width."""
    physics = dinv.physics.CryoET(
        img_size=(nx // (2 * bin_factor), ny // bin_factor, nx // bin_factor),
        angles=angles,
        pixel_size=pixel_size * bin_factor,
        device=physics_device,
        defocus=4.0,
        dose_weighting=False,
        ice_thickness=0.0,
    )
    return physics.fbp(y.to(physics_device))


x_wbp = wbp(y_bin, angles)
dinv.utils.plot_ortho3D(
    x_wbp,
    titles=f"WBP (size {nx // (2 * bin_factor)} x {ny // bin_factor} x {nx // bin_factor})",
    figsize=(5, 5),
)


# %%
# Deep-learning reconstruction with CryoLithe
# -------------------------------------------
#
# :class:`deepinv.models.CryoLithe` is a supervised network estimating a denoised, missing-wedge-corrected volume from an aligned tilt series (see the `original code <https://github.com/swing-research/CryoLithe>`_).
# Each wavelet coefficient of the volume is estimated by an MLP from :math:`21 \times 21` patches of the ramp-filtered tilts around its projections. Pretrained weights are downloaded from Hugging Face.
#
# As patches are local, the network is applied at its training pixel size (about 8 Å), i.e. on the raw tilts.
# As voxels are estimated independently, we reconstruct a :math:`96 \times 192 \times 192` region of interest only. The output keeps the contrast of the tilts, which we invert.
#
# .. warning::
#
#     This tilt series is part of the CryoLithe training set, so this result is not representative of the performance on unseen data.

nn_device = dinv.utils.get_device(verbose=False)
cryolithe = dinv.models.CryoLithe(
    pretrained="download",
    variant="cryolithe",
    dtype=torch.float16 if nn_device.type == "cuda" else torch.float32,
    device=nn_device,
)

roi = (slice(208, 304), slice(416, 608), slice(416, 608))
# Reconstruct only the region of interest, to reduce the computational cost. The roi is define as a tuple of slices along the three axes, in the full-resolution volume.
x_cryolithe = -cryolithe(
    y_full.to(nn_device),
    angles=angles.to(nn_device),
    depth=nx // 2,
    roi=roi,
).to(device)

dinv.utils.plot_ortho3D(
    [
        x_wbp[
            :,
            :,
            roi[0].start // bin_factor : roi[0].stop // bin_factor,
            roi[1].start // bin_factor : roi[1].stop // bin_factor,
            roi[2].start // bin_factor : roi[2].stop // bin_factor,
        ],
        x_cryolithe,
    ],
    titles=[
        f"WBP",
        f"CryoLithe",
    ],
    figsize=(5, 5),
    suptitle=f"Reconstructions at crop  [{roi[0].start}:{roi[0].stop}, {roi[1].start}:{roi[1].stop}, {roi[2].start}:{roi[2].stop}]",
)


# %%
# Self-supervised reconstruction with Icecream
# --------------------------------------------
#
# Icecream trains a 3D network :math:`f` on sub-tomograms of two tomograms :math:`y_i = Mx + n_i` reconstructed from independent halves of the dose, with :math:`M` the :class:`missing-wedge operator <deepinv.physics.MissingWedge>`.
# The :class:`deepinv.loss.IcecreamLoss` combines a Noise2Noise term in the measured wedge, for denoising, and an equivariance term with :class:`cube symmetries <deepinv.transform.CubeSymmetry>`, which move reliable frequencies of the estimates into the missing wedge, where the network must recover them.
# This is a rough approximation of the original method. See the `original code <https://github.com/swing-research/Icecream>`_.
#
# We split the tilt series along the angles into the even and odd tilts, which are two tilt series with independent noise covering the same angular range.
# We reconstruct each half with the WBP, binned by `bin_factor` (pixel size 31.4 Å), and standardize the two tomograms.

standardize = lambda v: (v - v.mean()) / v.std()
halves = (slice(0, None, 2), slice(1, None, 2))
tomograms = torch.cat(
    [standardize(wbp(y_bin[:, :, s], angles[s])) for s in halves], dim=1
).to(device)

dinv.utils.plot_ortho3D(
    [tomograms[:, 0:1], tomograms[:, 1:2]],
    titles=["WBP even tilts", "WBP odd tilts"],
    figsize=(8, 5),
)

# %%
# We train :class:`deepinv.models.Icecream` on random pairs of sub-tomograms at the same location in the two halves, stacked along channels, sampled with :class:`deepinv.models.Icecream.SubTomogramPairs`.
# The paper trains a larger network on :math:`72^3` sub-tomograms for 50,000 iterations. To keep this example short, we use a smaller network and few iterations. Increase them for better results.

if device.type == "cuda":
    crop_size, channels, batch_size, n_iterations, lr = (
        64,
        [32, 64, 128, 256],
        8,
        4000,
        1e-4,
    )
else:
    crop_size, channels, batch_size, n_iterations, lr = 32, [16, 32, 64], 4, 600, 3e-4

angle_range = (angles.min().item(), angles.max().item())
physics_mw = dinv.physics.MissingWedge(
    img_size=(crop_size,) * 3, angle_range=angle_range, device=device
)
model = dinv.models.Icecream(channels_per_scale=channels, device=device)
trainer = dinv.Trainer(
    model=model,
    physics=physics_mw,
    optimizer=torch.optim.Adam(model.parameters(), lr=lr),
    train_dataloader=torch.utils.data.DataLoader(
        dinv.models.Icecream.SubTomogramPairs(
            tomograms.cpu(), crop_size, n_iterations * batch_size
        ),
        batch_size=batch_size,
    ),
    losses=dinv.loss.IcecreamLoss(
        transform=dinv.transform.CubeSymmetry(rng=torch.Generator().manual_seed(0))
    ),
    epochs=1,
    online_measurements=False,
    metrics=None,
    save_path=None,
    plot_images=False,
    device=device,
)
model = trainer.train()

x_icecream = model.reconstruct(tomograms, physics_mw, batch_size=batch_size)
x_avg = tomograms.mean(1, keepdim=True)
dinv.utils.plot_ortho3D(
    [x_avg, x_icecream],
    titles=["WBP (average of halves)", f"Icecream ({n_iterations} iterations)"],
    figsize=(8, 5),
)

# %%
# Comparison of all methods on the same patch
# -------------------------------------------


dinv.utils.plot_ortho3D(
    [
        x_wbp[
            :,
            :,
            roi[0].start // bin_factor : roi[0].stop // bin_factor,
            roi[1].start // bin_factor : roi[1].stop // bin_factor,
            roi[2].start // bin_factor : roi[2].stop // bin_factor,
        ],
        x_cryolithe,
        x_icecream[
            :,
            :,
            roi[0].start // bin_factor : roi[0].stop // bin_factor,
            roi[1].start // bin_factor : roi[1].stop // bin_factor,
            roi[2].start // bin_factor : roi[2].stop // bin_factor,
        ],
    ],
    titles=[
        f"WBP",
        f"CryoLithe",
        f"Icecream ({n_iterations} iterations)",
    ],
    figsize=(5, 5),
    suptitle=f"Reconstructions at crop  [{roi[0].start}:{roi[0].stop}, {roi[1].start}:{roi[1].stop}, {roi[2].start}:{roi[2].stop}]",
)


# %% Comparison of power spectra
# The power spectrum in the :math:`(k_x, k_z)` plane, perpendicular to the tilt axis, shows the missing wedge of the WBP, outside the measured wedge (red), which Icecream starts filling.

mask = dinv.physics.functional.missing_wedge_mask(
    x_avg.shape[-3:], angle_range=angle_range, spherical_support=False
)
fig, axs = plt.subplots(1, 2, figsize=(8, 2.6))
for ax, vol, title in zip(axs, (x_avg, x_icecream), ("WBP", "Icecream"), strict=False):
    power = torch.fft.fftshift(torch.fft.fftn(vol[0, 0].float().cpu()).abs() ** 2)
    ax.imshow((power.mean(dim=1) + 1e-6).log(), cmap="gray", aspect="auto")
    ax.contour(torch.fft.fftshift(mask).mean(dim=1), levels=[0.5], colors="r")
    ax.set(title=title, xlabel="$k_x$", ylabel="$k_z$", xticks=[], yticks=[])
plt.tight_layout()
plt.show()

# %%
# :References:
#
# .. footbibliography::
