r"""
Cryo-electron tomography
========================

Simulate cryo-electron tomography (cryo-ET) tilt series with :class:`deepinv.physics.CryoET`, reconstruct them with the weighted back-projection (WBP), and train Icecream :footcite:p:`kishore2026icecream` to denoise the reconstruction and correct its missing wedge without ground truth.

See :ref:`sphx_glr_auto_examples_physics_demo_cryo_et_real_data.py` for the reconstruction of experimental data.
"""

# %%

# sphinx_gallery_tags = ["Tomography", "Microscopy", "Self-supervised"]

import matplotlib.pyplot as plt

plt.ion()
import torch

import deepinv as dinv
from deepinv.physics.functional import ctf, dose_filter

device = dinv.utils.get_device()
# 3D grid sampling backward is not implemented on MPS
physics_device = torch.device("cpu") if device.type == "mps" else device
torch.manual_seed(0)
generator = torch.Generator(physics_device).manual_seed(0)

# %%
# Synthetic specimen
# ------------------
#
# In the following, we create a 3D synthetic phantom containing spheres and blobs in a :math:`64 \times 128 \times 128` volume with pixel size 8 Å.
# Volumes have shape `(B, C, D, H, W)`, with `D` the beam direction at zero tilt and `H` the tilt axis.

vol_shape = (64, 128, 128)
pixel_size = 8.0  # Å

g = torch.Generator().manual_seed(0)
grid = torch.stack(
    torch.meshgrid(
        *[torch.arange(n, dtype=torch.float32) for n in vol_shape], indexing="ij"
    ),
    -1,
)
x = torch.zeros(vol_shape)
for i in range(208):
    dist = (grid - torch.rand(3, generator=g) * torch.tensor(vol_shape)).norm(dim=-1)
    r = torch.rand(1, generator=g)
    if i < 8:
        x += torch.exp(-((dist - 10 - 15 * r) ** 2) / 2)
    else:
        x += 0.7 * torch.exp(-(dist**2) / (2 * (1 + 1.5 * r) ** 2))
x = x[None, None].to(physics_device)

dinv.utils.plot_ortho3D(x, titles="phantom", figsize=(5, 5))

# %%
# My first tilt series
# -------------------------------------
#
# One of the most common acquisition geometries in cryo-ET is a dose-symmetric scheme, where the specimen is tilted from :math:`-60^\circ` to :math:`60^\circ` with a step of :math:`3^\circ`.
# In this first example, we ignore the effect of the microscope's contrast transfer function (CTF), dose weighting, and deformations, and we simulate a tilt series with :class:`deepinv.physics.CryoET`.

angles = torch.arange(-60.0, 61.0, 3.0, device=physics_device)
common = dict(
    img_size=vol_shape, angles=angles, pixel_size=pixel_size, device=physics_device
)
ideal = dinv.physics.CryoET(
    ctf=False, dose_weighting=False, ice_thickness=0.0, **common
)

# Generate a tilt series with the ideal physics
y_ideal = ideal.A(x)

# Display video of the tilt series
dinv.utils.plot_videos(
    y_ideal.cpu(),
    time_dim=2,
    titles=[f"tilt {angle:.0f}°" for angle in angles.cpu()],
    figsize=(5, 5),
    display=True,
)


# %%
# Contrast transfer function, defocus and dose weighting
# ------------------------------------------------------
#
# Here, we plot the CTF for two defocus values and the dose filter for different exposures.

k = torch.linspace(0, 1 / (2 * pixel_size), 500)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
for df in (1.0, 2.0, 5.0):
    CTF_ = ctf(
        k,
        torch.zeros_like(k),
        defocus=df,
        voltage=300.0,
        spherical_aberration=2.7,
        amplitude_contrast=0.07,
    )
    axs[0].plot(k, CTF_, label=f"defocus {df} µm")
for exposure in (0.0, 20.0, 60.0, 120.0):
    axs[1].plot(k, dose_filter(k, exposure), label=f"{exposure:.0f} e/Å²")
axs[0].set(xlabel="spatial frequency (1/Å)", title="CTF")
axs[1].set(xlabel="spatial frequency (1/Å)", title="Dose filter")
axs[0].legend()
axs[1].legend()
plt.tight_layout()
plt.show()

# %%
# Each tilt is also scaled by a :meth:`tilt weight <deepinv.physics.CryoET.tilt_weights>` :math:`s_i = \frac{D_i}{\bar D} \exp\left(-\frac{t}{\lambda_{\mathrm{in}} |\cos \theta_i|}\right)`.
# With the same dose for all tilts, it is the fraction of electrons not scattered inelastically in the ice: at high tilts, the beam crosses more ice (path :math:`t / |\cos \theta_i|`), so that the tilts are darker.

plt.figure(figsize=(5, 3.5))
for thickness in (0.0, 500.0, 1000.0, 2000.0):
    weights = dinv.physics.CryoET(ice_thickness=thickness, **common).tilt_weights()
    plt.plot(angles.cpu(), weights[0].cpu(), "o-", ms=3, label=f"ice {thickness:.0f} Å")
plt.gca().set(xlabel="tilt angle (°)", ylabel="tilt weight $s_i$", title="Tilt weights")
plt.legend()
plt.tight_layout()
plt.show()

# %%
# My first tilt series with a CTF simulated by the microscope
# -----------------------------------------------------------
#
# The microscope filters each projection by the :func:`CTF <deepinv.physics.functional.ctf>`, which depends on the defocus :math:`\Delta f`, the acceleration voltage, the spherical aberration :math:`C_s`, the amplitude contrast :math:`A` and the astigmatism.
# We define these physical parameters and display the 2D CTF up to the Nyquist frequency: its zeros form the Thon rings, made elliptical by the astigmatism.

ctf_params = dict(
    defocus=3.0,  # µm, positive for underfocus
    voltage=300.0,  # kV
    spherical_aberration=2.7,  # mm
    amplitude_contrast=0.07,
    astigmatism=1.0,  # µm
    astigmatism_angle=30.0,  # degrees
)

freqs = torch.fft.fftshift(torch.fft.fftfreq(vol_shape[-1], d=pixel_size))
ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
dinv.utils.plot(ctf(kx, ky, **ctf_params)[None, None], titles="CTF", figsize=(4, 4))

physics_ctf = dinv.physics.CryoET(
    **ctf_params,
    dose_weighting=False,
    ice_thickness=1.0,  # Å, attenuates the tilts by inelastic scattering (tilt weights)
    background=1.0,
    n_defocus_planes=10,  # number of defocus planes for CTF averaging
    fft_padding=True,  # padding for the FFT to avoid aliasing
    **common,
)
y_ctf = physics_ctf.A(x)

dinv.utils.plot_videos(
    [y_ideal.cpu(), y_ctf.cpu()],
    time_dim=2,
    titles=["ideal", "with CTF"],
    figsize=(8, 4),
    display=True,
)

# %%
# My first tilt series with deformations and noise
# ------------------------------------------------
#
# Raw measurements in cryo-E are affected by deformations and noise. The microscope's electron beam damages the specimen, which deforms and moves during the acquisition of the tilt series.

# Define the deformation at the volume and projection levels, which are random and grow with the exposure. The `progress` variable is a normalized acquisition order, from 0 to 1.
order = ideal.acquisition_order
progress = (order.float() / order.max())[:, None, None, None, None]
deformations = dict(
    projection_shift=2.0
    * torch.randn(len(angles), 2, generator=generator, device=physics_device),
    volume_displacement=progress
    * 1.0
    * torch.randn(3, 4, 4, 4, generator=generator, device=physics_device),
)

s = 1000  # mean number of electrons per pixel and per tilt

physics_deform = dinv.physics.CryoET(
    dose_weighting=False,
    ice_thickness=0.0,
    ctf=False,
    background=1.0,
    **deformations,
    **common,
)
physics_deform.noise_model = dinv.physics.PoissonGaussianNoise(
    gain=s / physics_deform.electrons_per_pixel,
    sigma=s / physics_deform.electrons_per_pixel,
    clip_positive=True,
    rng=generator,
)
y_deform = physics_deform.noise(physics_deform.A(x))

ideal_noise = dinv.physics.CryoET(
    dose_weighting=False,
    ice_thickness=0.0,
    ctf=False,
    background=1.0,
    **common,
)
ideal_noise.noise_model = dinv.physics.PoissonGaussianNoise(
    gain=100 / ideal_noise.electrons_per_pixel,
    sigma=100 / ideal_noise.electrons_per_pixel,
    clip_positive=True,
    rng=generator,
)
y_ideal_noise = ideal_noise.noise(ideal_noise.A(x))


dinv.utils.plot_videos(
    [y_ideal.cpu(), y_ideal_noise.cpu(), y_deform.cpu()],
    time_dim=2,
    titles=[
        "no deformations / no noise",
        "with noise",
        "with deformations and noise",
    ],
    figsize=(8, 4),
    display=True,
)

# %%
# Dose weighting
# -------------------------------
#
# Typically, the dose per tilt is 3 e/Å², and the total dose is 120 e/Å². The dose filter attenuates high frequencies in the projections acquired later in the tilt series, which are more damaged by the electron beam.

ctf_params = dict(
    defocus=3.0,  # µm, positive for underfocus
    voltage=300.0,  # kV
    spherical_aberration=2.7,  # mm
    amplitude_contrast=0.07,
    astigmatism=1.0,  # µm
    astigmatism_angle=30.0,  # degrees
)

freqs = torch.fft.fftshift(torch.fft.fftfreq(vol_shape[-1], d=pixel_size))
ky, kx = torch.meshgrid(freqs, freqs, indexing="ij")
dinv.utils.plot(ctf(kx, ky, **ctf_params)[None, None], titles="CTF", figsize=(4, 4))

physics_ctf_no_dose = dinv.physics.CryoET(
    **ctf_params,
    dose_weighting=False,
    ice_thickness=1.0,  # Å, attenuates the tilts by inelastic scattering (tilt weights)
    background=1.0,
    n_defocus_planes=10,  # number of defocus planes for CTF averaging
    fft_padding=True,  # padding for the FFT to avoid aliasing
    **common,
)
y_ctf_no_dose = physics_ctf_no_dose.A(x)

physics_ctf_dose = dinv.physics.CryoET(
    **ctf_params,
    dose_weighting=True,
    ice_thickness=1.0,  # Å, attenuates the tilts by inelastic scattering (tilt weights)
    background=1.0,
    n_defocus_planes=10,  # number of defocus planes for CTF averaging
    fft_padding=True,  # padding for the FFT to avoid aliasing
    **common,
)
y_ctf_dose = physics_ctf_dose.A(x)

dinv.utils.plot_videos(
    [y_ctf_no_dose.cpu(), y_ctf_dose.cpu(), y_ctf_dose.cpu() - y_ctf_no_dose.cpu()],
    time_dim=2,
    titles=["No dose weighting", "with dose weighting", "difference"],
    figsize=(8, 4),
    display=True,
)


# %%
# My first cryo-ET reconstruction: Weighted back-projection
# ---------------------------------------------------------
#
# :meth:`deepinv.physics.CryoET.fbp` phase-flips the tilts, ramp-filters them perpendicularly to the tilt axis, weights them by their angular spacing and back-projects them.
# The missing wedge of the limited angular range elongates structures along the beam (`D`), and noise dominates the reconstruction of noisy tilt series.

y = ideal(x)
y_ideal_noise = ideal.noise_model(y)
x_wbp = ideal.fbp(ideal.remove_background(y_ideal_noise))
dinv.utils.plot_ortho3D(
    [x, ideal.fbp(ideal.A(x)), x_wbp],
    titles=["ground truth", "WBP (noiseless)", "WBP (noisy)"],
    figsize=(12, 5),
)


# %%
# Self-supervised reconstruction with Icecream
# --------------------------------------------
#
# Icecream trains a 3D network :math:`f` on sub-tomograms of two tomograms :math:`y_i = Mx + n_i` reconstructed from independent halves of the dose, with :math:`M` the :class:`missing-wedge operator <deepinv.physics.MissingWedge>`.
# The :class:`deepinv.loss.IcecreamLoss` combines a Noise2Noise term in the measured wedge, for denoising, and an equivariance term with :class:`cube symmetries <deepinv.transform.CubeSymmetry>`, which move reliable frequencies of the estimates into the missing wedge, where the network must recover them.
# This is a rough approximation of the original method. See the `original code <https://github.com/swing-research/Icecream>`_.
#
# We simulate two tilt series with half the dose (1.5 e/Å² per tilt), without deformations, and reconstruct them with the WBP.

half = dinv.physics.CryoET(
    defocus=5.0, dose_per_tilt=1.5, background=1.0, ctf=False, **common
)
half.noise_model = dinv.physics.GaussianNoise(
    sigma=100 / half.electrons_per_pixel, rng=generator
)
standardize = lambda v: (v - v.mean()) / v.std()
tomograms = torch.cat(
    [standardize(half.fbp(half.remove_background(half(x)))) for _ in range(2)], dim=1
).to(device)

dinv.utils.plot_ortho3D(
    [x, tomograms[:, 0:1], tomograms[:, 1:2]],
    titles=["ground truth", "WBP 1st half", "WBP 2nd half"],
    figsize=(12, 5),
)


# %%
# Train the model.
#
# We train :class:`deepinv.models.Icecream` on random pairs of :math:`32^3` sub-tomograms at the same location in the two halves, stacked along channels, sampled with :class:`deepinv.models.Icecream.SubTomogramPairs`.
# The paper trains a larger network on larger sub-tomograms for 50,000 iterations. Increase `n_iterations` for better results.

crop_size, batch_size = 32, 4
n_iterations = 200 if device.type == "cuda" else 500

physics_mw = dinv.physics.MissingWedge(
    img_size=(crop_size,) * 3, angle_range=(-60.0, 60.0), device=device
)
model = dinv.models.Icecream(channels_per_scale=[16, 32, 64], device=device)
trainer = dinv.Trainer(
    model=model,
    physics=physics_mw,
    optimizer=torch.optim.Adam(model.parameters(), lr=3e-4),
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

# %%
# Reconstruction with Icecream.
#
# :meth:`deepinv.models.Icecream.reconstruct` applies the network on overlapping sub-tomograms and averages the two halves.
# Icecream removes the noise and reduces the elongation along the beam.

x_icecream = model.reconstruct(tomograms, physics_mw, batch_size=batch_size)
x_avg = tomograms.mean(1, keepdim=True)

for name, vol in (
    ("ground truth", x),
    ("WBP (average of halves)", x_avg),
    ("Icecream", x_icecream),
):
    corr = torch.corrcoef(
        torch.stack([vol.to(device).flatten(), x.to(device).flatten()])
    )[0, 1]
    print(f"Correlation with the ground truth, {name}: {corr:.3f}")

dinv.utils.plot_ortho3D(
    [x, x_avg, x_icecream],
    titles=["ground truth", "WBP (average of halves)", "Icecream"],
    figsize=(12, 5),
)

# %%
# Appendix: image formation model
# -------------------------------
#
# This section summarizes the model of :class:`deepinv.physics.CryoET`. All lengths are in Å.
#
# **Forward model.** The noiseless tilt :math:`i`, acquired at angle :math:`\theta_i`, is (:meth:`~deepinv.physics.CryoET.forward`, without noise)
#
# .. math::
#
#     y_i = \frac{s_i}{\|A\|} \Big( b + \sum_{\ell=1}^{K} h_{i,\ell} * \Pi_\ell R_{\theta_i} x \Big),
#
# where each term is defined below:
#
# * :math:`x` is the volume, :math:`R_{\theta_i}` rotates it by :math:`\theta_i` around the tilt axis, and :math:`\Pi_\ell` integrates it along the beam over the :math:`\ell`-th of :math:`K` depth slabs (`n_defocus_planes`), centered at height :math:`z_\ell` above the tilt axis. :math:`K = 1` is the usual line integral.
# * :math:`*` is the 2D convolution and :math:`h_{i,\ell}` the transfer function of slab :math:`\ell` in tilt :math:`i` (CTF and dose filter, see below).
# * :math:`s_i` is the tilt weight (exposure and ice attenuation, see below).
# * :math:`b` is the background of the unscattered beam (`background`), added by :meth:`~deepinv.physics.CryoET.forward` and removed by :meth:`~deepinv.physics.CryoET.remove_background`. :meth:`~deepinv.physics.CryoET.A` omits it, so that :math:`A` is linear.
# * :math:`\|A\|` is the spectral norm of :math:`A` if `normalize=True`, and 1 otherwise.
#
# The adjoint is computed exactly by automatic differentiation, :math:`A^\top y = \nabla_x \langle Ax, y \rangle`.
#
# **Transfer function.** We denote by :math:`\mathcal{F}` the 2D Fourier transform, :math:`\hat u = \mathcal{F} u` the transform of an image :math:`u`, :math:`\mathbf{k} = (k_x, k_y)` the spatial frequency, with :math:`k_y` along the tilt axis, and :math:`k = |\mathbf{k}|` its modulus, in Å⁻¹.
# The filter :math:`h_{i,\ell}` of slab :math:`\ell` in tilt :math:`i` is defined by its Fourier transform, the product of the CTF (optics, which depends on the slab through its defocus) and of the dose filter (radiation damage, the same for all slabs of the tilt):
#
# .. math::
#
#     h_{i,\ell} = \mathcal{F}^{-1} \hat h_{i,\ell}, \qquad \hat h_{i,\ell}(\mathbf{k}) = \mathrm{CTF}(\mathbf{k};\, \Delta f_i + z_\ell)\; q(k, N_i),
#
# so that the convolution is a product in Fourier, :math:`h_{i,\ell} * u = \mathcal{F}^{-1}\big(\hat h_{i,\ell}\, \hat u\big)`. The two factors are:
#
# * The :func:`CTF <deepinv.physics.functional.ctf>` at defocus :math:`\Delta f` is
#
#   .. math::
#
#       \mathrm{CTF}(\mathbf{k}; \Delta f) = -\sin\big(\pi \lambda \Delta f k^2 - \tfrac{\pi}{2} C_s \lambda^3 k^4 - \varphi + \arcsin w\big)\, e^{-B k^2 / 4},
#
#   with :math:`\lambda` the electron wavelength (0.0197 Å at 300 kV), :math:`C_s` the spherical aberration, :math:`w` the amplitude contrast, :math:`\varphi` the phase shift and :math:`B` the B-factor. Tilt :math:`i` has defocus :math:`\Delta f_i` (`defocus`) at the tilt axis, and slab :math:`\ell` has defocus :math:`\Delta f_i + z_\ell`. With astigmatism, :math:`\Delta f` also depends on the direction of :math:`\mathbf{k}`.
#
# * The :func:`dose filter <deepinv.physics.functional.dose_filter>` :math:`q` models radiation damage, which attenuates high frequencies first, with the critical exposure :math:`N_c` of :footcite:t:`grant2015measuring` (only if `dose_weighting=True`, otherwise :math:`q = 1`):
#
#   .. math::
#
#       q(k, N) = \exp\Big(-\frac{N}{2 N_c(k)}\Big), \qquad N_c(k) = 0.245\, k^{-1.665} + 2.81.
#
# * :math:`N_i` is the :meth:`accumulated exposure <deepinv.physics.CryoET.accumulated_exposure>` of tilt :math:`i`, in e⁻/Å²: the dose received before tilt :math:`i`, plus half of its own dose (middle of its acquisition),
#
#   .. math::
#
#       N_i = \sum_{j \,:\, r_j < r_i} D_j + \tfrac{1}{2} D_i,
#
#   with :math:`D_j` the dose of tilt :math:`j` (`dose_per_tilt`) and :math:`r_j` its rank in the acquisition (`acquisition_order`, 0 for the first tilt). High tilts, acquired last in the dose-symmetric scheme, have the largest exposure.
#
# Convolutions are computed with FFTs, which are circular. To avoid wrap-around artifacts, projections are zero-padded (`fft_padding=True`) by the largest distance a point is spread by the CTF, :math:`\lambda \Delta f_{\max} k_N + C_s \lambda^3 k_N^3`, with :math:`\Delta f_{\max}` the largest defocus and :math:`k_N = 1/(2\delta)` the Nyquist frequency for the pixel size :math:`\delta`.
#
# **Tilt weights.** The :meth:`tilt weight <deepinv.physics.CryoET.tilt_weights>` :math:`s_i` scales the whole tilt, signal and background:
#
# .. math::
#
#     s_i = \frac{D_i}{\bar D} \exp\Big(-\frac{t}{\lambda_{\mathrm{in}} |\cos \theta_i|}\Big),
#
# with :math:`\bar D` the mean dose over tilts. The first factor is the relative exposure. The second is the fraction of electrons not scattered inelastically along the path :math:`t / |\cos \theta_i|` through ice of thickness :math:`t` (`ice_thickness`), with :math:`\lambda_{\mathrm{in}}` the inelastic mean free path; high tilts cross more ice and are darker.
#
# **Noise.** With `background=1`, :math:`y_i` is the intensity normalized by the mean number of electrons per pixel :math:`\bar n = \bar D \delta^2` (:attr:`~deepinv.physics.CryoET.electrons_per_pixel`).
# :class:`deepinv.physics.PoissonNoise` with gain :math:`1/\bar n` gives :math:`\tilde y_i = \mathrm{Poisson}(\bar n\, y_i) / \bar n`, i.e. about :math:`\bar n s_i` electrons per pixel in tilt :math:`i`.
#
# **Weighted back-projection.** :meth:`~deepinv.physics.CryoET.fbp` reconstructs the volume from background-free tilts :math:`y_i` as
#
# .. math::
#
#     x_{\mathrm{WBP}} = A_0^\top \tilde y, \qquad \hat{\tilde y}_i(\mathbf{k}) = \hat y_i(\mathbf{k})\; |k_x|\; \mathrm{sign}\big(\mathrm{CTF}(\mathbf{k}; \Delta f_i)\big)\; \frac{\Delta\theta_i\, \|A\|}{s_i},
#
# where:
#
# * :math:`|k_x|` is the ramp filter, along the frequency :math:`k_x` perpendicular to the tilt axis.
# * :math:`\mathrm{sign}(\mathrm{CTF})` flips the phases inverted by the CTF (phase flipping).
# * :math:`\Delta\theta_i = (\theta_{i+1} - \theta_{i-1}) / 2` is the angular spacing around tilt :math:`i`, for sorted angles.
# * :math:`s_i` and :math:`\|A\|` undo the tilt weight and the normalization.
# * :math:`A_0^\top` is the back-projection, i.e. the adjoint of :math:`A` with :math:`K = 1`, without transfer function and with :math:`s_i = \|A\| = 1`.
#
# The CTF amplitude, the dose filter and the missing wedge are not compensated.

# %%
# :References:
#
# .. footbibliography::
