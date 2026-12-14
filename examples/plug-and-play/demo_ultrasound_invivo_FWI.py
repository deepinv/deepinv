r"""
In-vivo ultrasound full waveform inversion with priors
======================================================

This example shows how to model in-vivo plane-wave ultrasound data with the (nonlinear) wave equation,
using :class:`deepinv.physics.Scattering`, and how to combine a full waveform inversion (FWI)
with priors and continuation strategies which mitigate *cycle skipping*.
We use the same in-vivo carotid acquisition of the
`EPFL LTS5 ultrafast ultrasound dataset <https://www.epfl.ch/labs/lts5/research/us/epfl-ultrafast-ultrasound-datasets/>`__
as in :ref:`sphx_glr_auto_examples_plug-and-play_demo_ultrasound_invivo_PnP.py`.

**From delay-and-sum to full waveform inversion.** The linear model :class:`deepinv.physics.UltrasoundPlaneWave`
recovers a reflectivity image assuming a known and constant speed of sound. Full waveform inversion instead
recovers the speed of sound :math:`c(\mathbf{r})` itself, by fitting the recorded wavefield with the solution
of the Helmholtz equation for each frequency :math:`\omega`:

.. math::

    \nabla^2 u + \frac{\omega^2}{c(\mathbf{r})^2} u = 0,

which is solved in the Lippmann-Schwinger form of :class:`deepinv.physics.Scattering`, with the scattering potential
:math:`x = c_0^2/c^2 - 1` relative to a background speed of sound :math:`c_0`.

**Cycle skipping.** The FWI objective is highly non-convex: if the predicted echoes are delayed by more than half a period
with respect to the measured ones, gradient descent converges to a wrong local minimum. In pulse-echo ultrasound,
this happens with a few percent of error on the speed of sound (e.g. due to a subcutaneous fat layer or to a wrong
background speed). Moreover, a single linear array only records reflections, which carry very little information on the
smooth (low-wavenumber) part of the speed of sound. We mitigate these issues with:

1. an **eikonal initialization**: a global search over the background speed of sound :math:`c_0` (straight rays), maximizing the coherence
   of images obtained with different plane waves. This 1D search is not affected by cycle skipping.
2. **frequency continuation**: we start the inversion with the lowest frequencies of the probe bandwidth, and progressively add higher frequencies.
3. **priors**: the inversion is regularized with a total variation prior (:class:`deepinv.optim.TVPrior`), which promotes piecewise constant tissues,
   and box constraints on the speed of sound.

.. note::

    The amplitude of the transmitted pulse is unknown for in-vivo data. We estimate it for each frequency in closed form (variable projection),
    with a phase shared across frequencies so that the source cannot absorb the echo delays. As a consequence, the magnitude of the recovered potential
    is only relative: a quantitative speed of sound map requires a calibration of the probe.
"""

# sphinx_gallery_tags = ["Ultrasound", "Inverse scattering"]
import math
import numpy as np
import torch
import matplotlib.pyplot as plt
import deepinv as dinv
from deepinv.physics.scattering import linear_array_sensors

device = dinv.utils.get_device()
torch.manual_seed(0)

# %%
# Load the raw RF data and acquisition settings
# ---------------------------------------------
#
# We download one frame of raw RF data of shape ``(n_angles, n_elements, n_samples)``, and define the acquisition settings
# (see :ref:`sphx_glr_auto_examples_plug-and-play_demo_ultrasound_invivo_PnP.py` for details).
# In this example, we work in **millimeters** and **microseconds**, such that speeds are in mm/us (1.54 mm/us = 1540 m/s)
# and frequencies in MHz.

rf = torch.as_tensor(
    np.load(
        dinv.io.load_url(dinv.utils.get_image_url("epfl_ufus_carotid_invivo_16654.npz"))
    )["data"]
)[0].to(torch.float64)
rf = rf / rf.abs().max()

n_elements, pitch = 192, 0.23  # mm
element_width = 6.1206151719371e-02  # mm
sampling_freq = 20.833333333333332  # MHz
t0 = 4.272 + (
    0.41 - 0.192
)  # us, time of the first sample before the plane wave crosses the array center
all_angles = math.radians(0.38) * torch.tensor(
    [k * sign for k in range(43, 0, -1) for sign in (-1, 1)] + [0],
    dtype=torch.float64,
)
element_x = torch.arange(n_elements, dtype=torch.float64) * pitch + element_width / 2
element_x = element_x - element_x.mean()

# We use 7 plane waves equispaced between -16 and +16 degrees
angle_idx = torch.argsort(all_angles)[torch.linspace(0, 86, 7).round().long()]
angles = all_angles[angle_idx]
rf = rf[angle_idx]

# %%
# Eikonal initialization of the background speed of sound
# --------------------------------------------------------
#
# For a homogeneous medium, the solution of the eikonal equation is given by straight rays, which is exactly the delay model of
# :class:`deepinv.physics.UltrasoundPlaneWave`. If the speed of sound is wrong, the images obtained with each plane wave
# (i.e. the adjoint operator restricted to one transmit) are misaligned, and their coherent sum loses energy.
# We thus search for the background speed of sound :math:`c_0` maximizing the coherence factor
#
# .. math::
#
#     \mathrm{CF}(c_0) = \frac{\sum_{\mathbf{r}} |\sum_k I_k(\mathbf{r})|^2}{K \sum_{\mathbf{r}} \sum_k |I_k(\mathbf{r})|^2},
#
# where :math:`I_k` is the image of the :math:`k`-th plane wave. This objective is smooth with a wide basin, unlike the FWI objective.

z_min, box_length = (
    8.0,
    20.0,
)  # mm, the reconstruction box is [z_min, z_min + box_length] x [-box_length/2, box_length/2]
pixel = 0.1  # mm
das_size = (int(box_length / pixel), int(box_length / pixel))
element_positions = torch.stack(
    [element_x * 1e-3, torch.zeros_like(element_x)], dim=-1
).float()


def plane_wave_images(sound_speed):
    physics_das = dinv.physics.UltrasoundPlaneWave(
        img_size=das_size,
        angles=angles.float(),
        element_positions=element_positions,
        n_samples=rf.shape[-1],
        sampling_frequency=sampling_freq * 1e6,
        sound_speed=sound_speed * 1e3,
        pixel_size=(pixel * 1e-3, pixel * 1e-3),
        pixel_origin=(z_min * 1e-3, -box_length / 2 * 1e-3),
        t0=t0 * 1e-6,
        f_number=1.0,
        receive_apod_window="hann",
        normalize=False,
        device=device,
    )
    y = rf.float().to(device)[None, None]
    images = []
    for k in range(len(angles)):  # adjoint restricted to each transmit
        yk = torch.zeros_like(y)
        yk[:, :, k] = y[:, :, k]
        images.append(physics_das.A_adjoint(yk))
    return torch.cat(images, dim=1)  # (1, K, Z, X)


def coherence_factor(images):
    num = images.sum(1).pow(2).sum()
    den = images.shape[1] * images.pow(2).sum()
    return (num / den).item()


speeds = torch.arange(1.44, 1.6201, 0.01).tolist()
cf = [coherence_factor(plane_wave_images(c)) for c in speeds]
c0 = speeds[int(np.argmax(cf))]
print(f"Estimated background speed of sound: {c0 * 1000:.0f} m/s")

plt.figure(figsize=(4, 3))
plt.plot([1000 * c for c in speeds], cf, "o-")
plt.axvline(1000 * c0, color="r", ls="--")
plt.xlabel("background speed of sound (m/s)")
plt.ylabel("coherence factor")
plt.title("Eikonal (straight-ray) initialization")
plt.tight_layout()
plt.show()

das = plane_wave_images(c0).sum(1, keepdim=True)

# %%
# From raw RF data to frequency-domain data
# -----------------------------------------
#
# :class:`deepinv.physics.Scattering` models the wavefield at a single frequency, with time-harmonic fields
# :math:`u(\mathbf{r}) e^{-\mathrm{i}\omega t}`. We therefore convert the raw RF data to the frequency domain, which requires:
#
# - a time gate keeping only the echoes coming from the reconstruction box (to avoid aliasing in depth),
# - an approximate correction of the 3D geometrical spreading, since we use a 2D model (gain :math:`\sqrt{t}`),
# - a phase shift since the incident plane waves of :class:`deepinv.physics.Scattering` have zero phase at the center of the box,
#   whereas the RF data is referenced to the plane wave crossing the center of the array.
#
# The frequency sampling must be fine enough (here 30 kHz) to avoid aliasing in depth, since the depth resolution
# of pulse-echo imaging comes from the bandwidth of the probe.


def rf_to_frequency(rf, angles, freqs, z_min, box_length, sound_speed, taper=1.0):
    n_angles, n_el, n_samples = rf.shape
    z_c = z_min + box_length / 2
    t = torch.arange(n_samples, dtype=torch.float64) / sampling_freq - t0
    # time gate: earliest and latest echo from the box for each (angle, element)
    xs = torch.linspace(-box_length / 2, box_length / 2, 64, dtype=torch.float64)
    zs = torch.linspace(z_min, z_min + box_length, 64, dtype=torch.float64)
    zz, xx = torch.meshgrid(zs, xs, indexing="ij")
    zz, xx = zz.flatten(), xx.flatten()
    t_tx = (
        xx[None] * torch.sin(angles[:, None]) + zz[None] * torch.cos(angles[:, None])
    ) / sound_speed
    t_rx = (
        torch.sqrt((xx[None] - element_x[:, None]) ** 2 + zz[None] ** 2) / sound_speed
    )
    t_echo = t_tx[:, None, :] + t_rx[None, :, :]
    t_lo, t_hi = t_echo.min(-1).values, t_echo.max(-1).values
    gate = ((t - t_lo[..., None] + taper) / taper).clamp(0, 1) * (
        (t_hi[..., None] + taper - t) / taper
    ).clamp(0, 1)
    gate = torch.sin(gate * math.pi / 2) ** 2
    signal = rf * gate * torch.sqrt(t.clamp_min(0))
    out = []
    for f in freqs:
        omega = 2 * math.pi * f
        y = (signal * torch.exp(1j * omega * t)).sum(-1)
        y = y * torch.exp(-1j * omega * z_c * torch.cos(angles) / sound_speed)[:, None]
        y = y / y.norm()  # equal weight for each frequency
        out.append(y[None].to(torch.complex64).to(device))
    return out


freqs = torch.arange(
    3.5, 5.0 + 1e-6, 0.03
).tolist()  # MHz, lower part of the probe bandwidth
y = rf_to_frequency(rf, angles, freqs, z_min, box_length, c0)

# %%
# Define the wave-equation forward operator
# -----------------------------------------
#
# We define one :class:`deepinv.physics.Scattering` operator per frequency, with the linear array returned by
# :func:`deepinv.physics.scattering.linear_array_sensors` placed above the box, and plane-wave incident fields.
# The grid must have at least 2 pixels per wavelength at the highest frequency.

img_width = 140
transmitters, receivers = linear_array_sensors(
    n_elements, pitch, angles, array_position=z_min + box_length / 2, device=device
)
solver_config = dinv.physics.Scattering.SolverConfig(
    max_iter=300, tol=1e-4, solver="lsqr", adjoint_state=True
)
physics = [
    dinv.physics.Scattering(
        img_width=img_width,
        receivers=receivers,
        transmitters=transmitters,
        background_wavenumber=2 * math.pi * f / c0,
        box_length=box_length,
        wave_type="plane_wave",
        solver_config=solver_config,
        device=device,
        dtype=torch.complex64,
    )
    for f in freqs
]

# Lipschitz constant of the (linearized) operator at x=0 for each frequency
lipschitz = [
    p.born_operator.compute_norm(
        torch.randn(1, 1, img_width, img_width, device=device, dtype=torch.complex64),
        max_iter=20,
        tol=1e-3,
        verbose=False,
    ).real.item()
    for p in physics
]

# %%
# Linearized image (Born migration)
# ---------------------------------
#
# The adjoint of the linearized operator at :math:`x=0` (Born approximation) is the frequency-domain counterpart of delay-and-sum.
# It shows the same anatomy as the delay-and-sum image, which validates the conversion of the data and the geometry.

with torch.no_grad():
    migration = sum(p.born_operator.A_adjoint(yi).real for p, yi in zip(physics, y))


def envelope_db(image, floor=-45):
    # envelope along depth with the analytic signal, in dB
    n = image.shape[-2]
    h = torch.zeros(n, device=image.device)
    h[0] = 1
    h[1 : (n + 1) // 2] = 2
    if n % 2 == 0:
        h[n // 2] = 1
    env = torch.fft.ifft(torch.fft.fft(image, dim=-2) * h[:, None], dim=-2).abs()
    return (20 * torch.log10(env / env.max())).clamp(floor)


extent = [-box_length / 2, box_length / 2, z_min + box_length, z_min]
dinv.utils.plot(
    {
        "DAS (7 plane waves)": envelope_db(das),
        "Born migration": envelope_db(migration),
    },
    extent=extent,
    aspect="equal",
    figsize=(8, 4),
)

# %%
# Full waveform inversion with frequency continuation and priors
# --------------------------------------------------------------
#
# We minimize :math:`\sum_\omega \min_{s_\omega} \tfrac{1}{2}\|s_\omega A_\omega(x) - y_\omega\|^2 + \lambda \mathrm{TV}(x)`
# with a proximal gradient descent, where :math:`s_\omega` is the unknown source at frequency :math:`\omega`.
# At each iteration we use all the frequencies of the current frequency band, which grows from the lowest frequencies
# to the full bandwidth (frequency continuation). Using all the frequencies of the band is important: a few frequencies
# alone give an aliased (in depth) gradient. The gradient is computed with the adjoint-state method implemented in
# :class:`deepinv.physics.Scattering`.


def estimate_sources(u, y, n_phi=128):
    # amplitude per frequency, and a single phase shared by all frequencies
    c = torch.stack([(ui.conj() * yi).sum() for ui, yi in zip(u, y)])
    n = torch.stack([ui.abs().pow(2).sum() for ui in u]).clamp_min(1e-20)
    phis = torch.linspace(0, 2 * math.pi, n_phi + 1, device=c.device)[:-1]
    proj = (torch.exp(-1j * phis)[:, None] * c[None]).real.clamp_min(0)
    phi = phis[(proj**2 / n[None]).sum(1).argmax()]
    amplitude = (torch.exp(-1j * phi) * c).real.clamp_min(0) / n
    amplitude = torch.where(n <= 1e-20, torch.ones_like(amplitude), amplitude)
    return amplitude * torch.exp(1j * phi)


def fwi(prior=None, lambda_reg=0.0, n_iter=30, min_band=12):
    x = torch.zeros(1, 1, img_width, img_width, device=device)
    # bounds on the speed of sound: 1400 to 1700 m/s
    x_min, x_max = (c0 / 1.70) ** 2 - 1, (c0 / 1.40) ** 2 - 1
    misfit = []
    for it in range(n_iter):
        band = max(min_band, round(len(freqs) * min(1.0, (it + 1) / (0.7 * n_iter))))
        idx = list(range(band))
        x_ = x.detach().clone().requires_grad_(True)
        with torch.enable_grad():
            u = [physics[i].A(x_) for i in idx]
        s = estimate_sources([ui.detach() for ui in u], [y[i] for i in idx])
        residuals = [s[k] * u[k].detach() - y[i] for k, i in enumerate(idx)]
        grad = torch.autograd.grad(
            u, x_, grad_outputs=[s[k].conj() * r for k, r in enumerate(residuals)]
        )[0].real
        stepsize = 1.0 / sum(
            s[k].abs().item() ** 2 * lipschitz[i] for k, i in enumerate(idx)
        )
        x = x - stepsize * grad
        if prior is not None:
            x = prior.prox(x, gamma=lambda_reg * stepsize)
        x = x.clamp(x_min, x_max)
        misfit.append(
            sum(0.5 * r.abs().pow(2).sum().item() for r in residuals) / len(idx)
        )
    return x, misfit


x_fwi, misfit_fwi = fwi()
x_tv, misfit_tv = fwi(prior=dinv.optim.TVPrior(n_it_max=50), lambda_reg=5e-4)

plt.figure(figsize=(5, 3))
plt.plot(misfit_fwi, label="FWI")
plt.plot(misfit_tv, label="FWI + TV")
plt.xlabel("iteration")
plt.ylabel("data misfit per frequency")
plt.legend()
plt.tight_layout()
plt.show()

# %%
# Results
# -------
#
# The pipeline runs end to end, but on this in-vivo frame the nonlinear inversion does not improve on the
# linearized image: the data misfit only decreases by about 10%, i.e. the 2D wave model inside the box explains
# a small part of the recorded energy (out-of-plane echoes, echoes from outside the box, element directivity and noise
# are not modelled), and the least-squares inversion amplifies this model mismatch, while the migration (a correlation) is robust to it.
# We display the envelope of the recovered (relative) potential.
#
# .. note::
#
#     Pulse-echo data mostly constrains the sharp (high-wavenumber) variations of the speed of sound.
#     Recovering its smooth variations requires a good initialization (here, the eikonal estimate of the background speed of sound),
#     a calibrated source and/or additional information, e.g. transmission data or stronger priors.

dinv.utils.plot(
    {
        "DAS": envelope_db(das),
        "Born migration": envelope_db(migration),
        "FWI": envelope_db(x_fwi),
        "FWI + TV": envelope_db(x_tv),
    },
    extent=extent,
    aspect="equal",
    figsize=(14, 4),
)
