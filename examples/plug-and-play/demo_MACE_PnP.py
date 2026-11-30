"""
Multi-Agent Consensus Equilibrium (MACE) for image denoising
====================================================================================================

This example reproduces the image denoising setting used to evaluate
Multi-Agent Consensus Equilibrium (MACE) in the original paper
:footcite:t:`buzzard2018plug`: a noisy image is restored by combining an array of
denoisers, **none of which is tuned to the actual noise level of the image**.

MACE generalizes Plug-and-Play methods to an arbitrary number of "agents"
(data-fidelity terms or priors). At each iteration, all the agents are applied
in parallel (the F-step) and a weighted average of their outputs is computed to
reach a consensus (the G-step). A Mann iteration with relaxation parameter
``rho`` is used for convergence.

As in the paper, we use :math:`K+1 = 6` agents:

1. :math:`K = 5` denoisers with denoising strengths
   :math:`\\sigma_i \\in \\{10, 15, 25, 35, 50\\}/255`.
2. The proximal operator of the L2 data-fidelity term.

and the noise level of the image is :math:`\\sigma_\\eta = 40/255`, which does not
match any of the denoisers.

.. note::

    The paper uses five DnCNN networks, each trained for one noise level.
    The pretrained DnCNN weights available in deepinv are trained for a single
    (small) noise level, so here each agent is instead a
    :class:`deepinv.models.DRUNet` denoiser whose noise level is fixed to
    :math:`\\sigma_i`.
"""

# sphinx_gallery_tags = ["Denoising"]

import math
from pathlib import Path
import torch
import deepinv as dinv
from deepinv.models import DRUNet

from deepinv.utils import load_example
from deepinv.utils.plotting import plot, plot_curves
from deepinv.optim.prior import PnP
from deepinv.optim.data_fidelity import L2
from deepinv.optim.optimizers import optim_builder

# %%
# Configuration
# ----------------------------------------------------------------------------------------
#

IMG_SIZE = 512
IMG_NAME = "barbara.jpeg"
CHANNELS = 1  # 1 for grayscale, 3 for color
DEVICE = dinv.utils.get_device()
RESULTS_DIR = Path(".") / "results" / "MACE_PnP_Multi_Agent"

# Noise level of the image. None of the denoisers below is tuned for it.
NOISE_STD = 40 / 255
# Denoising strengths of the K denoisers (same values as in the paper).
DENOISER_STDS = [10 / 255, 15 / 255, 25 / 255, 35 / 255, 50 / 255]

# MACE Algorithm parameters
MAX_ITER = 30
RHO_MACE = 0.8  # Relaxation parameter for MACE (0 < rho <= 1)
STEPSIZE_MACE = 1.0

# %%
# Load image and define physics
# ----------------------------------------------------------------------------------------
# The forward operator is the identity with additive white Gaussian noise.

torch.manual_seed(0)

x_gt = load_example(
    IMG_NAME,
    img_size=IMG_SIZE,
    grayscale=(CHANNELS == 1),
    resize_mode="resize",
    device=DEVICE,
)

physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma=NOISE_STD))
y_noisy = physics(x_gt)

# %%
# Define MACE agents
# ----------------------------------------------------------------------------------------
# The data-fidelity agent is the proximal operator of the L2 data-fidelity term.
# With a stepsize of 1, it is the average :math:`(v + y) / 2` between its input
# and the noisy image, as in the paper.
#
# Each prior agent is a denoiser with a fixed denoising strength :math:`\sigma_i`.


class FixedSigmaDenoiser(torch.nn.Module):
    """Denoiser with a fixed denoising strength, whatever the requested noise level."""

    def __init__(self, denoiser, sigma):
        super().__init__()
        self.denoiser = denoiser
        self.sigma = sigma

    def forward(self, x, *args, **kwargs):
        return self.denoiser(x, self.sigma)


# 1. Data Fidelity Agent (L2 Norm)
data_fidelity_agent = L2()

# 2. PnP Prior Agents (one per denoising strength)
drunet_denoiser = DRUNet(
    in_channels=CHANNELS,
    out_channels=CHANNELS,
    pretrained="download",
    device=DEVICE,
)
denoisers = [FixedSigmaDenoiser(drunet_denoiser, sigma) for sigma in DENOISER_STDS]

# Combine priors into a list for MACE
prior_agents_list = [PnP(denoiser=denoiser) for denoiser in denoisers]

# %%
# Define the weights of the agents
# ----------------------------------------------------------------------------------------
# We use the weights proposed in the paper. The weight of each denoiser decreases
# with the distance between its denoising strength :math:`\sigma_i` and the noise
# level :math:`\sigma_\eta` of the image,
#
# .. math::
#
#     p_i = \exp\left(-\frac{(\sigma_\eta - \sigma_i)^2}{2h^2}\right), \qquad p_{K+1} = \sum_{i=1}^K p_i,
#     \qquad \mu_i = \frac{p_i}{\sum_{j=1}^{K+1} p_j},
#
# where :math:`h = 5/255` and :math:`p_{K+1}` is the weight of the data-fidelity agent,
# which balances the data-fidelity and the denoisers.

H = 5 / 255
p_denoisers = [
    math.exp(-((NOISE_STD - sigma) ** 2) / (2 * H**2)) for sigma in DENOISER_STDS
]
p_data_fidelity = sum(p_denoisers)

# Weights for agents: [L2_DataFidelity, PnP_Prior_1, ..., PnP_Prior_K] (sum to 1)
MU_MACE = [p / (2 * p_data_fidelity) for p in [p_data_fidelity] + p_denoisers]
print("MACE weights:", [round(mu, 3) for mu in MU_MACE])

# %%
# Configure and build the MACE optimizer
# ----------------------------------------------------------------------------------------
#

params_algo_mace = {
    "stepsize": STEPSIZE_MACE,
    "g_param": NOISE_STD,
    "rho": RHO_MACE,
    "mu": [MU_MACE],
}

mace_reconstructor = optim_builder(
    iteration="MACE",
    data_fidelity=data_fidelity_agent,
    prior=prior_agents_list,
    max_iter=MAX_ITER,
    early_stop=False,
    thres_conv=1e-5,
    verbose=True,
    params_algo=params_algo_mace,
    get_output=lambda X: X["est"][0],
    custom_init=lambda y, p: {"est": (p.A_adjoint(y),)},
)

# %%
# Run reconstruction and evaluate
# ----------------------------------------------------------------------------------------
# We compare MACE with each denoiser applied alone to the noisy image, and with
# the baseline of the paper: the weighted average of the outputs of the denoisers,
# using the same weights as MACE (without the data-fidelity agent).

print("Running MACE reconstruction...")
x_mace, metrics_mace = mace_reconstructor(
    y_noisy, physics, x_gt=x_gt, compute_metrics=True
)

with torch.no_grad():
    x_denoisers = [denoiser(y_noisy) for denoiser in denoisers]
x_baseline = (
    sum(p * x for p, x in zip(p_denoisers, x_denoisers, strict=True)) / p_data_fidelity
)

# %%
# Results and visualization
# ----------------------------------------------------------------------------------------
#

psnr_metric = dinv.metric.PSNR()
print(f"Noisy image PSNR: {psnr_metric(y_noisy, x_gt).item():.2f} dB")
for sigma, x_denoiser in zip(DENOISER_STDS, x_denoisers, strict=True):
    print(
        f"Denoiser (sigma = {round(sigma * 255)}/255) PSNR: {psnr_metric(x_denoiser, x_gt).item():.2f} dB"
    )
print(
    f"Baseline (weighted average) PSNR: {psnr_metric(x_baseline, x_gt).item():.2f} dB"
)
print(f"MACE reconstruction PSNR: {psnr_metric(x_mace, x_gt).item():.2f} dB")

plot(
    [x_gt, y_noisy, x_denoisers[3], x_denoisers[4], x_baseline, x_mace],
    titles=[
        "Ground Truth",
        "Noisy (40/255)",
        "Denoiser 35/255",
        "Denoiser 50/255",
        "Baseline",
        "MACE",
    ],
    save_dir=RESULTS_DIR / "images",
    show=True,
)

plot_curves(metrics_mace, save_dir=RESULTS_DIR / "curves", show=True)

# %%
# Comparison with the paper
# ----------------------------------------------------------------------------------------
# For reference, these are the values reported for the image *Barbara512* with
# :math:`\sigma_\eta = 40/255` in Table 1 of :footcite:t:`buzzard2018plug`.
# The values obtained above are not expected to match exactly, since the denoisers
# are not the same networks, but they show the same behavior: MACE outperforms
# each of the denoisers as well as the baseline.
#
# .. list-table::
#    :header-rows: 1
#
#    * - DnCNN 10/255
#      - DnCNN 15/255
#      - DnCNN 25/255
#      - DnCNN 35/255
#      - DnCNN 50/255
#      - Baseline
#      - MACE
#    * - 16.69 dB
#      - 17.54 dB
#      - 19.93 dB
#      - 26.05 dB
#      - 26.51 dB
#      - 26.57 dB
#      - 27.14 dB

# %%
# :References:
#
# .. footbibliography::
