r"""
Natural-image denoising with LPN
================================

This example shows how to use a Learned Proximal Network (LPN)
:footcite:p:`fang2024whats` to denoise an image. The pretrained checkpoint and
example image are from :footcite:t:`hertrich2026learning`.
The model processes the image at its original resolution using overlapping
64x64 patches.
"""

# sphinx_gallery_tags = ["Denoising"]

import torch

import deepinv as dinv

# %%
# Load a grayscale test image and create the noisy measurements.
torch.manual_seed(0)
device = dinv.utils.get_device()
url = (
    "https://raw.githubusercontent.com/johertrich/LearnedRegularizers/"
    "a0ad372f063df2dd6aa8a5487904e7ab6d20a785/dataset/BSD68/101085.jpg"
)
x = dinv.utils.load_url_image(url, grayscale=True, device=device)
physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma=0.1))
model = dinv.models.LPN(pretrained="bsd", device=device)
with torch.no_grad():
    y = physics(x)
    denoised = model(y)

# %%
psnr = dinv.metric.PSNR()
print(f"Noisy PSNR: {psnr(y, x).item():.2f} dB")
print(f"LPN PSNR: {psnr(denoised, x).item():.2f} dB")
dinv.utils.plot({"Ground truth": x, "Noisy": y, "LPN": denoised}, rescale_mode="clip")

# %%
# :References:
#
# .. footbibliography::
