r"""
Training LPN on BSDS500
=======================

This example shows how to train a Learned Proximal Network (LPN) :footcite:p:`fang2024whats,hertrich2026learning`
on natural images.

This is a short demonstration with only a few training images and epochs.
Increase ``train_images``, ``warmup_epochs`` and ``matching_epochs`` for a longer
run.
"""

# sphinx_gallery_tags = ["Denoising"]

from functools import partial

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Grayscale,
    RandomCrop,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    ToTensor,
)

import deepinv as dinv

# %%
# Load BSDS500 and split the images into training and validation subsets.
# warmup_epochs and matching_epochs control the number of epochs for the L1 loss and proximal matching loss, respectively.
torch.manual_seed(0)
device = dinv.utils.get_device()
train_images, validation_images = 8, 2
warmup_epochs, matching_epochs = 1, 1
train_transform = Compose(
    [
        Grayscale(),
        RandomCrop(64),
        RandomHorizontalFlip(),
        RandomVerticalFlip(),
        ToTensor(),
    ]
)
train_dataset = dinv.datasets.BSDS500(
    download=True, train=True, transform=train_transform, use_dict_output=True
)
validation_dataset = dinv.datasets.BSDS500(
    train=True,
    transform=Compose([Grayscale(), CenterCrop(64), ToTensor()]),
    use_dict_output=True,
)
train_dataset.file_list.sort()
validation_dataset.file_list.sort()
split = int(0.9 * len(train_dataset))
train_loader = DataLoader(
    Subset(train_dataset, range(min(train_images, split))), batch_size=1, shuffle=True
)
validation_loader = DataLoader(
    Subset(
        validation_dataset,
        range(split, min(split + validation_images, len(validation_dataset))),
    )
)

# %%
# ArtifactRemoval adapts the denoiser to Trainer's reconstruction interface.
lpn = dinv.models.LPN(pretrained=None, device=device)
model = dinv.models.ArtifactRemoval(lpn, mode="direct")
physics = dinv.physics.Denoising(dinv.physics.GaussianNoise(sigma=0.1))
optimizer = torch.optim.Adam(lpn.parameters(), lr=1e-3)
optimizer.register_step_post_hook(lambda *_: lpn.zero_clip_weights())


def proximal_matching(
    x_net: torch.Tensor, x: torch.Tensor, gamma: float
) -> torch.Tensor:
    """Proximal matching loss: mean(1 - exp(-RMSE(x_net, x)^2 / gamma^2))."""
    squared_error = (x_net - x).square().flatten(1).mean(1)
    return -torch.expm1(-squared_error / gamma**2).mean()


# %%
# Save a fixed noisy validation batch for comparison.
x = next(iter(validation_loader))["x"].to(device)
with torch.no_grad():
    y = physics(x)
    before = lpn(y)

# %%
# Train. The optimizer hook preserves convexity of the input convex neural network.
# Gradually decrease gamma over four proximal matching stages.
for gamma in (None, 1.28, 0.64, 0.32, 0.16):
    print("L1 warm-up" if gamma is None else f"Proximal matching, gamma={gamma}")
    optimizer.param_groups[0]["lr"] = 1e-3 if gamma is None else 1e-4
    metric = (
        torch.nn.L1Loss() if gamma is None else partial(proximal_matching, gamma=gamma)
    )
    trainer = dinv.Trainer(
        model=model,
        physics=physics,
        optimizer=optimizer,
        losses=dinv.loss.SupLoss(metric=metric),
        train_dataloader=train_loader,
        eval_dataloader=validation_loader,
        online_measurements=True,
        epochs=warmup_epochs if gamma is None else matching_epochs,
        metrics=dinv.metric.PSNR(),
        device=device,
        save_path=None,
        non_blocking_transfers=False,
        show_progress_bar=False,
    )
    trainer.train()

# %%
# Save the denoiser and test it.
checkpoint = dinv.utils.get_cache_home() / "lpn_bsds500_demo.pt"
torch.save(lpn.state_dict(), checkpoint)
print(f"Saved denoiser to {checkpoint}")
with torch.no_grad():
    after = lpn(y)
dinv.utils.plot(
    {"Ground truth": x, "Noisy": y, "Before training": before, "After training": after},
    rescale_mode="clip",
)

# %%
# :References:
#
# .. footbibliography::
