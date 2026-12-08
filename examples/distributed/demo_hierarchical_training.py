r"""
Distributed Training with Data Parallelism
------------------------------------------

When a training image is too large for one GPU, :func:`deepinv.distributed.distribute` splits it across several processes.
This example shows how to use more processes to also train on several images in parallel, with PyTorch Distributed Data Parallel (DDP).

With 4 processes and `inner_world_size=2`, 2 groups of 2 processes each train on their own image, and gradients are synchronized across all processes:

.. code-block:: bash

    torchrun --standalone --nproc_per_node=4 examples/distributed/demo_hierarchical_training.py --inner-world-size 2

See the :ref:`unrolled example <sphx_glr_auto_examples_distributed_demo_unrolled_distributed.py>` for distributed training without data parallelism.
"""

# %%
import argparse

import torch
from torch.utils.data import DataLoader, TensorDataset

from deepinv.distributed import DistributedContext, distribute
from deepinv.models import DnCNN

parser = argparse.ArgumentParser()
parser.add_argument("--inner-world-size", type=int, default=1)
args, _ = parser.parse_known_args()

# %%
# Create a small dataset of noisy and clean images, identical on all processes.
rng = torch.Generator().manual_seed(0)
clean_images = torch.rand(8, 1, 64, 64, generator=rng)
noisy_images = clean_images + 0.1 * torch.randn(clean_images.shape, generator=rng)
dataset = TensorDataset(noisy_images, clean_images)

# %%
# Train the denoiser. `inner_world_size` is the number of processes working on the same image.
with DistributedContext(inner_world_size=args.inner_world_size, seed=0) as ctx:
    # Same images within a group, different images across groups
    sampler = ctx.distributed_data_sampler(dataset)
    loader = DataLoader(dataset, batch_size=1, sampler=sampler)

    model = DnCNN(1, 1, depth=3, nf=8, pretrained=None, device=ctx.device)
    # Split each image across the processes of a group
    model = distribute(model, ctx, patch_size=32, overlap=4, tiling_dims=(2, 3))
    # Synchronize gradients across all processes
    model = ctx.distributed_data_parallel(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(2):
        sampler.set_epoch(epoch)  # reshuffle the images
        epoch_loss = 0.0
        for noisy, clean in loader:
            noisy, clean = noisy.to(ctx.device), clean.to(ctx.device)
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(noisy, sigma=0.1), clean)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if ctx.is_global_main:
            print(f"Epoch {epoch}: loss={epoch_loss / len(loader):.4f}")
