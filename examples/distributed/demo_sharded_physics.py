r"""
Pre-sharded Distributed Physics
-------------------------------

By default, :func:`deepinv.distributed.distribute` receives all the physics operators and shares them between processes.
When building all operators on every process is too expensive (e.g. in radio interferometry), use `from_shard=True` so that each process only builds its own operators and measurements.

.. code-block:: bash

    torchrun --standalone --nproc_per_node=2 examples/distributed/demo_sharded_physics.py

See the :ref:`distributed physics example <sphx_glr_auto_examples_distributed_demo_physics_distributed.py>` for the default mode.
"""

# %%
import torch

from deepinv.distributed import DistributedContext, distribute
from deepinv.optim.data_fidelity import L2
from deepinv.physics import Blur
from deepinv.physics.functional import gaussian_blur
from deepinv.utils import load_example

# %%
# Reconstruct an image from several blurred versions of it, with gradient descent.
sigmas = [(0.5, 0.5), (1.0, 1.0), (1.5, 1.5), (2.0, 2.0)]  # one blur operator per value

with DistributedContext(device_mode="cpu", seed=0) as ctx:
    x_true = load_example("CBSD_0010.png", img_size=64, device=ctx.device)

    # Choose the operators of this process: any partition works, here contiguous blocks
    blocks = torch.arange(len(sigmas)).tensor_split(ctx.inner_world_size)
    global_indices = blocks[ctx.inner_rank].tolist()

    # Only build these operators
    local_physics = [
        Blur(gaussian_blur(sigma=sigmas[i]), padding="circular") for i in global_indices
    ]
    physics = distribute(
        local_physics,
        ctx,
        type_object="linear_physics",
        from_shard=True,
        num_operators=len(sigmas),
        global_indices=global_indices,
    )

    # Measurements also stay local
    local_y = physics.A(x_true, gather=False)

    # The data fidelity takes local measurements, and returns the same gradient on all processes
    data_fidelity = distribute(L2(), ctx)
    x = torch.zeros_like(x_true)
    for it in range(5):
        x = x - 0.25 * data_fidelity.grad(x, local_y, physics)
        loss = data_fidelity.fn(x, local_y, physics)
        if ctx.is_global_main:
            print(f"Iteration {it}: data fidelity={loss.item():.4f}")
