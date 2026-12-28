# Reconstructor

### *class* deepinv.models.Reconstructor(device='cpu')

Bases: [`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)

Base class for reconstruction models.

Provides a template for defining reconstruction models.

Reconstructors provide a signal estimate `x_hat` as `x_hat = model(y, physics)` where `y` are the measurements
and `physics` is the forward model $A$ (possibly including information about the noise distribution too).

The base class inherits from [`torch.nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module).

#### forward(y, physics, \*\*kwargs)

Applies reconstruction model $\inversef{y}{A}$.

* **Parameters:**
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – forward model $A$.
* **Returns:**
  reconstructed images.
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-models-reconstructor"></a>

## Examples using `Reconstructor`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
