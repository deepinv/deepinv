# Denoising

### *class* deepinv.physics.Denoising(noise_model=None, device='cpu', \*\*kwargs)

Bases: [`DecomposablePhysics`](https://deepinv.org/api/stubs/deepinv.physics.DecomposablePhysics.html.md#deepinv.physics.DecomposablePhysics)

Forward operator for denoising problems.

The linear operator is just the identity mapping $A(x)=x$

* **Parameters:**
  * **noise** ([*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – noise distribution, e.g., [`deepinv.physics.GaussianNoise`](https://deepinv.org/api/stubs/deepinv.physics.GaussianNoise.html.md#deepinv.physics.GaussianNoise), or a user-defined torch.nn.Module. By default, it is set to Gaussian noise with a standard deviation of 0.1.
  * **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – cpu or cuda, every registered buffer and module parameters are recursively pushed onto the device during initialization.

* **Examples:**
  Denoising operator with Gaussian noise with standard deviation 0.1:
  ```pycon
  >>> from deepinv.physics import Denoising, GaussianNoise
  >>> seed = torch.manual_seed(0) # Random seed for reproducibility
  >>> x = 0.5*torch.randn(1, 1, 3, 3) # Define random 3x3 image
  >>> physics = Denoising(GaussianNoise(sigma=0.1))
  >>> with torch.no_grad():
  ...     physics(x)
  tensor([[[[ 0.7302, -0.2064, -1.0712],
            [ 0.1985, -0.4322, -0.8064],
            [ 0.2139,  0.3624, -0.3223]]]])
  ```

* **Used in benchmarks:**

- [CBSD68 gaussian denoising](https://deepinv.org/auto_benchmarks/cbsd68_gaussian_denoising.html.md#cbsd68-gaussian-denoising)

<a id="sphx-glr-backref-deepinv-physics-denoising"></a>

## Examples using `Denoising`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
