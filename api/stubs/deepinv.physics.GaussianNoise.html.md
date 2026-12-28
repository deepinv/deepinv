# GaussianNoise

### *class* deepinv.physics.GaussianNoise(sigma=0.1, rng=None)

Bases: [`NoiseModel`](https://deepinv.org/api/stubs/deepinv.physics.NoiseModel.html.md#deepinv.physics.NoiseModel)

Gaussian noise $y=z+\epsilon$ where $\epsilon\sim \mathcal{N}(0,I\sigma^2)$.

* **Parameters:**
  * **sigma** (*Union* *[*[*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *]*) – Standard deviation of the noise.
  * **rng** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator) *,* *None*) – (optional) a pseudorandom random number generator for the parameter generation.

* **Examples:**
  Adding gaussian noise to a physics operator by setting the `noise_model`
  attribute of the physics operator:
  ```pycon
  >>> from deepinv.physics import Denoising, GaussianNoise
  >>> import torch
  >>> physics = Denoising()
  >>> physics.noise_model = GaussianNoise()
  >>> x = torch.rand(3, 1, 2, 2)
  >>> y = physics(x)
  ```

  We can sum 2 GaussianNoise instances:
  ```pycon
  >>> gaussian_noise_1 = GaussianNoise(sigma=3.0)
  >>> gaussian_noise_2 = GaussianNoise(sigma=4.0)
  >>> gaussian_noise = gaussian_noise_1 + gaussian_noise_2
  >>> y = gaussian_noise(x)
  >>> gaussian_noise.sigma.item()
  5.0
  ```

  We can also multiply a GaussianNoise by a float:
  $scaled\_gaussian\_noise(x) = \lambda \times gaussian\_noise(x)$
  <br/>
  ```pycon
  >>> scaled_gaussian_noise = 3.0 * gaussian_noise
  >>> y = scaled_gaussian_noise(x)
  >>> scaled_gaussian_noise.sigma.item()
  15.0
  ```

  We can also create a batch of GaussianNoise with different standard deviations:
  $x=[x_1, ..., x_b]$
  <br/>
  $t=[[[[\lambda_1]]], ..., [[[\lambda_b]]]]$ a batch of scaling factors.
  <br/>
  $[t \times gaussian](x) = [\lambda_1 \times gaussian(x_1), ..., \lambda_b \times gaussian(x_b)]$
  <br/>
  ```pycon
  >>> t = torch.rand((x.size(0),) + (1,) * (x.dim() - 1)) # if x.shape = (b, 3, 32, 32) then t.shape = (b, 1, 1, 1)
  >>> batch_gaussian_noise = t * gaussian_noise
  >>> y = batch_gaussian_noise(x)
  >>> assert (t[0]*gaussian_noise).sigma.item() == batch_gaussian_noise.sigma[0].item(), "Wrong standard deviation value for the first GaussianNoise."
  ```

* **Used in benchmarks:**

- [CBSD68 gaussian denoising](https://deepinv.org/auto_benchmarks/cbsd68_gaussian_denoising.html.md#cbsd68-gaussian-denoising)
- [DIV2K Gaussian Deblurring](https://deepinv.org/auto_benchmarks/div2k_gaussian_deblurring.html.md#div2k-gaussian-deblurring)

#### \_\_add_\_(other)

Sum of 2 gaussian noises via + operator.

$\sigma = \sqrt{\sigma_1^2 + \sigma_2^2}$

* **Parameters:**
  **other** ([*deepinv.physics.GaussianNoise*](#deepinv.physics.GaussianNoise)) – Gaussian with standard deviation $\sigma$
* **Returns:**
  ([`deepinv.physics.GaussianNoise`](#deepinv.physics.GaussianNoise)) – Gaussian noise with the sum of the linear operators.

#### \_\_mul_\_(other)

Element-wise multiplication of a GaussianNoise via `*` operator.

1. If `other` is a [`NoiseModel`](https://deepinv.org/api/stubs/deepinv.physics.NoiseModel.html.md#deepinv.physics.NoiseModel), then applies the multiplication from `NoiseModel`.
2. If `other` is a [`float`](https://docs.python.org/3.12/library/functions.html#float), then the standard deviation of the GaussianNoise is multiplied by `other`.
   > $x=[x_1, ..., x_b]$ a batch of images.
   > <br/>
   > $\lambda$ a float.
   > <br/>
   > $\sigma = [\lambda \times \sigma_1, ..., \lambda \times \sigma_b]$
   > <br/>
3. If `other` is a [`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor), then the standard deviation of the GaussianNoise is multiplied by `other`.
   > $x=[x_1, ..., x_b]$ a batch of images.
   > <br/>
   > $other=[[[[\lambda_1]]], ..., [[[\lambda_b]]]]$ a batch of scaling factors.
   > <br/>
   > $\sigma = [\lambda \times \sigma_1, ..., \lambda \times \sigma_b]$
   > <br/>

* **Parameters:**
  **other** ([*float*](https://docs.python.org/3.12/library/functions.html#float) *or* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Scaling factor for the GaussianNoise’s standard deviation.
* **Returns:**
  ([`deepinv.physics.GaussianNoise`](#deepinv.physics.GaussianNoise)) – A new GaussianNoise with the new standard deviation.

#### forward(x, sigma=None, seed=None, \*\*kwargs)

Adds the noise to measurements x

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements
  * **sigma** ([*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – standard deviation of the noise.
    If not `None`, it will overwrite the current noise level.
  * **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed for the random number generator, if `rng` is provided.
* **Returns:**
  noisy measurements

<a id="sphx-glr-backref-deepinv-physics-gaussiannoise"></a>

## Examples using `GaussianNoise`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
