# PoissonNoise

### *class* deepinv.physics.PoissonNoise(gain=1.0, normalize=True, clip_positive=False, rng=None)

Bases: [`NoiseModel`](https://deepinv.org/api/stubs/deepinv.physics.NoiseModel.html.md#deepinv.physics.NoiseModel)

Poisson noise $y = \mathcal{P}(\frac{x}{\gamma})$
with gain $\gamma>0$.

If `normalize=True`, the output is multiplied by the gain, i.e., $\tilde{y} = \gamma y$.

* **Parameters:**
  * **gain** (*Union* *[*[*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *]*) – gain of the noise.
  * **normalize** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – normalize the output.
  * **clip_positive** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – clip the input to be positive before adding noise.
    This may be needed when a NN outputs negative values e.g. when using leaky ReLU.
  * **rng** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator) *,* *None*) – (optional) a pseudorandom random number generator for the parameter generation.

#### NOTE
Poisson noise is only defined for non-negative inputs.
When used in combination with physics operators that can produce negative outputs (such as [`deepinv.physics.BlurFFT`](https://deepinv.org/api/stubs/deepinv.physics.BlurFFT.html.md#deepinv.physics.BlurFFT)), it is recommended to set `clip_positive=True` to avoid runtime errors.

#### TIP
All [pretrained denoisers](https://deepinv.org/user_guide/reconstruction/denoisers.html.md#denoisers) in the library can be re-used for Poisson denoising
using the [`Anscombe transform`](https://deepinv.org/api/stubs/deepinv.models.AnscombeDenoiser.html.md#deepinv.models.AnscombeDenoiser).

* **Examples:**
  Adding Poisson noise to a physics operator by setting the `noise_model`
  attribute of the physics operator:
  ```pycon
  >>> from deepinv.physics import Denoising, PoissonNoise
  >>> import torch
  >>> physics = Denoising()
  >>> physics.noise_model = PoissonNoise()
  >>> x = torch.rand(1, 1, 2, 2)
  >>> y = physics(x)
  ```

#### forward(x, gain=None, seed=None, \*\*kwargs)

Adds the noise to measurements x

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements
  * **gain** (*None* *,* [*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – gain of the noise. If not None, it will overwrite the current noise level.
  * **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed for the random number generator, if `rng` is provided.
* **Returns:**
  noisy measurements

<a id="sphx-glr-backref-deepinv-physics-poissonnoise"></a>

## Examples using `PoissonNoise`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
