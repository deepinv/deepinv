# DPSDataFidelity

### *class* deepinv.sampling.DPSDataFidelity(denoiser=None, weight=1.0, clip=None, guidance='norm', \*args, \*\*kwargs)

Bases: [`NoisyDataFidelity`](https://deepinv.org/api/stubs/deepinv.sampling.NoisyDataFidelity.html.md#deepinv.sampling.NoisyDataFidelity)

Diffusion posterior sampling data-fidelity term.

This corresponds to the $p(y|x_t)$ approximation proposed in [[31](https://deepinv.org/user_guide/other/biblio.html.md#id67)].
For the VE parametrization $x_t=x_0+\sigma_t\omega$, DPS replaces
$p(x_0|x_t)$ by a Dirac mass at the denoised posterior mean:

$$
p(x_0|x_t)
\approx \delta\!\left(x_0-D(x_t,\sigma_t)\right).
$$

Two guidance strengths are available, selected with `guidance`.
`guidance="norm"` (the default) follows [[31](https://deepinv.org/user_guide/other/biblio.html.md#id67)] and normalizes
the residual by its own norm,

$$
-\nabla_x \log p_t(y|x) \approx \lambda \nabla_x \| \forw{\denoiser{x}{\sigma}} - y \|,
$$

which is the step size $\zeta/\|y - A D(x_t,\sigma_t)\|$ of the original paper.
`guidance="annealed"` instead uses the Gaussian negative log-likelihood with the
annealed variance $\sigma_y^2+\sigma_t^2$,

$$
-\nabla_x \log p_t(y|x) \approx \lambda \nabla_x
\frac{\| \forw{\denoiser{x}{\sigma}} - y \|^2}{2\left(\sigma_y^2+\sigma_t^2\right)},
$$

where $\sigma = \sigma(t)$ is the noise level and $\lambda$
controls the strength of the approximation.

#### NOTE
The two options put `weight` on very different scales. `"norm"` carries no
noise variance, so $\lambda$ has to absorb a factor of order
$\|y - A D(x_t,\sigma_t)\|/\sigma_y^2$, which is typically in the hundreds.
`"annealed"` shares the guidance strength of
[`deepinv.sampling.ALDDataFidelity`](https://deepinv.org/api/stubs/deepinv.sampling.ALDDataFidelity.html.md#deepinv.sampling.ALDDataFidelity), so $\lambda\approx 1$ is the
natural choice, consistent with the other noisy data-fidelity terms.

#### SEE ALSO
This class can be used for building custom DPS-based diffusion models.
A self-contained implementation of the original DPS algorithm can be
found in [`deepinv.sampling.DPS`](https://deepinv.org/api/stubs/deepinv.sampling.DPS.html.md#deepinv.sampling.DPS).

* **Parameters:**
  * **denoiser** ([*deepinv.models.Denoiser*](https://deepinv.org/api/stubs/deepinv.models.Denoiser.html.md#deepinv.models.Denoiser)) – Denoiser network
  * **weight** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – Weighting factor for the data fidelity term. Default to 1.0 .
  * **clip** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *[*[*float*](https://docs.python.org/3.12/library/functions.html#float) *]*) – If not `None`, clip the denoised output into `[clip[0], clip[1]]` interval. Default to `None`.
  * **guidance** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Either `"norm"` (default), the residual norm of
    [[31](https://deepinv.org/user_guide/other/biblio.html.md#id67)], or `"annealed"`, the Gaussian negative
    log-likelihood with variance $\sigma_y^2+\sigma_t^2$, for which
    `weight` is on the same scale as the other noisy data-fidelity terms.

#### forward(x, y, physics, sigma, \*args, get_model_outputs=False, \*\*kwargs)

Returns the loss term
$\lambda \| \forw{\denoiser{x}{\sigma}} - y \|$.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input image
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – forward operator
  * **sigma** ([*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – standard deviation of the noise.
  * **get_model_outputs** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – If `True`, also return the denoised output along with the loss. Default to `False`.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) or tuple of [`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) loss term (and denoised output if `get_model_outputs` is `True`).
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | [tuple](https://docs.python.org/3.12/library/stdtypes.html#tuple)[[*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor), [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)]

#### grad(x, y, physics, sigma, \*args, get_model_outputs=False, \*\*kwargs)

Computes the gradient $-\nabla_{x_t} \log p_t(y|x_t) \approx \lambda \nabla_{x_t} \| \forw{\denoiser{x}{\sigma}} - y \|$.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Current iterate.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Input data.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – physics model
  * **sigma** ([*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Standard deviation of the noise.
  * **get_model_outputs** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – If `True`, also return the denoised output along with the score. Default to `False`.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) or tuple of [`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) score term (and denoised output if `get_model_outputs` is `True`).
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) | [tuple](https://docs.python.org/3.12/library/stdtypes.html#tuple)[[*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor), [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)]

<a id="sphx-glr-backref-deepinv-sampling-dpsdatafidelity"></a>

## Examples using `DPSDataFidelity`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
