# RED

### *class* deepinv.optim.RED(denoiser, \*args, \*\*kwargs)

Bases: [`Prior`](https://deepinv.org/api/stubs/deepinv.optim.Prior.html.md#deepinv.optim.Prior)

Regularization-by-Denoising (RED) prior $\nabla \reg{x} = x - \operatorname{D}_{\sigma}(x)$.

* **Parameters:**
  **denoiser** (*Callable*) – Denoiser $\operatorname{D}_{\sigma}$.

#### grad(x, sigma_denoiser, \*args, \*\*kwargs)

Calculates the gradient of the prior term $\regname$ at $x$.
By default, the gradient is computed using automatic differentiation.

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the gradient is computed.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) gradient $\nabla_x g$, computed in $x$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-optim-red"></a>

## Examples using `RED`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
