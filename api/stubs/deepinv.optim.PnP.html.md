# PnP

### *class* deepinv.optim.PnP(denoiser, \*args, \*\*kwargs)

Bases: [`Prior`](https://deepinv.org/api/stubs/deepinv.optim.Prior.html.md#deepinv.optim.Prior)

Plug-and-play prior $\operatorname{prox}_{\gamma \regname}(x) = \operatorname{D}_{\sigma}(x)$.

* **Parameters:**
  **denoiser** (*Callable*) – Denoiser $\operatorname{D}_{\sigma}$.

#### prox(x, sigma_denoiser, \*args, \*\*kwargs)

Uses denoising as the proximity operator of the PnP prior $\regname$ at $x$.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the proximity operator is computed.
  * **sigma_denoiser** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – noise level parameter of the denoiser.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) proximity operator at $x$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-optim-pnp"></a>

## Examples using `PnP`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
