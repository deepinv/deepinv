# NoisyDataFidelity

### *class* deepinv.sampling.NoisyDataFidelity(weight=1.0, \*args, \*\*kwargs)

Bases: [`DataFidelity`](https://deepinv.org/api/stubs/deepinv.optim.DataFidelity.html.md#deepinv.optim.DataFidelity)

Data fidelity term for noisy input data $- \log p(y|x + \sigma(t) \omega)$ with $\omega\sim\mathcal{N}(0,\mathrm{I})$.

This is a base class used for approximating $- \log p_t(y|x_t)$ used in diffusion
algorithms for inverse problems, in [`deepinv.sampling.PosteriorDiffusion`](https://deepinv.org/api/stubs/deepinv.sampling.PosteriorDiffusion.html.md#deepinv.sampling.PosteriorDiffusion).

It comes with a `.grad` method computing the negative log-likelihood gradient :math:\` - nabla_{x_t} log p_t(y|x_t)\`.

By default we have

$$
- \nabla_{x_t} \log p(y|x + \sigma(t) \omega) = A^\top(\forw{x_t}-y),
$$

which subclasses override with their own approximation.

#### NOTE
Unlike [`deepinv.optim.DataFidelity`](https://deepinv.org/api/stubs/deepinv.optim.DataFidelity.html.md#deepinv.optim.DataFidelity), these terms are defined through their
gradient only: the approximations of $- \log p_t(y|x_t)$ used by diffusion
samplers generally do not admit a closed-form value. The `.forward` method
therefore raises a `NotImplementedError` unless a subclass defines it.

* **Parameters:**
  **weight** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – Weighting factor for the data fidelity term. Default to 1.

#### forward(\*args, \*\*kwargs)

Not implemented: noisy data-fidelity terms are defined through their gradient
$-\nabla_{x_t} \log p_t(y|x_t)$, see [`grad()`](#deepinv.sampling.NoisyDataFidelity.grad). Subclasses whose
approximation of $- \log p_t(y|x_t)$ has a closed form override this method.

#### grad(x, y, physics, \*args, \*\*kwargs)

Computes the gradient of the data-fidelity term $\lambda A^\top(A(x) - y)$.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Current iterate.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Input data.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – physics model
* **Returns:**
  (torch.Tensor) data-fidelity term.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-sampling-noisydatafidelity"></a>

## Examples using `NoisyDataFidelity`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
