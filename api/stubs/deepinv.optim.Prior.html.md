# Prior

### *class* deepinv.optim.Prior(g=None, \*args, \*\*kwargs)

Bases: [`Potential`](https://deepinv.org/api/stubs/deepinv.optim.Potential.html.md#deepinv.optim.Potential)

Prior term $\reg{x}$.

This is the base class for the prior term $\reg{x}$. As a child class from the Potential class, it comes with methods for computing
$\operatorname{prox}_{g}$ and $\nabla \regname$.
To implement a custom prior, for an explicit prior, overwrite $\regname$ (do not forget to specify
`self.explicit_prior = True`)

This base class is also used to implement implicit priors. For instance, in PnP methods, the method computing the
proximity operator is overwritten by a method performing denoising. For an implicit prior, overwrite `grad`
or `prox`.

#### NOTE
The methods for computing the proximity operator and the gradient of the prior rely on automatic
differentiation. These methods should not be used when the prior is not differentiable, although they will
not raise an error.

* **Parameters:**
  **g** (*Callable*) – Prior function $g(x)$.

<a id="sphx-glr-backref-deepinv-optim-prior"></a>

## Examples using `Prior`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
