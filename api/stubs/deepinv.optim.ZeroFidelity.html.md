# ZeroFidelity

### *class* deepinv.optim.ZeroFidelity

Bases: [`DataFidelity`](https://deepinv.org/api/stubs/deepinv.optim.DataFidelity.html.md#deepinv.optim.DataFidelity)

Zero data fidelity term $\datafid{x}{y} = 0$.
This is used to remove the data fidelity term in the loss function.

#### fn(x, y, physics, \*args, \*\*kwargs)

This function returns zero for all inputs.

#### grad(x, y, physics, \*args, \*\*kwargs)

This function returns a zero image.

<a id="sphx-glr-backref-deepinv-optim-zerofidelity"></a>

## Examples using `ZeroFidelity`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
