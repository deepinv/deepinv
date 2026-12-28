# Shift

### *class* deepinv.transform.Shift(\*args, shift_max=1.0, \*\*kwargs)

Bases: [`Transform`](https://deepinv.org/api/stubs/deepinv.transform.Transform.html.md#deepinv.transform.Transform)

Fast integer 2D translations.

Generates `n_trans` randomly shifted versions of 2D images with circular padding.

See [`deepinv.transform.Transform`](https://deepinv.org/api/stubs/deepinv.transform.Transform.html.md#deepinv.transform.Transform) for further details and examples.

* **Parameters:**
  * **shift_max** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – maximum shift as fraction of total height/width.
  * **n_trans** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – number of transformed versions generated per input image.
  * **rng** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator)) – random number generator, if None, use torch.Generator(), defaults to None

<a id="sphx-glr-backref-deepinv-transform-shift"></a>

## Examples using `Shift`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
