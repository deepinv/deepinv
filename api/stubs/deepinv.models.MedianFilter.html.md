# MedianFilter

### *class* deepinv.models.MedianFilter(kernel_size=9, padding=0, same=True)

Bases: [`Denoiser`](https://deepinv.org/api/stubs/deepinv.models.Denoiser.html.md#deepinv.models.Denoiser)

Median filter.

It computes the median value of a sliding window over the input tensor. The window is defined by the kernel size.

* **Parameters:**
  * **kernel_size** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – size of pooling kernel, int or 2-tuple
  * **padding** – pool padding, int or 4-tuple (l, r, t, b) as in pytorch F.pad
  * **same** – override padding and enforce same padding, boolean

<a id="sphx-glr-backref-deepinv-models-medianfilter"></a>

## Examples using `MedianFilter`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
