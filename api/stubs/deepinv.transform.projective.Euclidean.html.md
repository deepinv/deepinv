# Euclidean

### *class* deepinv.transform.projective.Euclidean(\*args, theta_max=180.0, theta_z_max=180.0, zoom_factor_min=0.5, shift_max=1.0, skew_max=50.0, x_stretch_factor_min=0.5, y_stretch_factor_min=0.5, padding='reflection', interpolation='bilinear', device='cpu', \*\*kwargs)

Bases: [`Homography`](https://deepinv.org/api/stubs/deepinv.transform.Homography.html.md#deepinv.transform.Homography)

Random Euclidean image transformations using projective transformation framework.

Special case of homography which corresponds to the actions of the Euclidean subgroup
E(2). Euclidean transformations include translations, rotations and reflections. These transformations are parametrized using geometric parameters in the pinhole camera model.
See [`deepinv.transform.Homography`](https://deepinv.org/api/stubs/deepinv.transform.Homography.html.md#deepinv.transform.Homography) for more details.

Generates `n_trans` random transformations concatenated along the batch dimension.

* **Example:**
  Apply a random Euclidean transformation:
  ```pycon
  >>> from deepinv.transform.projective import Euclidean
  >>> x = torch.randn(1, 3, 16, 16) # Random 16x16 image
  >>> transform = Euclidean(n_trans = 1)
  >>> x_T = transform(x)
  ```
* **Parameters:**
  * **theta_z_max** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – Maximum 2D z-rotation angle in degrees, defaults to 180.
  * **shift_max** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – Maximum shift percentage, where 1 is full shift, defaults to 1.
  * **padding** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – kornia padding mode, defaults to “reflection”
  * **interpolation** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – kornia or PIL interpolation mode, defaults to “bilinear”
  * **device** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – torch device, defaults to “cpu”.
  * **n_trans** – number of transformed versions generated per input image, defaults to 1.
  * **rng** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator)) – random number generator, if None, use torch.Generator(), defaults to None

<a id="sphx-glr-backref-deepinv-transform-projective-euclidean"></a>

## Examples using `Euclidean`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
