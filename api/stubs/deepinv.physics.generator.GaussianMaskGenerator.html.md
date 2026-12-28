# GaussianMaskGenerator

### *class* deepinv.physics.generator.GaussianMaskGenerator(img_size, acceleration=4, center_fraction=None, rng=None, device='cpu', \*args, \*\*kwargs)

Bases: [`RandomMaskGenerator`](https://deepinv.org/api/stubs/deepinv.physics.generator.RandomMaskGenerator.html.md#deepinv.physics.generator.RandomMaskGenerator)

Generator for MRI Cartesian acceleration masks using Gaussian undersampling.

Generate a mask of vertical lines for MRI acceleration with fixed sampling in low frequencies (center of k-space) and Gaussian undersampling in the high frequencies.

The high frequencies are selected according to a tail-adjusted Gaussian pdf. This ensures that the expected number of rows selected is equal to (N / acceleration).

Supports k-t sampling, where the Gaussian mask varies randomly across time.

The mask is repeated across channels and randomly varies across batch dimension.

Algorithm taken from Schlemper *et al.*<sup>[1](#footcite-schlemper2017deep)</sup>.

For parameter descriptions see [`deepinv.physics.generator.mri.BaseMaskGenerator`](https://deepinv.org/api/stubs/deepinv.physics.generator.BaseMaskGenerator.html.md#deepinv.physics.generator.BaseMaskGenerator)

* **Examples:**
  Gaussian random k-t mask generator for a 8x64x64 video:
  ```pycon
  >>> from deepinv.physics.generator import GaussianMaskGenerator
  >>> generator = GaussianMaskGenerator((2, 8, 64, 64), acceleration=8, center_fraction=0.04) # C, T, H, W
  >>> params = generator.step(batch_size=1)
  >>> mask = params["mask"]
  >>> mask.shape
  torch.Size([1, 2, 8, 64, 64])
  ```

* **References:**

* <a id='footcite-schlemper2017deep'>**[1]**</a> Jo Schlemper, Jose Caballero, Joseph V Hajnal, Anthony N Price, and Daniel Rueckert. A deep cascade of convolutional neural networks for dynamic mr image reconstruction. *IEEE transactions on Medical Imaging*, 37(2):491–503, 2017.

#### get_pdf(W)

Create one-dimensional Gaussian probability density function across columns, ignoring any fixed sampling columns.

Add uniform distribution so that the probability of sampling high-frequency lines is non-zero.

* **Parameters:**
  **W** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – total number of columns (width of sampling mask)
* **Return torch.Tensor:**
  unnormalized 1D vector representing pdf evaluated across mask columns.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-physics-generator-gaussianmaskgenerator"></a>

## Examples using `GaussianMaskGenerator`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
