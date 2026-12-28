# RandomMaskGenerator

### *class* deepinv.physics.generator.RandomMaskGenerator(img_size, acceleration=4, center_fraction=None, rng=None, device='cpu', \*args, \*\*kwargs)

Bases: [`BaseMaskGenerator`](https://deepinv.org/api/stubs/deepinv.physics.generator.BaseMaskGenerator.html.md#deepinv.physics.generator.BaseMaskGenerator)

Generator for MRI Cartesian acceleration masks using random uniform undersampling.

Generate a mask of vertical lines for MRI acceleration with fixed sampling in low frequencies (center of k-space) and random uniform undersampling in the high frequencies.

Supports k-t sampling, where the mask is selected randomly across time.

The mask is repeated across channels and randomly varies across batch dimension.

For parameter descriptions see [`deepinv.physics.generator.mri.BaseMaskGenerator`](https://deepinv.org/api/stubs/deepinv.physics.generator.BaseMaskGenerator.html.md#deepinv.physics.generator.BaseMaskGenerator)

* **Examples:**
  Random k-t mask generator for a 8x64x64 video:
  ```pycon
  >>> from deepinv.physics.generator import RandomMaskGenerator
  >>> generator = RandomMaskGenerator((2, 8, 64, 64), acceleration=8, center_fraction=0.04) # C, T, H, W
  >>> params = generator.step(batch_size=1)
  >>> mask = params["mask"]
  >>> mask.shape
  torch.Size([1, 2, 8, 64, 64])
  ```

#### get_pdf(W)

Create one-dimensional uniform probability density function across columns, ignoring any fixed sampling columns.

* **Parameters:**
  **W** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – total number of columns (width of mask)
* **Return torch.Tensor:**
  unnormalized 1D vector representing pdf evaluated across mask columns.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-physics-generator-randommaskgenerator"></a>

## Examples using `RandomMaskGenerator`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
