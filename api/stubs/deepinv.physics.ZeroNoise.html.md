# ZeroNoise

### *class* deepinv.physics.ZeroNoise(\*args, \*\*kwargs)

Bases: [`NoiseModel`](https://deepinv.org/api/stubs/deepinv.physics.NoiseModel.html.md#deepinv.physics.NoiseModel)

Zero noise model $y=x$, serves as a placeholder.

* **Used in benchmarks:**

- [DIV2K Super Resolution 2x](https://deepinv.org/auto_benchmarks/div2k_super_resolution_2x.html.md#div2k-super-resolution-2x)
- [DIV2K Inpainting easy](https://deepinv.org/auto_benchmarks/div2k_inpainting_easy.html.md#div2k-inpainting-easy)

#### forward(x, \*args, \*\*kwargs)

Return the same input.

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements.
* **Returns:**

<a id="sphx-glr-backref-deepinv-physics-zeronoise"></a>

## Examples using `ZeroNoise`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
