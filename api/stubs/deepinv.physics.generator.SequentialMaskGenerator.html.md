# SequentialMaskGenerator

### *class* deepinv.physics.generator.SequentialMaskGenerator(spatial_generator, T, \*\*kwargs)

Bases: [`PhysicsGenerator`](https://deepinv.org/api/stubs/deepinv.physics.generator.PhysicsGenerator.html.md#deepinv.physics.generator.PhysicsGenerator)

Let a mask generator generate non-overlapping sequential sampling patterns.

Given a generator that generates static masks (i.e. without a time dimension), split the samples into
`T` time-steps such that the original mask is the temporal union of all resulting time-steps.
The resulting mask is “time-resolved” and simulates shot-based acquisition sequences.

* **Parameters:**
  * **spatial_generator** ([*BaseMaskGenerator*](https://deepinv.org/api/stubs/deepinv.physics.generator.BaseMaskGenerator.html.md#deepinv.physics.generator.BaseMaskGenerator)) – static Cartesian mask generator.
  * **T** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – number of time-steps to split the mask into.

#### step(batch_size=1, seed=None, \*\*kwargs)

Generate time-resolved sequential mask from the sampling mask.

The $n$ sampled lines are split in sequential order into chunks of $\lceil n/T \rceil$ lines
i.e. the $k$-th sampled line is assigned to time-step $\lfloor k / \lceil n/T \rceil \rfloor$.

* **Parameters:**
  * **batch_size** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – batch size.
  * **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – optional seed for the random number generator.
* **Returns:**
  dictionary with key **‘mask’** of shape `(batch_size, C, T, H, W)`.
* **Return type:**
  [dict](https://docs.python.org/3.12/library/stdtypes.html#dict)

<a id="sphx-glr-backref-deepinv-physics-generator-sequentialmaskgenerator"></a>

## Examples using `SequentialMaskGenerator`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
