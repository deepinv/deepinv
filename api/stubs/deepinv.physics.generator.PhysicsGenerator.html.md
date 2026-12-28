# PhysicsGenerator

### *class* deepinv.physics.generator.PhysicsGenerator(step=lambda \*\*kwargs: ..., rng=None, device='cpu', dtype=torch.float32, \*\*kwargs)

Bases: [`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)

Base class for parameter generation of physics parameters.

Physics generators are used to generate the parameters $\theta$ of (parameter-dependent) forward operators.

Generators can be summed to create larger generators via [`deepinv.physics.generator.PhysicsGenerator.__add__()`](#deepinv.physics.generator.PhysicsGenerator.__add__),
or mixed to create a generator that randomly selects them via [`deepinv.physics.generator.GeneratorMixture`](https://deepinv.org/api/stubs/deepinv.physics.generator.GeneratorMixture.html.md#deepinv.physics.generator.GeneratorMixture).

* **Parameters:**
  * **step** (*Callable*) – a function that generates the parameters of the physics, e.g.,
    the filter of the [`deepinv.physics.Blur`](https://deepinv.org/api/stubs/deepinv.physics.Blur.html.md#deepinv.physics.Blur). This function should return the parameters in a dictionary with
    the corresponding key and value pairs.
  * **rng** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator)) – (optional) a pseudorandom random number generator for the parameter generation.
    If `None`, the default Generator of PyTorch will be used.
  * **device** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – cpu or cuda
  * **dtype** ([*torch.dtype*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype)) – the data type of the generated parameters

* **Examples:**
  Generating blur and noise levels:
  ```pycon
  >>> import torch
  >>> from deepinv.physics.generator import MotionBlurGenerator, SigmaGenerator
  >>> # combine a PhysicsGenerator for blur and noise level parameters
  >>> generator = MotionBlurGenerator(psf_size = (3, 3), num_channels = 1) + SigmaGenerator()
  >>> params_dict = generator.step(batch_size=1, seed=0) # dict_keys(['filter', 'sigma'])
  >>> print(params_dict['filter'])
  tensor([[[[0.0000, 0.1006, 0.0000],
            [0.0000, 0.8994, 0.0000],
            [0.0000, 0.0000, 0.0000]]]])
  >>> print(params_dict['sigma'])
  tensor([0.2532])
  ```

#### \_\_add_\_(other)

Creates a new generator from the sum of two generators.

* **Parameters:**
  **other** (*Generator*) – the other generator to be added.
* **Returns:**
  A new generator that generates a larger dictionary with parameters of the two generators.

#### average(n=2000, batch_size=1, \*\*kwargs)

Calculate average of physics generator.

* **Parameters:**
  * **n** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – number of samples to average over, defaults to 2000
  * **batch_size** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – number of samples to compute in parallel, higher means faster but more costly memory-wise, defaults to 1
  * **kwargs** – kwargs to pass to `step` method.
* **Returns:**
  A dictionary with the new parameters, that is `{param_name: param_value}`.
* **Return type:**
  [dict](https://docs.python.org/3.12/library/stdtypes.html#dict)

#### reset_rng()

Reset the random number generator to its initial state.

#### rng_manual_seed(seed=None)

Sets the seed for the random number generator.

* **Parameters:**
  **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – the seed to set for the random number generator. If string passed,
  generate seed from the hash of the string.
  If not provided, the current state of the random number generator is used.
  Note: The `torch.manual_seed` is triggered when a the random number generator is not initialized.

#### step(batch_size=1, seed=None, \*\*kwargs)

Generates a batch of parameters for the forward operator.

* **Parameters:**
  * **batch_size** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the number of samples to generate.
  * **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed for the random number generator.
* **Returns:**
  A dictionary with the new parameters, that is `{param_name: param_value}`.
* **Return type:**
  [dict](https://docs.python.org/3.12/library/stdtypes.html#dict)

<a id="sphx-glr-backref-deepinv-physics-generator-physicsgenerator"></a>

## Examples using `PhysicsGenerator`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
