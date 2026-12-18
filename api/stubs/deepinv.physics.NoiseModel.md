# NoiseModel

### *class* deepinv.physics.NoiseModel(noise_model=None, rng=None)

Bases: [`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)

Base class for noise model.

Noise models can be combined via [`deepinv.physics.NoiseModel.__mul__()`](#deepinv.physics.NoiseModel.__mul__).

* **Parameters:**
  * **noise_model** (*Callable*) – noise model function $N(y)$.
  * **rng** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator) *,* *None*) – (optional) a pseudorandom random number generator for the parameter generation.
    If provided, it should be on the same device as the input.

#### \_\_mul_\_(other)

Concatenates two noise $N = N_1 \circ N_2$ via the mul operation

The resulting operator will add the noise from both noise models and keep the `rng` of $N_1$.

* **Parameters:**
  **other** ([*deepinv.physics.NoiseModel*](#deepinv.physics.NoiseModel)) – Physics operator $A_2$
* **Returns:**
  (deepinv.physics.NoiseModel) concatenated operator

#### forward(input, seed=None)

Add noise to the input

* **Parameters:**
  * **input** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input tensor
  * **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed for the random number generator.

#### poisson(input, seed=None)

Equivalent to `torch.poisson` but supports a pseudorandom number generator argument, also on MPS devices.

* **Parameters:**
  * **input** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – rate of the Poisson distribution.
  * **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed for the random number generator, if `rng` is provided.

#### rand_like(input, seed=None)

Equivalent to `torch.rand_like` but supports a pseudorandom number generator argument.

* **Parameters:**
  **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed for the random number generator, if `rng` is provided.

#### randn_like(input, seed=None)

Equivalent to `torch.randn_like` but supports a pseudorandom number generator argument.

* **Parameters:**
  **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed for the random number generator, if `rng` is provided.

#### reset_rng()

Reset the random number generator to its initial state.

#### rng_manual_seed(seed=None)

Sets the seed for the random number generator.

* **Parameters:**
  **seed** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – the seed to set for the random number generator.
  If not provided, the current state of the random number generator is used.
  .. note:: The seed will be ignored if the random number generator is not initialized.

#### update_parameters(\*\*kwargs)

Update the parameters of the noise model.

* **Parameters:**
  **kwargs** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – dictionary of parameters to update.

<a id="sphx-glr-backref-deepinv-physics-noisemodel"></a>

## Examples using `NoiseModel`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
