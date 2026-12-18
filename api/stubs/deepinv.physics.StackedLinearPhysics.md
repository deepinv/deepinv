# StackedLinearPhysics

### *class* deepinv.physics.StackedLinearPhysics(physics_list, reduction='sum', \*\*kwargs)

Bases: [`StackedPhysics`](https://deepinv.org/api/stubs/deepinv.physics.StackedPhysics.md#deepinv.physics.StackedPhysics), [`LinearPhysics`](https://deepinv.org/api/stubs/deepinv.physics.LinearPhysics.md#deepinv.physics.LinearPhysics)

Stacks multiple linear physics operators into a single operator.

The measurements produced by the resulting model are [`deepinv.utils.TensorList`](https://deepinv.org/api/stubs/deepinv.utils.TensorList.md#deepinv.utils.TensorList) objects, where
each entry corresponds to the measurements of the corresponding operator.

See [Combining Physics](https://deepinv.org/user_guide/physics/intro.md#physics-combining) for more information.

* **Parameters:**
  * **physics_list** ([*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.md#deepinv.physics.Physics) *]*) – list of physics operators to stack.
  * **reduction** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – how to combine tensorlist outputs of adjoint operators into single
    adjoint output. Choose between `sum`, `mean` or `None`.

#### A_adjoint(y, \*\*kwargs)

Computes the adjoint of the stacked operator, defined as

$$
A^{\top}y = \sum_{i=1}^{n} A_i^{\top}y_i.
$$

* **Parameters:**
  **y** ([*deepinv.utils.TensorList*](https://deepinv.org/api/stubs/deepinv.utils.TensorList.md#deepinv.utils.TensorList)) – measurements

<a id="sphx-glr-backref-deepinv-physics-stackedlinearphysics"></a>

## Examples using `StackedLinearPhysics`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
