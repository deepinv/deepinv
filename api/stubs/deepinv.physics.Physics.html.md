# Physics

### *class* deepinv.physics.Physics(A=lambda x, \*\*kwargs: ..., noise_model=None, sensor_model=lambda x: ..., solver='gradient_descent', max_iter=50, tol=1e-4, \*\*kwargs)

Bases: [`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)

Parent class for forward operators

It describes the general forward measurement process

$$
y = \noise{\forw{x}}
$$

where $x$ is an image of $n$ pixels, $y$ is the measurements of size $m$,
$A:\xset\mapsto \yset$ is a deterministic mapping capturing the physics of the acquisition
and $N:\yset\mapsto \yset$ is a stochastic mapping which characterizes the noise affecting
the measurements.

* **Parameters:**
  * **A** (*Callable*) – forward operator function which maps an image to the observed measurements $x\mapsto y$.
  * **noise_model** ([*deepinv.physics.NoiseModel*](https://deepinv.org/api/stubs/deepinv.physics.NoiseModel.html.md#deepinv.physics.NoiseModel) *,* *Callable*) – function that adds noise to the measurements $\noise{z}$.
    See the noise module for some predefined functions.
  * **sensor_model** (*Callable*) – function that incorporates any sensor non-linearities to the sensing process,
    such as quantization or saturation, defined as a function $\sensor{z}$, such that
    $y=\sensor{\noise{\forw{x}}}$. By default, the `sensor_model` is set to the identity $\sensor{z}=z$.
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – If the operator does not have a closed form pseudoinverse, the gradient descent algorithm
    is used for computing it, and this parameter fixes the maximum number of gradient descent iterations.
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – If the operator does not have a closed form pseudoinverse, the gradient descent algorithm
    is used for computing it, and this parameter fixes the absolute tolerance of the gradient descent algorithm.
  * **solver** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – least squares solver to use. Only gradient descent is available for non-linear operators.

#### A(x, \*\*kwargs)

Computes forward operator $y = A(x)$ (without noise and/or sensor non-linearities)

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *,*[*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *]*) – signal/image
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) clean measurements

#### A_dagger(y, x_init=None)

Computes an inverse as:

$$
x^* \in \underset{x}{\arg\min} \quad \|\forw{x}-y\|^2.
$$

This function uses gradient descent to find the inverse. It can be overwritten by a more efficient pseudoinverse in cases where closed form formulas exist.

* **Parameters:**
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – a measurement $y$ to reconstruct via the pseudoinverse.
  * **x_init** (*None* *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – initial guess for the reconstruction. If `None` (default) it is set to the adjoint of the forward operator (it it exists) applied to the measurements $y$, i.e., $x_0 = A^{\top}y$.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) The reconstructed image $x$.

#### A_vjp(x, v)

Computes the product between a vector $v$ and the Jacobian of the forward operator $A$ evaluated at $x$, defined as:

$$
A_{vjp}(x, v) = \left. \frac{\partial A}{\partial x}  \right|_x^\top  v.
$$

By default, the Jacobian is computed using automatic differentiation.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – signal/image.
  * **v** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – vector.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) the VJP product between $v$ and the Jacobian.

#### \_\_mul_\_(other)

Concatenates two forward operators $A = A_1\circ A_2$ via the mul operation

The resulting operator keeps the noise and sensor models of $A_1$.

* **Parameters:**
  **other** ([*deepinv.physics.Physics*](#deepinv.physics.Physics)) – Physics operator $A_2$
* **Returns:**
  ([`deepinv.physics.Physics`](#deepinv.physics.Physics)) concatenated operator

#### clone()

Clone the forward operator by performing deepcopy to copy all attributes to new memory.

This method should be favored to `copy.deepcopy` as it works even in
the presence of `torch.Generator` objects. See `this issue
<https://github.com/pytorch/pytorch/issues/43672>` for more details.

#### compute_norm(x, verbose=True)

Computes an estimate of the operator norm of the forward operator $\|A\|_2$ at point `x`.

This function uses the power method to compute the operator norm.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input tensor used to estimate the norm.
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – if `True`, prints the estimated norm.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) estimated operator norm.

#### forward(x, \*\*kwargs)

Computes forward operator

$$
y = N(A(x), \sigma)
$$

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *]*) – signal/image
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) noisy measurements

#### noise(x, \*\*kwargs)

Incorporates noise into the measurements $\tilde{y} = N(y)$

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – clean measurements
  * **noise_level** (*None* *,* [*float*](https://docs.python.org/3.12/library/functions.html#float)) – optional noise level parameter
* **Returns:**
  noisy measurements
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### sensor(x)

Computes sensor non-linearities $y = \eta(y)$

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *,*[*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *]*) – signal/image
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) clean measurements

#### set_ls_solver(solver, max_iter=None, tol=None)

Change default solver for computing the least squares solution:

$$
x^* \in \underset{x}{\arg\min} \quad \|\forw{x}-y\|^2.
$$

* **Parameters:**
  * **solver** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – solver to use. If the physics are non-linear, the only available solver is `'gradient_descent'`.
    For linear operators, the options are `'CG'`, `'lsqr'`, `'BiCGStab'`, `'minres'` and `'lsmr'` (see [`deepinv.optim.linear.least_squares()`](https://deepinv.org/api/stubs/deepinv.optim.linear.least_squares.html.md#deepinv.optim.linear.least_squares) for more details).
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of iterations for the solver.
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – relative tolerance for the solver, stopping when $\|A(x) - y\| < \text{tol} \|y\|$.

#### set_noise_model(noise_model, \*\*kwargs)

Sets the noise model

* **Parameters:**
  **noise_model** (*Callable*) – noise model

#### stack(other)

Stacks two forward operators $A(x) = \begin{bmatrix} A_1(x) \\ A_2(x) \end{bmatrix}$

The measurements produced by the resulting model are [`deepinv.utils.TensorList`](https://deepinv.org/api/stubs/deepinv.utils.TensorList.html.md#deepinv.utils.TensorList) objects, where
each entry corresponds to the measurements of the corresponding operator.

Returns a [`deepinv.physics.StackedPhysics`](https://deepinv.org/api/stubs/deepinv.physics.StackedPhysics.html.md#deepinv.physics.StackedPhysics) object.

See [Combining Physics](https://deepinv.org/user_guide/physics/intro.html.md#physics-combining) for more information.

* **Parameters:**
  **other** ([*deepinv.physics.Physics*](#deepinv.physics.Physics)) – Physics operator $A_2$
* **Returns:**
  ([`deepinv.physics.StackedPhysics`](https://deepinv.org/api/stubs/deepinv.physics.StackedPhysics.html.md#deepinv.physics.StackedPhysics)) stacked operator

#### update(\*\*kwargs)

Update the parameters of the physics: forward operator and noise model.

* **Parameters:**
  **kwargs** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – dictionary of parameters to update.

#### update_parameters(\*\*kwargs)

Update the parameters of the forward operator.

* **Parameters:**
  **kwargs** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – dictionary of parameters to update.

<a id="sphx-glr-backref-deepinv-physics-physics"></a>

## Examples using `Physics`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
