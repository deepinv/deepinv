# LinearPhysics

### *class* deepinv.physics.LinearPhysics(A=lambda x, \*\*kwargs: ..., A_adjoint=None, img_size=None, noise_model=ZeroNoise(), sensor_model=lambda x: ..., max_iter=50, tol=1e-4, solver='lsqr', implicit_backward_solver=True, device='cpu', \*\*kwargs)

Bases: [`Physics`](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)

Parent class for linear operators.

It describes the linear forward measurement process of the form

$$
y = N(A(x))
$$

where $x$ is an image of $n$ pixels, $y$ is the measurements of size $m$,
$A:\xset\mapsto \yset$ is a deterministic linear mapping capturing the physics of the acquisition
and $N:\yset\mapsto \yset$ is a stochastic mapping which characterizes the noise affecting
the measurements.

* **Parameters:**
  * **A** (*Callable*) – forward operator function which maps an image to the observed measurements $x\mapsto y$.
    It is recommended to normalize it to have unit norm.
  * **A_adjoint** (*None* *|* *Callable*) – transpose of the forward operator, which should verify the adjointness test.
    By default, it is set to `None`, which means that the adjoint is computed automatically using [`deepinv.physics.adjoint_function()`](https://deepinv.org/api/stubs/deepinv.physics.adjoint_function.html.md#deepinv.physics.adjoint_function).
    This automatic adjoint is computed using automatic differentiation, which is slower than a closed form adjoint, and can
    have a larger memory footprint. If you want to use the automatic adjoint, you should set the `img_size` parameter
    If you have a closed form for the adjoint, you can pass it as a callable function or rewrite the class method.
  * **img_size** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple)) – (optional, only required if A_adjoint is not provided) Size of the signal/image `x`, e.g. `(C, ...)` where `C` is the number of channels and `...` are the spatial dimensions,
    used for the automatic adjoint computation.
  * **noise_model** (*Callable*) – function that adds noise to the measurements $N(z)$.
    See the noise module for some predefined functions.
  * **sensor_model** (*Callable*) – function that incorporates any sensor non-linearities to the sensing process,
    such as quantization or saturation, defined as a function $\eta(z)$, such that
    $y=\eta\left(N(A(x))\right)$. By default, the sensor_model is set to the identity $\eta(z)=z$.
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – If the operator does not have a closed form pseudoinverse, the conjugate gradient algorithm
    is used for computing it, and this parameter fixes the maximum number of conjugate gradient iterations.
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – If the operator does not have a closed form pseudoinverse, a least squares algorithm
    is used for computing it, and this parameter fixes the relative tolerance of the least squares algorithm.
  * **solver** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – least squares solver to use. Choose between `'CG'`, `'lsqr'`, `'BiCGStab'`, `'minres'` and `'lsmr'`. See [`deepinv.optim.linear.least_squares()`](https://deepinv.org/api/stubs/deepinv.optim.linear.least_squares.html.md#deepinv.optim.linear.least_squares) for more details.
  * **implicit_backward_solver** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – If `True`, uses implicit differentiation for computing gradients through the [`deepinv.physics.LinearPhysics.A_dagger()`](#deepinv.physics.LinearPhysics.A_dagger) and [`deepinv.physics.LinearPhysics.prox_l2()`](#deepinv.physics.LinearPhysics.prox_l2), using [`deepinv.optim.linear.least_squares_implicit_backward()`](https://deepinv.org/api/stubs/deepinv.optim.linear.least_squares_implicit_backward.html.md#deepinv.optim.linear.least_squares_implicit_backward) instead of [`deepinv.optim.linear.least_squares()`](https://deepinv.org/api/stubs/deepinv.optim.linear.least_squares.html.md#deepinv.optim.linear.least_squares). This can significantly reduce memory consumption, especially when using many iterations. If `False`, uses the standard autograd mechanism, which can be memory-intensive. Default is `True`.
  * **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – cpu or cuda, every registered buffer and module parameters are recursively pushed onto the device during initialization.

* **Examples:**
  Blur operator with a basic averaging filter applied to a 32x32 black image with
  a single white pixel in the center:
  ```pycon
  >>> from deepinv.physics.blur import Blur, Downsampling
  >>> x = torch.zeros((1, 1, 32, 32)) # Define black image of size 32x32
  >>> x[:, :, 16, 16] = 1 # Define one white pixel in the middle
  >>> w = torch.ones((1, 1, 3, 3)) / 9 # Basic 3x3 averaging filter
  >>> physics = Blur(filter=w)
  >>> y = physics(x)
  ```

  Linear operators can also be stacked. The measurements produced by the resulting
  model are [`deepinv.utils.TensorList`](https://deepinv.org/api/stubs/deepinv.utils.TensorList.html.md#deepinv.utils.TensorList) objects, where each entry corresponds to the
  measurements of the corresponding operator (see [Combining Physics](https://deepinv.org/user_guide/physics/intro.html.md#physics-combining) for more information):
  ```pycon
  >>> physics1 = Blur(filter=w)
  >>> physics2 = Downsampling(img_size=((1, 32, 32)), filter="gaussian", factor=4)
  >>> physics = physics1.stack(physics2)
  >>> y = physics(x)
  ```

  Linear operators can also be composed by multiplying them:
  ```pycon
  >>> physics = physics1 * physics2
  >>> y = physics(x)
  ```

  Linear operators also come with an adjoint, a pseudoinverse, and proximal operators in a given norm:
  ```pycon
  >>> from deepinv.loss.metric import PSNR
  >>> physics = Blur(filter=w, padding='circular')
  >>> y = physics(x) # Compute measurements
  >>> x_dagger = physics.A_dagger(y) # Compute linear pseudoinverse
  >>> x_prox = physics.prox_l2(torch.zeros_like(x), y, 1.) # Compute prox at x=0
  >>> PSNR()(x, x_prox) > PSNR()(x, y) # Should be closer to the original
  tensor([True])
  ```

  The adjoint can be generated automatically using the [`deepinv.physics.adjoint_function()`](https://deepinv.org/api/stubs/deepinv.physics.adjoint_function.html.md#deepinv.physics.adjoint_function) method
  which relies on automatic differentiation, at the cost of a few extra computations per adjoint call:
  ```pycon
  >>> from deepinv.physics import LinearPhysics, adjoint_function
  >>> A = lambda x: torch.roll(x, shifts=(1,1), dims=(2,3)) # Shift image by one pixel
  >>> physics = LinearPhysics(A=A, A_adjoint=adjoint_function(A, (4, 1, 5, 5)))
  >>> x = torch.randn((4, 1, 5, 5))
  >>> y = physics(x)
  >>> torch.allclose(physics.A_adjoint(y), x) # We have A^T(A(x)) = x
  True
  ```

#### A_A_adjoint(y, \*\*kwargs)

A helper function that computes $A A^{\top}y$.

This function can speed up computation when $A A^{\top}$ is available in closed form.
Otherwise it just calls [`deepinv.physics.Physics.A()`](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics.A) and [`deepinv.physics.LinearPhysics.A_adjoint()`](#deepinv.physics.LinearPhysics.A_adjoint).

* **Parameters:**
  **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurement.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) the product $AA^{\top}y$.

#### A_adjoint(y, \*\*kwargs)

Computes transpose of the forward operator $\tilde{x} = A^{\top}y$.
If $A$ is linear, it should be the exact transpose of the forward matrix.

#### NOTE
If the problem is non-linear, there is not a well-defined transpose operation,
but defining one can be useful for some reconstruction networks, such as [`deepinv.models.ArtifactRemoval`](https://deepinv.org/api/stubs/deepinv.models.ArtifactRemoval.html.md#deepinv.models.ArtifactRemoval).

* **Parameters:**
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements.
  * **params** (*None* *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – optional additional parameters for the adjoint operator.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) linear reconstruction $\tilde{x} = A^{\top}y$.

#### A_adjoint_A(x, \*\*kwargs)

A helper function that computes $A^{\top}Ax$.

This function can speed up computation when $A^{\top}A$ is available in closed form.
Otherwise it just calls [`deepinv.physics.Physics.A()`](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics.A) and [`deepinv.physics.LinearPhysics.A_adjoint()`](#deepinv.physics.LinearPhysics.A_adjoint).

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – signal/image.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) the product $A^{\top}Ax$.

#### A_dagger(y, solver='CG', max_iter=None, tol=None, verbose=False, \*\*kwargs)

Computes the solution in $x$ to $y = Ax$ using a least squares solver.

This function can be overwritten by a more efficient pseudoinverse in cases where closed form formulas exist.

* **Parameters:**
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – a measurement $y$ to reconstruct via the pseudoinverse.
  * **solver** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – least squares solver to use. Choose between `'CG'`, `'lsqr'`, `'BiCGStab'`, `'minres'` and `'lsmr'`. See [`deepinv.optim.linear.least_squares()`](https://deepinv.org/api/stubs/deepinv.optim.linear.least_squares.html.md#deepinv.optim.linear.least_squares) for more details.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) The reconstructed image $x$.

#### A_vjp(x, v)

Computes the product between a vector $v$ and the Jacobian of the forward operator $A$ evaluated at $x$, defined as:

$$
A_{vjp}(x, v) = \left. \frac{\partial A}{\partial x}  \right|_x^\top  v = \conj{A} v.
$$

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – signal/image.
  * **v** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – vector of the size of the measurements.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) the VJP product between $v$ and the Jacobian.

#### \_\_mul_\_(other, \*\*kwargs)

Concatenates two linear forward operators $A = A_1 \circ A_2$ via the \* operation

The resulting linear operator keeps the noise and sensor models of $A_1$.

* **Parameters:**
  **other** ([*deepinv.physics.LinearPhysics*](#deepinv.physics.LinearPhysics)) – Physics operator $A_2$
* **Returns:**
  ([`deepinv.physics.LinearPhysics`](#deepinv.physics.LinearPhysics)) concatenated operator

#### adjointness_test(u=None, img_size=None, num_samples=1, device=None, dtype=None, \*\*kwargs)

Numerically check that the implemented adjoint $B$ (i.e. [`A_adjoint()`](#deepinv.physics.LinearPhysics.A_adjoint)) is indeed the adjoint $A^{\top}$ of $A$.

Computes a Monte Carlo estimate of the relative error

$$
\frac{\| A - B^{\top}\|_F}{\| A \|_F}
$$

using that $\mathbb{E}_{u,v} |u^{\top} M v|^2 = \|M\|_F^2$ for standard Gaussian random vectors $u$ and $v$.
The numerator is estimated as $\sqrt{\mathbb{E}_{u,v} |v^{\top} A u - u^{\top} B v|^2}$
and the denominator as $\sqrt{\mathbb{E}_{u,v} |v^{\top} A u|^2}$,
where the expectations are approximated with `num_samples` samples.

* **Parameters:**
  * **img_size** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple)) – Size of the signal/image `x`, e.g. `(C, ...)` where `C` is the number of channels and `...` are the spatial dimensions,
  * **u** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *,* *None*) – (optional, only required if img_size is not provided) input tensor to the physics, only used to extract the `img_size`, `device` and `dtype`
  * **num_samples** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – number of random samples to use for the estimate. The more samples, the more accurate the estimate.
  * **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* *None*) – device to use for the computation. If `None`, uses the device of the u (if provided), otherwise sets to `cpu`.
  * **dtype** ([*torch.dtype*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype) *,* *None*) – dtype of the random input. If `None`, uses the dtype of `u` (if provided), otherwise `torch.float`.
* **Returns:**
  a scalar relative error that should be theoretically 0. For exact adjointness, it should be of the order of the chosen dtype precision (i.e. single or double).

#### compute_norm(x0, max_iter=100, tol=1e-3, verbose=True, squared=True, \*\*kwargs)

Computes the spectral $\ell_2$ norm (Lipschitz constant) of the operator $A$.

#### WARNING
By default, for backward compatibility, this method computes the **squared** spectral norm of $A$,
i.e., $\|A^{\top}A\|_2$. This behavior is deprecated and will change in a future version.
Set `squared=False` to compute the non-squared spectral norm $\|A\|_2$, or use
[`compute_sqnorm()`](#deepinv.physics.LinearPhysics.compute_sqnorm) to explicitly compute the squared norm.

Uses the [power method](https://en.wikipedia.org/wiki/Power_iteration).

* **Parameters:**
  * **x0** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – an unbatched tensor sharing its shape, dtype and device with the initial iterate of the algorithm (its values are ignored)
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of iterations
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – relative variation criterion for convergence
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – print information
  * **squared** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – If `True` (default, deprecated), computes $\|A^{\top}A\|_2$ (squared spectral norm of $A$).
    Use [`compute_sqnorm()`](#deepinv.physics.LinearPhysics.compute_sqnorm) instead.
    If `False`, computes $\|A\|_2$ (spectral norm of $A$).
  * **kwargs** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – optional parameters for the forward operator
* **Returns:**
  (torch.Tensor) spectral norm. If `squared=True`, returns $\|A^{\top}A\|_2$ (squared spectral norm of $A$).
  If `squared=False`, returns $\|A\|_2$ (spectral norm of $A$).
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### compute_sqnorm(x0, `*`, max_iter=100, tol=1e-3, verbose=True, rng=None, \*\*kwargs)

Computes the squared spectral $\ell_2$ norm of the operator $A$.

This is equivalent to computing the spectral norm of $A^{\top}A$, i.e., $\|A^{\top}A\|_2$.

Uses the [power method](https://en.wikipedia.org/wiki/Power_iteration).

* **Parameters:**
  * **x0** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – an unbatched tensor sharing its shape, dtype and device with the initial iterate of the algorithm (its values are ignored)
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of iterations
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – relative variation criterion for convergence
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – print information
  * **kwargs** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – optional parameters for the forward operator
* **Returns:**
  (torch.Tensor) squared spectral norm of $A$, i.e., $\|A^{\top}A\|_2 = \|A\|_2^2$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### condition_number(x, max_iter=500, tol=1e-6, verbose=False, \*\*kwargs)

Computes an approximation of the condition number of the linear operator $A$.

Uses the LSQR algorithm, see [`deepinv.optim.linear.lsqr()`](https://deepinv.org/api/stubs/deepinv.optim.linear.lsqr.html.md#deepinv.optim.linear.lsqr) for more details.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Any input tensor (e.g. random)
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of iterations
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – relative variation criterion for convergence
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – print information
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) condition number of the operator

#### *property* device *: [device](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) | [str](https://docs.python.org/3.12/library/stdtypes.html#str)*

Returns the device where the physics parameters/buffers are stored.

* **Returns:**
  device of the physics parameters.

#### prox_l2(z, y, gamma, solver='CG', max_iter=None, tol=None, verbose=False, \*\*kwargs)

Computes proximal operator of $f(x) = \frac{1}{2}\|Ax-y\|^2$, i.e.,

$$
\underset{x}{\arg\min} \; \frac{\gamma}{2}\|Ax-y\|^2 + \frac{1}{2}\|x-z\|^2
$$

* **Parameters:**
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements tensor
  * **z** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *,* [*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*int*](https://docs.python.org/3.12/library/functions.html#int) *,* *None*) – signal tensor
  * **gamma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – hyperparameter of the proximal operator
  * **solver** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – solver to use for the proximal operator, see [`deepinv.optim.linear.least_squares()`](https://deepinv.org/api/stubs/deepinv.optim.linear.least_squares.html.md#deepinv.optim.linear.least_squares) for details
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of iterations for iterative solvers
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – tolerance for iterative solvers
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to print information during the solver execution
  * **scale** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – scale at which to apply the physics operator
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) estimated signal tensor

#### stack(other)

Stacks forward operators $A = \begin{bmatrix} A_1 \\ A_2 \end{bmatrix}$.

The measurements produced by the resulting model are [`deepinv.utils.TensorList`](https://deepinv.org/api/stubs/deepinv.utils.TensorList.html.md#deepinv.utils.TensorList) objects, where
each entry corresponds to the measurements of the corresponding operator.

#### NOTE
When using the `stack` operator between two noise objects, the operation will retain only the second
noise.

See [Combining Physics](https://deepinv.org/user_guide/physics/intro.html.md#physics-combining) for more information.

* **Parameters:**
  **other** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – Physics operator $A_2$
* **Returns:**
  ([`deepinv.physics.StackedPhysics`](https://deepinv.org/api/stubs/deepinv.physics.StackedPhysics.html.md#deepinv.physics.StackedPhysics)) stacked operator

<a id="sphx-glr-backref-deepinv-physics-linearphysics"></a>

## Examples using `LinearPhysics`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
