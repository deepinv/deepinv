# DataFidelity

### *class* deepinv.optim.DataFidelity(d=None)

Bases: [`Potential`](https://deepinv.org/api/stubs/deepinv.optim.Potential.html.md#deepinv.optim.Potential)

Base class for the data fidelity term $\distance{A(x)}{y}$ where $A$ is the forward operator,
$x\in\xset$ is a variable and $y\in\yset$ is the data, and where $d$ is a distance function,
from the class [`deepinv.optim.Distance`](https://deepinv.org/api/stubs/deepinv.optim.Distance.html.md#deepinv.optim.Distance).

* **Parameters:**
  **d** (*Callable*) – distance function $d(x, y)$ between a variable $x$ and an observation $y$.
  The distance $\distancename$ is not optional: pass a callable `d` to the constructor or use a subclass instead e.g.,
  [`deepinv.optim.L2`](https://deepinv.org/api/stubs/deepinv.optim.L2.html.md#deepinv.optim.L2).

#### bregman_prox(x, bregman_potential, y, physics, \*args, gamma=1.0, stepsize_inter=1.0, max_iter_inter=50, tol_inter=1e-3, \*\*kwargs)

(Right) Bregman proximal operator of $\gamma \datafid{x}{y}$, with Bregman potential $\phi$.

Compute the Bregman proximity operator of the fidelity term, i.e.

$$
\operatorname{prox}^\phi_{\gamma \datafidname}(x) = \underset{u}{\text{argmin}} \; \gamma \, \datafid{u}{y} + D_\phi(u,x)
$$

where $D_\phi(u,x)$ stands for the Bregman divergence with potential $\phi$.

#### WARNING
If $\phi$ is the squared Euclidean norm ([`deepinv.optim.BregmanL2`](https://deepinv.org/api/stubs/deepinv.optim.BregmanL2.html.md#deepinv.optim.BregmanL2)), this operator
reduces to the [`prox`](#deepinv.optim.DataFidelity.prox). Otherwise, this function will use a
gradient descent method to compute the Bregman proximity operator, which may be slow and not
guaranteed to converge.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the proximity operator is computed.
  * **bregman_potential** ([*deepinv.optim.Bregman*](https://deepinv.org/api/stubs/deepinv.optim.Bregman.html.md#deepinv.optim.Bregman)) – Bregman potential $\phi$ to be used in the Bregman proximity operator.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Data $y$.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – physics model.
  * **gamma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – step size for the proximity operator.
  * **stepsize_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – step size for the internal optimization.
  * **max_iter_inter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of iterations for the internal optimization.
  * **tol_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – tolerance for the internal optimization.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) Bregman proximity operator $\operatorname{prox}^\phi_{\gamma \datafidname}(x)$, computed in $x$.
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### fn(x, y, physics, \*args, \*\*kwargs)

Computes the data fidelity term $\datafid{x}{y} = \distance{\forw{x}}{y}$.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the data fidelity is computed.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Data $y$.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – physics model.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) data fidelity $\datafid{x}{y}$.
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### grad(x, y, physics, \*args, \*\*kwargs)

Calculates the gradient of the data fidelity term $\datafidname$ at $x$.

The gradient is computed using the chain rule:

$$
\nabla_x \distance{\forw{x}}{y} = \left. \frac{\partial A}{\partial x} \right|_x^\top \nabla_u \distance{u}{y},
$$

where $\left. \frac{\partial A}{\partial x} \right|_x$ is the Jacobian of $A$ at $x$, and $\nabla_u \distance{u}{y}$ is computed using `grad_d` with $u = \forw{x}$. The multiplication is computed using the `A_vjp` method of the physics.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the gradient is computed.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Data $y$.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – physics model.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) gradient $\nabla_x \datafid{x}{y}$, computed in $x$.
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### prox(x, y, physics, gamma=1.0, stepsize_inter=1.0, max_iter_inter=50, tol_inter=1e-3, \*\*kwargs)

Proximal operator of $\gamma \datafid{x}{y}$

Compute the proximal operator of the fidelity term $\operatorname{prox}_{\gamma \datafidname}$, i.e.

$$
\operatorname{prox}_{\gamma \datafidname}(x) = \underset{u}{\text{argmin}} \; \gamma \, d(\forw{u},y)+\frac{1}{2}\|u-x\|_2^2
$$

#### WARNING
If the proximity operator is not available in closed form, this function will use a
gradient descent method to compute the proximity operator, which may be slow and not guaranteed to converge.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the proximity operator is computed.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Data $y$.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – physics model.
  * **gamma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – step size for the proximity operator.
  * **stepsize_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – step size for the internal optimization.
  * **max_iter_inter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of iterations for the internal optimization.
  * **tol_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – tolerance for the internal optimization.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) proximity operator computed in $x$.
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### prox_conjugate(x, y, physics, \*args, gamma=1.0, lamb=1.0, \*\*kwargs)

Proximal operator of the convex conjugate of $\lambda \datafidname$.

Compute $\operatorname{prox}_{\gamma (\lambda \datafidname)^*}$ using the Moreau identity

$$
\operatorname{prox}_{\gamma (\lambda \datafidname)^*}(x) = x - \gamma \operatorname{prox}_{\frac{\lambda}{\gamma} \datafidname}\left(\frac{x}{\gamma}\right)
$$

where $\operatorname{prox}_{\gamma \datafidname}$ is computed with
[`prox`](#deepinv.optim.DataFidelity.prox).

#### WARNING
The Moreau identity is only valid if the data fidelity term is convex.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the proximity operator is computed.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Data $y$.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – physics model.
  * **gamma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – step size for the proximity operator.
  * **lamb** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – $\lambda$ parameter in front of $\datafidname$.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) proximity operator $\operatorname{prox}_{\gamma (\lambda \datafidname)^*}(x)$, computed in $x$.
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-optim-datafidelity"></a>

## Examples using `DataFidelity`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
