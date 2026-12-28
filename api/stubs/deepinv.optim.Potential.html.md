# Potential

### *class* deepinv.optim.Potential(fn=None)

Bases: [`Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)

Base class for a potential $h : \xset \to \mathbb{R}$ to be used in an optimization problem.

Comes with methods to compute the potential gradient, its proximity operator, its convex conjugate (and associated gradient and prox).

* **Parameters:**
  **fn** (*Callable*) – Potential function $h(x)$ to be used in the optimization problem.

#### bregman_prox(x, bregman_potential, \*args, gamma=1.0, stepsize_inter=1.0, max_iter_inter=50, tol_inter=1e-3, \*\*kwargs)

Calculates the (left) Bregman proximity operator of $h$ at $x$, with Bregman potential `bregman_potential`.

$$
\operatorname{prox}^h_{\gamma \regname}(x) = \underset{u}{\text{argmin}} \frac{\gamma}{2}h(u) + D_\phi(u,x)
$$

where $D_\phi(x,y)$ stands for the Bregman divergence with potential $\phi$.

By default, the proximity operator is computed using internal gradient descent.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the proximity operator is computed.
  * **bregman_potential** ([*deepinv.optim.bregman.Bregman*](https://deepinv.org/api/stubs/deepinv.optim.Bregman.html.md#deepinv.optim.Bregman)) – Bregman potential to be used in the Bregman proximity operator.
  * **gamma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – stepsize of the proximity operator.
  * **stepsize_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – stepsize used for internal gradient descent
  * **max_iter_inter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximal number of iterations for internal gradient descent.
  * **tol_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – internal gradient descent has converged when the L2 distance between two consecutive iterates is smaller than tol_inter.
* **Returns:**
  (torch.Tensor) proximity operator $\operatorname{prox}^h_{\gamma \regname}(x)$, computed in $x$.

#### conjugate(x, stepsize_inner=1, max_iter_inner=100, tol_inner=1e-5, \*args, \*\*kwargs)

Computes the convex conjugate potential $h^*(y) = \sup_{x} \langle x, y \rangle - h(x)$.
By default, the conjugate is computed using internal gradient descent.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the conjugate is computed.
  * **stepsize_inner** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – stepsize used for the internal gradient descent used to compute the conjugate. Default is 1.
  * **max_iter_inner** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximal number of iterations for the internal gradient descent used to compute the conjugate. Default is 100.
  * **tol_inner** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – internal gradient descent has converged when the L2 distance between two consecutive iterates is smaller than tol_inner. Default is 1e-5.
* **Returns:**
  (torch.Tensor) conjugate potential $h^*(y)$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### fn(x, \*args, \*\*kwargs)

Computes the value of the potential $h(x)$.

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the potential is computed.
* **Returns:**
  (torch.Tensor) prior $h(x)$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### forward(x, \*args, \*\*kwargs)

Computes the value of the potential $h(x)$.

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the potential is computed.
* **Returns:**
  (torch.Tensor) prior $h(x)$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### grad(x, \*args, \*\*kwargs)

Calculates the gradient of the potential term $h$ at $x$.
By default, the gradient is computed using automatic differentiation.

* **Parameters:**
  **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the gradient is computed.
* **Returns:**
  (torch.Tensor) gradient $\nabla_x h$, computed in $x$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### grad_conj(x, stepsize_inner=1, max_iter_inner=100, tol_inner=1e-5, \*args, \*\*kwargs)

Calculates the gradient of the convex conjugate potential $h^*$ at $x$.
If the potential is convex and differentiable, the gradient of the conjugate is the inverse of the gradient of the potential.
By default, it is computed as the minimizer $z$ of $h(z) - \langle x, z \rangle$, i.e. the solution of
$\nabla h(z) = x$, using internal gradient descent.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the gradient is computed.
  * **stepsize_inner** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – stepsize used for the internal gradient descent used to compute the gradient of the conjugate. Default is 1.
  * **max_iter_inner** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximal number of iterations for the internal gradient descent used to compute the gradient of the conjugate. Default is 100.
  * **tol_inner** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – internal gradient descent has converged when the L2 distance between two consecutive iterates is smaller than tol_inner. Default is 1e-5.
* **Returns:**
  (torch.Tensor) gradient $\nabla_x h^*$, computed in $x$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### prox(x, \*args, gamma=1.0, stepsize_inter=1.0, max_iter_inter=50, tol_inter=1e-3, \*\*kwargs)

Calculates the proximity operator of $h$ at $x$. By default, the proximity operator is computed using internal gradient descent.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the proximity operator is computed.
  * **gamma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – stepsize of the proximity operator.
  * **stepsize_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – stepsize used for internal gradient descent
  * **max_iter_inter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximal number of iterations for internal gradient descent.
  * **tol_inter** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – internal gradient descent has converged when the L2 distance between two consecutive iterates is smaller than tol_inter.
* **Returns:**
  (torch.Tensor) proximity operator $\operatorname{prox}_{\gamma h}(x)$, computed in $x$.

#### prox_conjugate(x, \*args, gamma=1.0, lamb=1.0, \*\*kwargs)

Calculates the proximity operator of the convex conjugate $(\lambda h)^*$ at $x$, using the Moreau formula.

::Warning:: Only valid for convex potential.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Variable $x$ at which the proximity operator is computed.
  * **gamma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – stepsize of the proximity operator.
  * **lamb** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – math:`lambda` parameter in front of $f$
* **Returns:**
  (torch.Tensor) proximity operator $\operatorname{prox}_{\gamma \lambda h)^*}(x)$, computed in $x$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-optim-potential"></a>

## Examples using `Potential`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
