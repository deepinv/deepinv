# lsmr

### deepinv.optim.linear.lsmr(A, AT, b, eta=0.0, x0=None, tol=1e-6, conlim=None, max_iter=100, parallel_dim=0, restart=None, verbose=False, stagtol=None, \*\*kwargs)

LSMR algorithm for solving linear systems.

Code adapted from SciPy’s implementation of LSMR: [https://github.com/scipy/scipy/blob/v1.15.1/scipy/sparse/linalg/_isolve/lsmr.py](https://github.com/scipy/scipy/blob/v1.15.1/scipy/sparse/linalg/_isolve/lsmr.py)

The function solves the linear system $\min_x \|Ax-b\|^2 + \eta \|x-x_0\|^2$ in the least squares sense
using the LSMR algorithm of Fong and Saunders [[52](https://deepinv.org/user_guide/other/biblio.html.md#id174)].

#### NOTE
A stagnation eps (configured via `stagtol`) is used to prevent the algorithm from entering an infinite loop when numerical precision limits prevent further progress.
This condition is verified via the norm of the search update: $\frac{\|x_{k+1} - x_k\|_2}{\|x_k\|_2} \leq \text{stagtol}$.

* **Parameters:**
  * **A** (*Callable*) – Linear operator as a callable function.
  * **AT** (*Callable*) – Adjoint operator as a callable function.
  * **b** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input  of shape (B, …)
  * **eta** ([*float*](https://docs.python.org/3.12/library/functions.html#float) *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – damping parameter $eta \geq 0$. Can be batched (shape (B, …)) or a scalar.
  * **x0** (*None* *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Optional $x_0$, which is also used as the initial guess.
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – relative tolerance for stopping the LSMR algorithm based on the size of the residual: $\frac{\|b - Ax_k\|_2}{\|b\|_2} \leq \text{tol}$.
  * **stagtol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – absolute tolerance for stopping the LSMR algorithm if iterates stagnate, default via dtype precision.
  * **conlim** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – maximum value of the condition number of the system, default via dtype precision.
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of LSMR iterations.
  * **parallel_dim** (*None* *,* [*int*](https://docs.python.org/3.12/library/functions.html#int) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*int*](https://docs.python.org/3.12/library/functions.html#int) *]*) – dimensions to be considered as batch dimensions. If None, all dimensions are considered as batch dimensions.
  * **restart** (*None* *,* [*int*](https://docs.python.org/3.12/library/functions.html#int)) – cycle of iterations to restart the algorithm to avoid loss of orthogonality.
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Output progress information in the console.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) $x$ of shape (B, …), ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) condition number of the system.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)
