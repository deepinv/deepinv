# conjugate_gradient

### deepinv.optim.linear.conjugate_gradient(A, b, max_iter=100, tol=1e-6, eps=None, parallel_dim=0, init=None, verbose=False, stagtol=None)

Standard conjugate gradient algorithm.

It solves the linear system $Ax=b$, where $A$ is a (square) linear operator and $b$ is a tensor.

For more details see: [http://en.wikipedia.org/wiki/Conjugate_gradient_method](http://en.wikipedia.org/wiki/Conjugate_gradient_method)

#### NOTE
A stagnation eps (configured via `stagtol`) is used to prevent the algorithm from entering an infinite loop when numerical precision limits prevent further progress.
This condition is verified via the norm of the search update: $\frac{\|x_{k+1} - x_k\|_2}{\|x_k\|_2} \leq \text{stagtol}$.

* **Parameters:**
  * **A** (*Callable*) – Linear operator as a callable function, has to be square!
  * **b** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input tensor of shape (B, …)
  * **max_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of CG iterations
  * **tol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – relative tolerance for stopping the CG algorithm based on the size of the residual: $\frac{\|b - Ax_k\|_2}{\|b\|_2} \leq \text{tol}$.
  * **stagtol** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – absolute tolerance for stopping the CG algorithm if iterates stagnate, default via dtype precision.
  * **eps** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – a small value added to the (squared) denominators for numerical stability.
    If `None` (default), it is set precision-dependently to `finfo(b.dtype).eps ** 2`,
    which guards against division by zero at convergence/breakdown without capping the
    attainable accuracy (a fixed constant here would floor the residual at `~sqrt(eps)`).
  * **parallel_dim** (*None* *,* [*int*](https://docs.python.org/3.12/library/functions.html#int) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*int*](https://docs.python.org/3.12/library/functions.html#int) *]*) – dimensions to be considered as batch dimensions. If None, all dimensions are considered as batch dimensions.
  * **init** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – Optional initial guess.
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Output progress information in the console.
* **Returns:**
  [`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) $x$ of shape (B, …) verifying $Ax=b$.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)
