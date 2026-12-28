# AdversarialOptimizer

### *class* deepinv.training.AdversarialOptimizer(optimizer_g, optimizer_d, zero_grad_g_only=False, zero_grad_d_only=False)

Bases: [`object`](https://docs.python.org/3.12/library/functions.html#object)

Optimizer for adversarial training that encapsulates both generator and discriminator’s optimizers.

* **Parameters:**
  * **optimizer_g** ([*torch.optim.Optimizer*](https://docs.pytorch.org/docs/stable/optim.html#torch.optim.Optimizer)) – generator’s torch optimizer
  * **optimizer_d** ([*torch.optim.Optimizer*](https://docs.pytorch.org/docs/stable/optim.html#torch.optim.Optimizer)) – discriminator’s torch optimizer
  * **zero_grad_g_only** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to only zero_grad generator, defaults to `False`
  * **zero_grad_d_only** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to only zero_grad discriminator, defaults to `False`

#### load_state_dict(state_dict)

Load state_dict which must have “G” and “D” keys for generator and discriminator respectively

* **Parameters:**
  **state_dict** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – state_dict with keys “G” and “D”.

#### state_dict(\*args, \*\*kwargs)

Return both generator and discriminator’s state_dicts with keys “G” and “D”.

#### zero_grad(set_to_none=True)

zero_grad generator and discriminator optimizers, optionally only zero_grad one of them.

* **Parameters:**
  **set_to_none** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to set gradients to None, defaults to True

<a id="sphx-glr-backref-deepinv-training-adversarialoptimizer"></a>

## Examples using `AdversarialOptimizer`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
