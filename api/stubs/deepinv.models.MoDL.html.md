# MoDL

### *class* deepinv.models.MoDL(denoiser=None, num_iter=3, apply_denoiser_first=None)

Bases: [`BaseOptim`](https://deepinv.org/api/stubs/deepinv.optim.BaseOptim.html.md#deepinv.optim.BaseOptim)

MoDL unfolded network.

The model is a simple unrolled network using half-quadratic splitting
where the prox is replaced by a trainable denoising prior.

This was proposed for MRI reconstruction in Aggarwal *et al.*<sup>[1](#footcite-aggarwal2018modl)</sup>.

* **Parameters:**
  * **denoiser** ([*Denoiser*](https://deepinv.org/api/stubs/deepinv.models.Denoiser.html.md#deepinv.models.Denoiser) *,* [*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – backbone denoiser model. If `None`, uses [`deepinv.models.DnCNN`](https://deepinv.org/api/stubs/deepinv.models.DnCNN.html.md#deepinv.models.DnCNN)
  * **num_iter** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – number of unfolded layers (“cascades”), defaults to 3.
  * **apply_denoiser_first** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – if `True` (default), the denoiser is applied before the data consistency step in each cascade, as in the original MoDL paper. If `False`, the data consistency step is applied first.

* **References:**

* <a id='footcite-aggarwal2018modl'>**[1]**</a> Hemant K Aggarwal, Merry P Mani, and Mathews Jacob. Modl: model-based deep learning architecture for inverse problems. *IEEE transactions on medical imaging*, 38(2):394–405, 2018.

<a id="sphx-glr-backref-deepinv-models-modl"></a>

## Examples using `MoDL`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
