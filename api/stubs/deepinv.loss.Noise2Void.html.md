# Noise2Void

### *class* deepinv.loss.Noise2Void(metric=None, masked_pixel_ratio=0.02, window_size=11, mask_generator=None)

Bases: [`SplittingLoss`](https://deepinv.org/api/stubs/deepinv.loss.SplittingLoss.html.md#deepinv.loss.SplittingLoss)

Noise2Void self-supervised denoising loss.

Trains a denoiser on noisy data only (i.e. without ground truth) following Krull *et al.*<sup>[1](#footcite-krull2019noise2void)</sup>.

Noise2Void randomly masks a few blind-spot pixels in the network input and the loss tries to predict them:

$$
\| M \odot (R(\tilde{y}) - y) \|^2
$$

where $M$ is the blind-spot mask, $\tilde{y}$ the masked input, $y$
the noisy measurement and $R$ the network. As the noise is assumed pixel-wise independent,
the network cannot copy the noise and learns the underlying signal.

#### NOTE
Only supports [`deepinv.physics.Denoising`](https://deepinv.org/api/stubs/deepinv.physics.Denoising.html.md#deepinv.physics.Denoising) physics.

#### WARNING
Call [`adapt_model`](#deepinv.loss.Noise2Void.adapt_model) before training.
At evaluation, the full image is denoised without masking.

* **Parameters:**
  * **metric** ([*Metric*](https://deepinv.org/api/stubs/deepinv.loss.metric.Metric.html.md#deepinv.loss.metric.Metric) *,* [*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – metric used for computing the loss. Default MSE.
  * **masked_pixel_ratio** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – approximate fraction of pixels used as blind spots. Ignored if `mask_generator` is passed.
  * **window_size** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – side length of the neighborhood window used for pixel replacement.
  * **mask_generator** ([*deepinv.physics.generator.Noise2VoidMaskGenerator*](https://deepinv.org/api/stubs/deepinv.physics.generator.Noise2VoidMaskGenerator.html.md#deepinv.physics.generator.Noise2VoidMaskGenerator) *,* *None*) – blind-spot mask generator. If `None`, a [`deepinv.physics.generator.Noise2VoidMaskGenerator`](https://deepinv.org/api/stubs/deepinv.physics.generator.Noise2VoidMaskGenerator.html.md#deepinv.physics.generator.Noise2VoidMaskGenerator) is created with `masked_pixel_ratio`.

* **References:**

* <a id='footcite-krull2019noise2void'>**[1]**</a> Alexander Krull, Tim-Oliver Buchholz, and Florian Jug. Noise2void-learning denoising from single noisy images. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, 2129–2137. 2019.

#### *class* Noise2VoidModel(model, mask_generator, masked_pixel_ratio, window_size, eval_split_input=False)

Bases: [`SplittingModel`](https://deepinv.org/api/stubs/deepinv.loss.SplittingLoss.html.md#deepinv.loss.SplittingLoss.SplittingModel)

Model wrapper for Noise2Void.

Performs blind-spot masking with neighbor replacement at the input during
training. At evaluation, the full (unmasked) measurement is denoised.

* **Parameters:**
  * **model** ([*deepinv.models.Reconstructor*](https://deepinv.org/api/stubs/deepinv.models.Reconstructor.html.md#deepinv.models.Reconstructor)) – base denoiser. Must be a blind denoiser.
  * **mask_generator** ([*deepinv.physics.generator.Noise2VoidMaskGenerator*](https://deepinv.org/api/stubs/deepinv.physics.generator.Noise2VoidMaskGenerator.html.md#deepinv.physics.generator.Noise2VoidMaskGenerator) *,* *None*) – blind-spot mask generator, created lazily if `None`.
  * **masked_pixel_ratio** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – approximate fraction of blind-spot pixels.
  * **window_size** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – side length of the neighborhood window.
  * **eval_split_input** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – if `False` (default), denoise the full image at eval time.

#### adapt_model(model)

Wrap the model to perform blind-spot input masking.

* **Parameters:**
  **model** ([*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – Reconstruction model.
* **Returns:**
  ([`torch.nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) Model adapted for Noise2Void training.
* **Return type:**
  [Noise2VoidModel](#deepinv.loss.Noise2Void.Noise2VoidModel)

#### forward(x_net, y, physics, model, \*\*kwargs)

Computes the Noise2Void loss on the blind-spot pixels.

* **Parameters:**
  * **x_net** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – reconstructions.
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – forward operator (denoising).
  * **model** ([*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – adapted reconstruction model.
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) loss.

#### *property* name *: [bool](https://docs.python.org/3.12/library/functions.html#bool)*

The name of the loss function. This attribute is deprecated in favor of the class name and it will be removed in a future version.

<a id="sphx-glr-backref-deepinv-loss-noise2void"></a>

## Examples using `Noise2Void`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
