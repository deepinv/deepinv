# Noise2VoidMaskGenerator

### *class* deepinv.physics.generator.Noise2VoidMaskGenerator(img_size, masked_pixel_ratio=0.02, device=torch.device('cpu'), dtype=torch.float32, rng=None, \*args, \*\*kwargs)

Bases: [`BernoulliSplittingMaskGenerator`](https://deepinv.org/api/stubs/deepinv.physics.generator.BernoulliSplittingMaskGenerator.html.md#deepinv.physics.generator.BernoulliSplittingMaskGenerator)

Generate blind-spot masks for Noise2Void.

Masks for the Noise2Void loss introduced in Krull *et al.*<sup>[1](#footcite-krull2019noise2void)</sup>.
Samples blind spots on a stratified grid.

#### SEE ALSO
[`deepinv.loss.Noise2Void`](https://deepinv.org/api/stubs/deepinv.loss.Noise2Void.html.md#deepinv.loss.Noise2Void)
: Self-supervised denoising loss that uses this generator.

#### TIP
Keep `masked_pixel_ratio` small, around 0.01-0.02.

* **Parameters:**
  * **img_size** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *[*[*int*](https://docs.python.org/3.12/library/functions.html#int) *]*) – size of the tensor to be masked without batch dimension, e.g. of shape `(C, H, W)`.
    Note this can be overridden on-the-fly by passing `img_size` to `step`.
  * **masked_pixel_ratio** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – approximate fraction of pixels to mark as blind spots, must be in `(0, 0.1]`
    (as above this, blind spots would cluster). Default 0.02.
  * **device** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device)) – device where the tensor is stored (default: ‘cpu’).
  * **dtype** ([*torch.dtype*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype)) – the data type of the generated parameters.
  * **rng** ([*torch.Generator*](https://docs.pytorch.org/docs/stable/generated/torch.Generator.html#torch.Generator)) – torch random number generator.

* **References:**

* <a id='footcite-krull2019noise2void'>**[1]**</a> Alexander Krull, Tim-Oliver Buchholz, and Florian Jug. Noise2void-learning denoising from single noisy images. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, 2129–2137. 2019.

#### batch_step(input_mask=None, img_size=None)

Create one blind-spot mask repeated across batch
