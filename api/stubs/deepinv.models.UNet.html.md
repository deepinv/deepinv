# UNet

### *class* deepinv.models.UNet(in_channels=1, out_channels=1, residual=True, circular_padding=False, cat=True, bias=True, batch_norm=True, scales=None, channels_per_scale=None, device='cpu', dim=2)

Bases: [`Denoiser`](https://deepinv.org/api/stubs/deepinv.models.Denoiser.html.md#deepinv.models.Denoiser)

U-Net convolutional denoiser.

This network is a fully convolutional denoiser based on the U-Net architecture. The architecture follows the design described in Jin *et al.*<sup>[1](#footcite-jin2017deep)</sup>, which is adapted for
inverse problems by using zero padding and a global residual connection.
This differs from the original U-Net <sup>[2](#footcite-ronneberger2015u)</sup> commonly used for medical segmentation.

The number of stages in the network is controlled by `scales`. The width of each stage is
controlled by `channels_per_scale`, which gives the number of feature maps at each stage,
from shallow to deeper stages.

The number of trainable parameters increases with both `scales` and the values in `channels_per_scale`.
If `scales` is not given, it is inferred from `channels_per_scale`. If both are omitted, defaults to
`channels_per_scale=[64, 128, 256, 512]`. If only `scales` is specified, `channels_per_scale=[64 * (2**k) for k in range(scales)]`.
When both are specified, `scales` must match the length of `channels_per_scale`.

#### WARNING
When using the bias-free batch norm via `batch_norm="biasfree"`, NaNs may be encountered
during training, causing the whole training procedure to fail.

* **Parameters:**
  * **in_channels** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – input image channels
  * **out_channels** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – output image channels
  * **residual** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – use a skip-connection between input and output.
  * **circular_padding** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – circular padding for the convolutional layers.
  * **cat** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – use skip-connections between intermediate levels.
  * **bias** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – use learnable biases in conv and norm layers.
  * **batch_norm** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – if False, disable normalization entirely, if `True`, use batch normalization,
    if `batch_norm="biasfree"`, use the bias-free batch norm from Mohan *et al.*<sup>[3](#footcite-mohan2020robust)</sup>.
  * **scales** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – Number of stages.
  * **channels_per_scale** (*Sequence* *[*[*int*](https://docs.python.org/3.12/library/functions.html#int) *]*) – Number of feature maps at each stage (from shallow to deep).
  * **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Device to put the model on.
  * **dim** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*int*](https://docs.python.org/3.12/library/functions.html#int)) – Whether to build 2D or 3D network (if str, can be “2”, “2d”, “3D”, etc.)

* **References:**

* <a id='footcite-jin2017deep'>**[1]**</a> Kyong Hwan Jin, Michael T McCann, Emmanuel Froustey, and Michael Unser. Deep convolutional neural network for inverse problems in imaging. *IEEE transactions on image processing*, 26(9):4509–4522, 2017.
* <a id='footcite-ronneberger2015u'>**[2]**</a> Olaf Ronneberger, Philipp Fischer, and Thomas Brox. U-net: convolutional networks for biomedical image segmentation. In *Medical image computing and computer-assisted intervention–MICCAI 2015*, 234–241. Springer, 2015.
* <a id='footcite-mohan2020robust'>**[3]**</a> Sreyas Mohan, Zahra Kadkhodaie, Eero P Simoncelli, and Carlos Fernandez-Granda. Robust and interpretable blind image denoising via bias-free convolutional neural networks. In *8th International Conference on Learning Representations, ICLR 2020*. 2020.

#### forward(x, sigma=None, \*\*kwargs)

Run the denoiser on noisy image. The noise level is not used in this denoiser.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – noisy image.
  * **sigma** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – noise level (not used).

<a id="sphx-glr-backref-deepinv-models-unet"></a>

## Examples using `UNet`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
