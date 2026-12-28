# MRIMixin

### *class* deepinv.utils.MRIMixin

Bases: [`object`](https://docs.python.org/3.12/library/functions.html#object)

Mixin base class for MRI functionality.

Base class that provides helper functions for FFT and mask checking.

#### *static* check_mask(mask=None, three_d=False, dynamic=False)

Updates MRI mask and verifies mask shape to be B,C,…,H,W where C=2.

The mask shape is checked to be:

* 2D i.e. `B, C, H, W` if `three_d=False, dynamic=False`
* 3D i.e. `B, C, D, H, W` if `three_d=True, dynamic=False`
* 2D+t i.e. `B, C, T, H, W` if `three_d=False, dynamic=True`
* 3D+t i.e. `B, C, T, D, H, W` if `three_d=True, dynamic=True`

* **Parameters:**
  * **mask** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – MRI subsampling mask.
  * **three_d** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – see above, default False
  * **dynamic** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – see above, default False

#### crop(x, crop=True, shape=None, rescale=False)

Center crop 2D image according to `img_size`.

This matches the RSS reconstructions of the original raw data in [`deepinv.datasets.FastMRISliceDataset`](https://deepinv.org/api/stubs/deepinv.datasets.FastMRISliceDataset.html.md#deepinv.datasets.FastMRISliceDataset).

If `img_size` has odd height, then adjust by one pixel to match FastMRI data.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input tensor of shape (…,H,W)
  * **crop** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to perform crop, defaults to `True`. If `True`, `rescale` must be `False`.
  * **shape** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *[*[*int*](https://docs.python.org/3.12/library/functions.html#int) *,* [*int*](https://docs.python.org/3.12/library/functions.html#int) *]*) – optional shape (…, H,W) to crop to. If `None`, crops to `img_size` attribute.
  * **rescale** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to rescale instead of cropping. If `True`, `crop` must be `False`.
    Note to be careful here as resizing will change aspect ratio.

#### *static* fft(x, dim=(-2, -1), norm='ortho')

Centered, orthogonal fft

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input image of complex dtype of shape [B,…] where … is all dims to be transformed
  * **dim** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple)) – fft transform dims, defaults to (-2, -1)
  * **norm** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – fft norm, see docs for [`torch.fft.fftn()`](https://docs.pytorch.org/docs/stable/generated/torch.fft.fftn.html#torch.fft.fftn), defaults to “ortho”

#### *static* from_torch_complex(x)

[B,…,H,W] complex -> [B,2,…,H,W] real

#### *static* ifft(x, dim=(-2, -1), norm='ortho')

Centered, orthogonal ifft

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input kspace of complex dtype of shape [B,…] where … is all dims to be transformed
  * **dim** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple)) – fft transform dims, defaults to (-2, -1)
  * **norm** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – fft norm, see docs for [`torch.fft.fftn()`](https://docs.pytorch.org/docs/stable/generated/torch.fft.fftn.html#torch.fft.fftn), defaults to “ortho”

#### im_to_kspace(x, three_d=False)

Convenience method that wraps fft.

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input image of shape (B,2,…) of real dtype
  * **three_d** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether MRI data is 3D or not, defaults to False
* **Returns:**
  Tensor: output measurements of shape (B,2,…) of real dtype
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### kspace_to_im(y, three_d=False)

Convenience method that wraps inverse fft.

* **Parameters:**
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input measurements of shape (B,2,…) of real dtype
  * **three_d** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether MRI data is 3D or not, defaults to False
* **Returns:**
  Tensor: output image of shape (B,2,…) of real dtype
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### *static* rss(x, multicoil=True, mag=True, three_d=False)

Perform root-sum-square reconstruction on multicoil data, defined as

$$
\operatorname{RSS}(x) = \sqrt{\sum_{n=1}^N |x_n|^2}
$$

where $x_n$ are the coil images of $x$, $|\cdot|$ denotes the magnitude
and $N$ is the number of coils. Note that the sum is performed voxel-wise.

In standard usage (`multicoil=True, mag=True`), the RSS of an image `x` of shape (B,2,N,…)
is of shape (B,1,…).

* **Parameters:**
  * **x** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input image of shape (B,2,…) where 2 represents
    real and imaginary channels
  * **multicoil** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – if `True`, assume `x` is of shape (B,2,N,…),
    and reduce over coil dimension N, removing its dimension to give (B,C,…).
  * **mag** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – if `True`, reduce (B,2,…) to (B,1,…). If `False`, do not reduce over the complex dimension. Rarely used.
  * **three_d** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – used only for validating input shape, set to `True` if input is 3D data.

#### *static* to_torch_complex(x)

[B,2,…,H,W] real -> [B,…,H,W] complex

<a id="sphx-glr-backref-deepinv-utils-mrimixin"></a>

## Examples using `MRIMixin`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
