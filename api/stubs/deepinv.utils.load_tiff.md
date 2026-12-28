# load_tiff

### deepinv.utils.load_tiff(fname, dtype=None)

Load image or volume from a TIFF file as a torch tensor.

Integer images are normalized to the range `[0, 1]` by dividing by the
maximum value representable by their dtype; floating point images are
cast as-is (values are preserved, but the dtype is recast to float64).
2D images of shape `(H, W)` are loaded with a single channel,
and 3D arrays of shape `(H, W, C)` are converted to channel-first `(C, H, W)`.
In both cases a leading batch dimension is added.

#### WARNING
Requires `tifffile` to be installed. Install it with `pip install tifffile`.

* **Parameters:**
  * **fname** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – path to TIFF file or buffer.
  * **dtype** ([*torch.dtype*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype)) – if not `None`, cast the output tensor to this dtype. If `None`
    (default), the tensor is returned as `torch.float64` regardless of the TIFF’s
    original dtype (e.g. a `float32` TIFF is upcast); pass `dtype=torch.float32`
    to match the dtype commonly used in the library and PyTorch.
* **Returns:**
  [`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) of shape `(1, C, H, W)` and dtype `torch.float64` unless
  `dtype` is specified.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

## Examples using `load_tiff`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
