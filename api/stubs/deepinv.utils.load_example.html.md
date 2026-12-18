# load_example

### deepinv.utils.load_example(name, img_size=None, grayscale=False, resize_mode='crop', device='cpu', dtype=torch.float32)

Load example image from the [DeepInverse HuggingFace](https://huggingface.co/datasets/deepinv/images).

Uses [`deepinv.utils.load_url_image()`](https://deepinv.org/api/stubs/deepinv.utils.load_url_image.html.md#deepinv.utils.load_url_image) if image file or [`deepinv.utils.load_torch_url()`](https://deepinv.org/api/stubs/deepinv.utils.load_torch_url.html.md#deepinv.utils.load_torch_url) if torch tensor in `.pt` file
or [`deepinv.utils.load_np_url()`](https://deepinv.org/api/stubs/deepinv.utils.load_np_url.html.md#deepinv.utils.load_np_url) if numpy array in `npy` or `npz` file.

Also adds a batch dimension to the image.

Available examples for `name` include (see [the HuggingFace repo](https://huggingface.co/datasets/deepinv/images) for full list):

#### Example Images

| Name                                                           | Origin                                                                                                | Image size                     | Domain     |
|----------------------------------------------------------------|-------------------------------------------------------------------------------------------------------|--------------------------------|------------|
| `barbara.jpeg`, `butterfly.png`                                | [`Set14`](https://deepinv.org/api/stubs/deepinv.datasets.Set14HR.html.md#deepinv.datasets.Set14HR)                       | (3, 512, 512), (3, 256, 256)   | natural    |
| `cameraman.png`                                                | Classic toy image                                                                                     | (1, 512, 512)                  | natural    |
| `CBSD_0010.png`                                                | [`CBSD68`](https://deepinv.org/api/stubs/deepinv.datasets.CBSD68.html.md#deepinv.datasets.CBSD68)                       | (2, 481, 321)                  | natural    |
| `celeba_example.jpg`                                           | CelebA                                                                                                | (3, 1024, 1024)                | natural    |
| `div2k_valid_hr_0877.png`, `div2k_valid_lr_bicubic_0877x4.png` | GT and measurement from [`Div2k`](https://deepinv.org/api/stubs/deepinv.datasets.DIV2K.html.md#deepinv.datasets.DIV2K) | (3, 1152, 2040), (3, 288, 510) | natural    |
| `leaves.png`                                                   | Set3C dataset                                                                                         | (3, 256, 256)                  | natural    |
| `mbappe.jpg`                                                   |                                                                                                       | (3, 443, 664)                  | natural    |
| `CT100_256x256_0.pt`                                           | [CT100](https://doi.org/10.1007/s10278-013-9622-7)                                                    | (1, 256, 256)                  | medical    |
| `brainweb_t1_ICBM_1mm_subject_0.npy`                           | [BrainWeb](https://brainweb.bic.mni.mcgill.ca/brainweb/) 3D MRI data                                  | (181, 217, 181)                | medical    |
| `demo_mini_subset_fastmri_brain_0.pt`                          | [`FastMRI`](https://deepinv.org/api/stubs/deepinv.datasets.SimpleFastMRISliceDataset.html.md#deepinv.datasets.SimpleFastMRISliceDataset)   | (2, 320, 320)                  | medical    |
| `SheppLogan.png`                                               | Shepp Logan phantom                                                                                   | (4, 512, 512)                  | medical    |
| `FMD_TwoPhoton_MICE_R_gt_12_avg50.png`                         | [`FMD`](https://deepinv.org/api/stubs/deepinv.datasets.FMD.html.md#deepinv.datasets.FMD)                             | (3, 512, 512)                  | microscopy |
| `JAX_018_011_RGB.tif`                                          | Sample RGB patch from WorldView-3                                                                     | (3, 1024, 1024)                | satellite  |
* **Parameters:**
  * **name** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – filename of the image from the HuggingFace dataset.
  * **img_size** ([*int*](https://docs.python.org/3.12/library/functions.html#int) *,* [*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *[*[*int*](https://docs.python.org/3.12/library/functions.html#int) *]*) – Size of the image to return.
  * **grayscale** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Whether to convert the image to grayscale.
  * **resize_mode** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – If `img_size` is not None, options are `"crop"` or `"resize"`.
  * **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Device on which to load the image (gpu or cpu).
  * **dtype** ([*torch.dtype*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype)) – torch dtype to cast the image to.
* **Returns:**
  [`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) containing the image with an added batch dimension.

## Examples using `load_example`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
