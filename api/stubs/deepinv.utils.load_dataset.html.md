# load_dataset

### deepinv.utils.load_dataset(dataset_name, transform, data_dir=None, download=True, url=None, file_type='zip')

Loads an ImageFolder dataset from DeepInverse HuggingFace repository.

* **Parameters:**
  * **dataset_name** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – dataset name without file extension.
  * **transform** (*Callable*) – optional transform to pass to torchvision dataset.
  * **data_dir** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – dataset root directory, defaults to None
  * **download** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to download, defaults to True
  * **url** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – download URL, if `None`, gets URL using [`deepinv.utils.get_image_url()`](https://deepinv.org/api/stubs/deepinv.utils.get_image_url.html.md#deepinv.utils.get_image_url)
  * **file_type** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – file extension, defaults to “zip”
* **Returns:**
  [`deepinv.datasets.ImageFolder`](https://deepinv.org/api/stubs/deepinv.datasets.ImageFolder.html.md#deepinv.datasets.ImageFolder) dataset.
* **Return type:**
  [ImageFolder](https://deepinv.org/api/stubs/deepinv.datasets.ImageFolder.html.md#deepinv.datasets.ImageFolder)

## Examples using `load_dataset`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
