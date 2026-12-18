# load_degradation

### deepinv.utils.load_degradation(name, data_dir=None, index=0, download=True)

Loads a degradation tensor from DeepInverse HuggingFace repository.

* **Parameters:**
  * **name** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – degradation name with file extension
  * **data_dir** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – dataset root directory, defaults to None
  * **index** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – degradation index, defaults to 0
  * **download** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to download, defaults to True
* **Returns:**
  ([`torch.Tensor`](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) containing degradation.
* **Return type:**
  [*Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

## Examples using `load_degradation`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
