# check_dataset

### deepinv.datasets.check_dataset(dataset, allow_non_tensor=True)

Check that a torch dataset is compatible with DeepInverse.

For details of what is compatible, see [`ImageDataset`](https://deepinv.org/api/stubs/deepinv.datasets.ImageDataset.html.md#deepinv.datasets.ImageDataset).

* **Parameters:**
  * **dataset** ([*torch.utils.data.Dataset*](https://docs.pytorch.org/docs/stable/utils/data.html#torch.utils.data.Dataset)) – torch dataset.
  * **allow_non_tensor** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – allow image types that are not tensors (i.e. numpy ndarrays and PIL Images). Default `False`, which
    is recommended so that the dataset is asserted to return tensors to be compatible with deepinv.

## Examples using `check_dataset`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
