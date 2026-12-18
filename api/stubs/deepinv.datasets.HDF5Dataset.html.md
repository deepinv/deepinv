# HDF5Dataset

### *class* deepinv.datasets.HDF5Dataset(path, train=None, split=None, transform=None, load_physics_generator_params=False, dtype=torch.float, complex_dtype=torch.cfloat, use_dict_output=False)

Bases: [`ImageDataset`](https://deepinv.org/api/stubs/deepinv.datasets.ImageDataset.html.md#deepinv.datasets.ImageDataset)

DeepInverse HDF5 dataset

DeepInverse features its own file format for imaging datasets designed as a
subset of the [HDF5 file format](https://www.hdfgroup.org/solutions/hdf5/).
A dataset in this format is typically obtained from a base dataset of ground-truth
images and measured through a forward operator using the function [`deepinv.datasets.generate_dataset()`](https://deepinv.org/api/stubs/deepinv.datasets.generate_dataset.html.md#deepinv.datasets.generate_dataset).
This class features the code to load them in memory.

* **Basics:**

The file containing the dataset is opened in the constructor and remains
opened until the method [`close()`](#deepinv.datasets.HDF5Dataset.close) is called.

* **Parameters:**
  **path** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Path to the HDF5 file containing the dataset.

* **Splits:**

The dataset is structured in splits that are either freely named or
understood specifically as training and testing splits. By convention,
the training split is named `train` and the testing split `test`.
In both cases, the parameter `split` can be used to select one of
the splits available in the dataset. For the specific case of training
and testing splits, they can be loaded in using the boolean parameter
`train`. If `train=True`, the training split is loaded, otherwise
the testing split is loaded.

By default, if neither `split` nor `train` is provided, it attempts to
load the training split. We don’t recommend relying on this behaviour which
is likely to change in future versions of the library.

#### WARNING
If both `split` and `train` are provided, then `split` takes
precedence and `train` is ignored. We recommend that you only
specify one of the two parameters to avoid errors.

#### NOTE
A single instance of the class holds a single split of the dataset. If
you wish to load multiple splits, you must instantiate the class once
per split. See for instance [Training a reconstruction model](https://deepinv.org/auto_examples/models/demo_training.html.md#sphx-glr-auto-examples-models-demo-training-py).

* **Parameters:**
  * **split** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* *None*) – The name of the split to load, for instance `"train"`, `"test"` or `"val"``. It can be left unspecified if `train` is used instead.
  * **train** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – If `split` is left unspecified, uses `"train"` as the split name if set to `True` and `"test"` otherwise. Note that if `split` is specified, this parameter is ignored with a warning.

* **Entries:**

HDF5 datasets adhere to our [conventions for datasets](https://deepinv.org/user_guide/training/datasets.html).
In particular, their entries are either pairs of ground truth images and measurements `(x, y)` or triplets with additional
physics parameters `(x, y, params)`. It is possible that the dataset does not contain ground truth data and in this case
the ground truth is replaced by a scalar NaN tensor.

Physics parameters represent additional information about the measurement
process. For instance the mask for inpainting or the blur kernel for
deblurring. HDF5 datasets can contain the physics parameters used to
generate each set of measurements and in that case, they are returned with
each entry as a dictionary as long as the parameter
`load_physics_generator_params` is set to `True`. Note that if the
parameter is set and the dataset does not contain any physics parameter, an
empty dictionary is returned nonetheless.

Measurements intended to be used with [`deepinv.physics.StackedPhysics`](https://deepinv.org/api/stubs/deepinv.physics.StackedPhysics.html.md#deepinv.physics.StackedPhysics) are stored across multiple members of
the HDF5 file, one per operator. In that case, member names follow the format `y{i}_{split_name}` where `i`
denotes the stack index (starting at 0) and they are loaded as a [`deepinv.utils.tensorlist.TensorList`](https://deepinv.org/api/stubs/deepinv.utils.TensorList.html.md#deepinv.utils.TensorList).

#### NOTE
Physics parameters are identified using a fallback logic. Namely, every member with a name of the form `{prefix}_{split_name}`
that is neither interpreted as containing ground truths or measurements (including stacked measurements) defaults
to being interpreted as containing physics parameter, with `prefix` denoting the parameter name.
In particular, the joint presence of physics parameters and stacked measurements is generally supported as long
as custom physics parameter names cannot be misinterpreted as ground truth or measurements names, for instance
`x`, `y`, and `y0` are unsupported parameter names.

#### NOTE
HDF5 datasets always contain measurements even though our conventions permit datasets
with only ground truths (with or without physics parameters).

* **Parameters:**
  **load_physics_generator_params** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Return the physics parameters with each entry. If no physics parameter is featured in the dataset, an empty dictionary is returned nonetheless.

* **Pre-processing:**

The data loaded in from the disk is not necessarily returned as is. The
pre-processing pipeline contains two steps. First, the real and complex
numbers are cast to user-provided dtypes using the parameters `dtype`
and `complex_dtype`. Then, an optional transform provided by the user
through the parameter `transform` is applied to the ground truth
image.

#### NOTE
The user-provided transformation is only applied to the ground truth
image. It does not affect the measurements or the physics parameters.

* **Parameters:**
  * **dtype** ([*torch.dtype*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – The dtype for real-valued numbers, by default `torch.float`.
  * **complex_dtype** ([*torch.dtype*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.dtype) *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – The dtype for complex-valued numbers, by default `torch.cfloat`.
  * **transform** ([*Transform*](https://deepinv.org/api/stubs/deepinv.transform.Transform.html.md#deepinv.transform.Transform) *,* *Callable* *,* *None*) – An optional transformation applied to the ground truth.
  * **use_dict_output** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to return output as dict with keys “x”, “y”, “params” instead of tuple (default `False`).

#### close()

Closes the HDF5 dataset. Use when you are finished with the dataset.

#### *property* unsupervised *: [bool](https://docs.python.org/3.12/library/functions.html#bool)*

Test if the split is unsupervised (i.e. contains no ground truths).

<a id="sphx-glr-backref-deepinv-datasets-hdf5dataset"></a>

## Examples using `HDF5Dataset`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
