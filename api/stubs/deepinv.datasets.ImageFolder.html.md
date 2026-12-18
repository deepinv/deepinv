# ImageFolder

### *class* deepinv.datasets.ImageFolder(root, x_path=None, y_path=None, loader=None, estimate_params=None, transform=None, use_dict_output=False)

Bases: [`ImageDataset`](https://deepinv.org/api/stubs/deepinv.datasets.ImageDataset.html.md#deepinv.datasets.ImageDataset)

Dataset loading images from files.

By default, the images are loaded from image files (png, jpg etc.) located in `root`.
For more flexibility, set `x_path` or `y_path` to load ground truth `x` and/or measurements `y` from specific file patterns.

#### TIP
To load data from subfolders, use globs such as `x_path = "GT/**/*.png", y_path = "meas/**/*.png"`.

#### TIP
Set `y_path` only to load measurements following the file pattern. The measurement-only data will be returned as a tuple `(torch.nan, y)`.

#### TIP
Use `use_dict_output=True` to return a dict with keys `"x"`, `"y"`, and `"params"` instead of a tuple. This is recommended for better readability and flexibility in returned outputs.

* **Parameters:**
  * **root** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – dataset root directory.
  * **x_path** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* *None*) – file glob pattern for ground truth data, defaults to None.
  * **y_path** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* *None*) – file glob pattern for measurement data, defaults to None.
  * **loader** (*Callable*) – optional function that takes filename string and loads file. If `None`, defaults to `PIL.Image.open`.
  * **estimate_params** (*Callable*) – optional function that takes tensors `x,y` and returns dict of `params`. Advanced usage only.
  * **transform** (*Callable* *,* [*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple)) – optional callable transform. If `tuple` or `list` of length 2, `x` is transformed with first transform and `y` with second.
  * **use_dict_output** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to return output as dict with keys “x”, “y”, “params” instead of tuple. Default `False` for backward compatibility.

Examples:

Using default loading from root folder with image files. Folder structure:

```default
root
├── img1.png
└── img2.png

dataset = ImageFolder(root)
dataset[0]
tensor(...)  # Returns x only
```

Loading paired tensors from nested folders using custom glob and loader. Folder structure:

```default
data/
├── GT/
│   ├── scene1/
│   │   └── x0.pt
│   └── scene2/
│       └── x1.pt
└── meas/
    ├── scene1/
    │   └── y0.pt
    └── scene2/
        └── y1.pt

dataset = ImageFolder(
    root,
    x_path="GT/**/*.pt",
    y_path="meas/**/*.pt",
    loader=torch.load
)
dataset[0]
(tensor(...), tensor(...))  # Returns (x, y) pair
```

Loading unpaired measurements only. Folder structure:

```default
data/
└── meas/
    ├── meas0.png
    └── meas1.png

dataset = ImageFolder(
    "data/",
    y_path="meas/*.png"
)
dataset[0]
(torch.nan, tensor(...))  # Returns unpaired y
```

<a id="sphx-glr-backref-deepinv-datasets-imagefolder"></a>

## Examples using `ImageFolder`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
