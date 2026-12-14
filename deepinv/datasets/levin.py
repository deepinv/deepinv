from __future__ import annotations
from os.path import join
from pathlib import Path
from typing import Callable

import torch

from deepinv.datasets.base import ImageDataset
from deepinv.utils.io import load_mat
from .utils import (
    calculate_md5,
    download_archive,
    extract_zipfile,
    resolve_root,
)


class Levin2009(ImageDataset):
    """Dataset for `Understanding and evaluating blind deconvolution algorithms <https://doi.org/10.1109/CVPR.2009.5206815>`_

    Published in :footcite:t:`levin2009understanding`.

    The dataset consists of 4 sharp grayscale images (255x255) and 8 measured
    uniform blur kernels (support 10 to 25 pixels), giving 32 blurry images
    acquired with a real camera on a tripod. Each item returns the sharp image
    ``x``, the blurry image ``y`` (both :class:`torch.Tensor` of shape
    ``(1, 255, 255)``) and the ground truth kernel as the physics parameter
    ``filter`` of shape ``(1, h, w)``, compatible with
    :class:`deepinv.physics.Blur` once batched.

    The dataset does not have a preferred ordering. The parameter ``ordering``
    only controls in which order the 32 items are enumerated by
    ``__getitem__`` (it does not change what each item contains): with
    ``"image_first"``, consecutive indices share the same sharp image and run
    through the 8 kernels; with ``"kernel_first"``, consecutive indices share
    the same kernel and run through the 4 sharp images. The method ``get_item``
    selects an item directly by image index (1 to 4) and kernel index (1 to 8).

    :param Union[str, pathlib.Path] root: Root directory of the dataset.
    :param str ordering: Enumeration order of the items. Can be ``"image_first"`` or ``"kernel_first"``.
    :param Callable transform: (optional) A function used to transform both the sharp and the blurry images (tensors). It is not applied to the kernels.
    :param bool download: Download the dataset. The archive is removed after extraction.
    :param bool use_dict_output: whether to return output as dict with keys "x", "y", "params" instead of tuple (default `False`).

    |sep|

    :Examples:

        Download the dataset and load one of its elements ::

            from deepinv.datasets import Levin2009
            dataset = Levin2009(root="datasets/Levin2009",
                                download=True,
                                use_dict_output=True)
            sample = dataset[0]
            print(sample["x"].shape, sample["y"].shape, sample["params"]["filter"].shape)
    """

    _archive_url = (
        "https://www.wisdom.weizmann.ac.il/~levina/papers/LevinEtalCVPR09Data.zip"
    )
    _archive_md5 = "<md5sum of LevinEtalCVPR09Data.zip>"  # keep your real value
    _folder = "Levin09blurdata"

    # The files are numbered im05..im08 and flit01..flit08.
    _image_ids = (5, 6, 7, 8)
    _kernel_ids = tuple(range(1, 9))

    def __init__(
        self,
        root: str | Path = None,
        ordering: str = "image_first",
        transform: Callable = None,
        download: bool = False,
        use_dict_output: bool = False,
    ) -> None:
        super().__init__(use_dict_output=use_dict_output)
        self.root = resolve_root(root, "Levin2009")
        self.ordering = ordering
        self.transform = transform

        if download:
            self.download(self.root)

    @classmethod
    def download(cls, root: str | Path = None) -> None:
        """Download the dataset. The archive is removed after extraction.

        :param Union[str, pathlib.Path] root: Root directory of the dataset.
        """
        root = resolve_root(root, "Levin2009")
        zip_path = Path(root) / "LevinEtalCVPR09Data.zip"

        download_archive(cls._archive_url, zip_path)

        if calculate_md5(zip_path) != cls._archive_md5:
            zip_path.unlink()
            raise ValueError(
                "Verification of the dataset failed (unexpected md5 checksum of the downloaded zip-file)."
            )

        extract_zipfile(zip_path, root)
        zip_path.unlink()  # zip cleanup, see deepinv issues #1224 / #1428

    def __len__(self) -> int:
        return len(self._image_ids) * len(self._kernel_ids)

    def __getitem__(self, index: int):
        """Get a sharp image, a blurry image and the blur kernel.

        :param int index: Index of the item.

        :return: (torch.Tensor, torch.Tensor, dict) The sharp image, the blurry image and the physics params dict ``{"filter": kernel}``. A dict ``{"x", "y", "params"}`` if ``use_dict_output``.
        """
        n_images, n_kernels = len(self._image_ids), len(self._kernel_ids)
        if self.ordering == "image_first":
            image_index = index // n_kernels + 1
            kernel_index = index % n_kernels + 1
        elif self.ordering == "kernel_first":
            image_index = index % n_images + 1
            kernel_index = index // n_images + 1
        else:
            raise ValueError(f"Unsupported ordering: {self.ordering}")

        x, y, params = self.get_item(image_index, kernel_index)

        if self.use_dict_output:
            return {"x": x, "y": y, "params": params}
        return x, y, params

    def get_item(self, image_index: int, kernel_index: int):
        """Get an item by image index (1 to 4) and kernel index (1 to 8).

        :param int image_index: Index of the sharp image.
        :param int kernel_index: Index of the blur kernel.

        :return: (torch.Tensor, torch.Tensor, dict) The sharp image, the blurry image and the physics params dict ``{"filter": kernel}``.
        """
        path = join(
            self.root,
            self._folder,
            f"im{self._image_ids[image_index - 1]:02d}_flit{kernel_index:02d}.mat",
        )
        data = load_mat(path)
        x = torch.as_tensor(data["x"], dtype=torch.float32)[None]  # (1, H, W)
        y = torch.as_tensor(data["y"], dtype=torch.float32)[None]
        k = torch.as_tensor(data["f"], dtype=torch.float32)
        k = (k / k.sum())[
            None
        ]  # (1, h, w), sums to 1; the dataloader adds the batch dim

        if self.transform is not None:
            x, y = self.transform(x), self.transform(y)

        return x, y, {"filter": k}
