# Urban100HR

### *class* deepinv.datasets.Urban100HR(root=None, download=False, transform=None, use_dict_output=False)

Bases: [`ImageFolder`](https://deepinv.org/api/stubs/deepinv.datasets.ImageFolder.html.md#deepinv.datasets.ImageFolder)

Dataset for [Urban100](https://paperswithcode.com/dataset/urban100).

The Urban100 dataset <sup>[1](#footcite-huang2015single)</sup> contains 100 images of urban scenes.
It is commonly used as a test set to evaluate the performance of super-resolution models.

**Raw data file structure:**

```default
self.root --- Urban100_HR --- img_001.png
           |               |
           |               -- img_100.png
           |
           -- Urban100_HR.tar.gz
```

This dataset wrapper gives access to the 100 high resolution images in the Urban100_HR folder.
Raw dataset source : [https://huggingface.co/datasets/eugenesiow/Urban100/resolve/main/data/Urban100_HR.tar.gz](https://huggingface.co/datasets/eugenesiow/Urban100/resolve/main/data/Urban100_HR.tar.gz)

* **Parameters:**
  * **root** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Root directory of dataset. Directory path from where we load and save the dataset.
  * **download** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – If `True`, downloads the dataset from the internet and puts it in root directory.
    If dataset is already downloaded, it is not downloaded again. Default at False.
  * **transform:** (*Callable*) – (optional)  A function/transform that takes in a PIL image
    and returns a transformed version. E.g, `torchvision.transforms.RandomCrop`
  * **use_dict_output** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to return output as dict with keys “x”, “y”, “params” instead of tuple (default `False`).

* **Examples:**
  Instantiate dataset and download raw data from the Internet
  ```pycon
  >>> import shutil
  >>> from deepinv.datasets import Urban100HR
  >>> dataset = Urban100HR(root="./Urban100", download=True)  # download raw data at root and load dataset
  Dataset has been successfully downloaded.
  >>> print(dataset.check_dataset_exists())                      # check that raw data has been downloaded correctly
  True
  >>> print(len(dataset))                                        # check that we have 100 images
  100
  >>> shutil.rmtree("./Urban100")                             # remove raw data from disk
  ```

* **References:**

* <a id='footcite-huang2015single'>**[1]**</a> Jia-Bin Huang, Abhishek Singh, and Narendra Ahuja. Single image super-resolution from transformed self-exemplars. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 5197–5206. 2015.

#### check_dataset_exists()

Verify that the image folders exist and contain all the images.

`self.root` should have the following structure:

```default
self.root --- Urban100_HR --- img_001.png
           |               |
           |               -- img_100.png
           |
           -- xxx
```

<a id="sphx-glr-backref-deepinv-datasets-urban100hr"></a>

## Examples using `Urban100HR`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
