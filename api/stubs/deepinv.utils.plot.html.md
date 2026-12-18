# plot

### deepinv.utils.plot(img_list, titles=None, save_fn=None, save_dir=None, tight=True, max_imgs=4, rescale_mode='min_max', show=True, close=False, figsize=None, subtitles=None, suptitle=None, cmap='gray', fontsize=None, interpolation='none', cbar=False, dpi=1200, fig=None, axs=None, return_fig=False, return_axs=False, vmin=None, vmax=None, labels=None, label_loc=(0.03, 0.03), plot_inset=False, extract_loc=(0.0, 0.0), extract_size=0.2, inset_loc=(0.0, 0.5), inset_size=0.4, norm=None, \*\*imshow_kwargs)

Plots a list of images.

The images should be of shape [B,C,H,W] or [C, H, W], where B is the batch size, C is the number of channels,
H is the height and W is the width. The images are plotted in a grid, where the number of rows is B
and the number of columns is the length of the list. If the B is bigger than max_imgs, only the first
batches are plotted.

#### WARNING
If the number of channels is 2, the magnitude of the complex images is plotted.
If the number of channels is bigger than 3, only the first 3 channels are plotted.

We provide flexibility to save plots either side-by-side using `save_fn` or as individual images using `save_dir`.

#### NOTE
Zoomed-in insets can be plotted by setting `plot_inset=True`. See [`plot_inset()`](https://deepinv.org/api/stubs/deepinv.utils.plot_inset.html.md#deepinv.utils.plot_inset) for the original implementation.

Example usage:

```pycon
import torch
from deepinv.utils import plot
img = torch.rand(4, 3, 256, 256)
plot([img, img, img], titles=["img1", "img2", "img3"], save_dir="test.png")
```

#### NOTE
Using `show=True` calls `plt.show()` with blocking (outside notebook environments).
If this is undesired simply use `fig = plot(..., show=False, return_fig=True)`
and plot at your desired location using `fig.show()`.

* **Parameters:**
  * **img_list** ([*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *]* *,* [*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict) *[*[*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,*[*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor) *]* *,* [*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – list of images, single image,
    or dict of titles: images to plot.
  * **titles** ([*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *]* *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* *None*) – list of titles for each image, has to be same length as img_list.
  * **save_fn** (*None* *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – path to save the plot as a single image (i.e. side-by-side).
  * **save_dir** (*None* *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – path to save the plots as individual images.
  * **tight** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – use tight layout.
  * **max_imgs** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – maximum number of images to plot.
  * **rescale_mode** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* *None*) – rescale mode, either `'min_max'` (images are linearly rescaled between 0 and 1 using
    their minimum and maximum values), `'clip'` (images are clipped to `[vmin, vmax]` and then rescaled between
    0 and 1), or `None` (images are clipped to `[vmin, vmax]` without rescaling and displayed using `norm` or,
    by default, if norm is also `None`, a fixed range of `[0, 1]`).
  * **show** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – show the image plot. Under the hood, this calls the `plt.show()` function.
  * **close** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – close the image plot. Under the hood, this calls the `plt.close()` function.
  * **figsize** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *[*[*int*](https://docs.python.org/3.12/library/functions.html#int) *]*) – size of the figure. If `None`, calculated from the size of `img_list`.
  * **subtitles** ([*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *]* *]* *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *]* *,* [*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* *None*) – list of subtitles for each image, can be either the same length or the same shape as img_list.
  * **suptitle** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – title of the figure.
  * **cmap** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – colormap to use for the images. Default: gray
  * **interpolation** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – interpolation to use for the images.
    See [https://matplotlib.org/stable/gallery/images_contours_and_fields/interpolation_methods.html](https://matplotlib.org/stable/gallery/images_contours_and_fields/interpolation_methods.html) for more details.
    Default: none
  * **dpi** ([*int*](https://docs.python.org/3.12/library/functions.html#int)) – DPI to save images.
  * **fig** (*None* *,* [*matplotlib.figure.Figure*](https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.html#matplotlib.figure.Figure)) – matplotlib Figure object to plot on. If None, create new Figure. Defaults to None.
  * **axs** (*None* *,* [*matplotlib.axes.Axes*](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.html#matplotlib.axes.Axes)) – matplotlib Axes object to plot on. If None, create new Axes. Defaults to None.
  * **return_fig** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – return the figure object.
  * **return_axs** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – return the axs object.
  * **vmin** ([*float*](https://docs.python.org/3.12/library/functions.html#float) *,* *None*) – minimum value for clipping when using ‘clip’ rescaling.
  * **vmax** ([*float*](https://docs.python.org/3.12/library/functions.html#float) *,* *None*) – maximum value for clipping when using ‘clip’ rescaling.
  * **labels** ([*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *]* *,* *None*) – list of overlaid labels for each image, has to be same length as img_list.
  * **label_loc** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list)) – location or locations for label to be plotted on image. Defaults to (.03, .03).
    Coordinates are fractions from 0-1, where (0, 0) is the top left corner and (1, 1) is the bottom right corner.
  * **plot_inset** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to plot zoomed-in insets. Defaults to False.
  * **extract_loc** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list)) – image location or locations for extract to be taken from. Defaults to (0., 0.).
    Coordinates are fractions from 0-1, where (0, 0) is the top left corner and (1, 1) is the bottom right corner.
  * **extract_size** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – size of extract to be taken from image. Defaults to 0.2.
  * **inset_loc** ([*tuple*](https://docs.python.org/3.12/library/stdtypes.html#tuple) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list)) – location or locations for inset to be plotted on image. Defaults to (0., 0.5).
    Coordinates are fractions from 0-1, where (0, 0) is the top left corner and (1, 1) is the bottom right corner.
  * **inset_size** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – size of inset to be plotted on image. Defaults to 0.4.
  * **norm** ([*matplotlib.colors.Normalize*](https://matplotlib.org/stable/api/_as_gen/matplotlib.colors.Normalize.html#matplotlib.colors.Normalize) *,* *None*) – Map the colormap from norm object passed as argument. When `rescale_mode=None` and `norm=None`, defaults to `Normalize(0.0, 1.0, clip=True)`.
  * **imshow_kwargs** – keyword args to pass to the matplotlib `imshow` calls. See
    [imshow docs](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.imshow.html) for possible kwargs.

## Examples using `plot`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
