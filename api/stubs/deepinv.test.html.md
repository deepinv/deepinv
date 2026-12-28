# test

### deepinv.test(model, test_dataloader, physics, metrics=None, online_measurements=False, physics_generator=None, device='cpu', plot_images=False, save_folder=None, plot_convergence_metrics=False, verbose=True, rescale_mode='clip', show_progress_bar=True, compare_no_learning=True, no_learning_method='A_adjoint', \*\*kwargs)

Tests a reconstruction model (algorithm or network).

This function computes the chosen metrics of the reconstruction network on the test set,
and optionally plots the reconstructions as well as the metrics computed along the iterations.
Note that by default only the first batch is plotted.

* **Parameters:**
  * **model** ([*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – Reconstruction network, which can be PnP, unrolled, artifact removal
    or any other custom reconstruction network (unfolded, plug-and-play, etc).
  * **test_dataloader** ([*torch.utils.data.DataLoader*](https://docs.pytorch.org/docs/stable/utils/data.html#torch.utils.data.DataLoader)) – Test data loader, which should provide a tuple of (x, y) pairs.
    See [datasets](https://deepinv.org/user_guide/training/datasets.html.md#datasets) for more details.
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics) *]*) – Forward operator(s)
    used by the reconstruction network at test time.
  * **metrics** ([*deepinv.loss.Loss*](https://deepinv.org/api/stubs/deepinv.loss.Loss.html.md#deepinv.loss.Loss) *,* [*list*](https://docs.python.org/3.12/library/stdtypes.html#list) *[*[*deepinv.loss.Loss*](https://deepinv.org/api/stubs/deepinv.loss.Loss.html.md#deepinv.loss.Loss) *]*) – Metric or list of metrics used for evaluating the model. Defaults to [`deepinv.loss.metric.PSNR`](https://deepinv.org/api/stubs/deepinv.loss.metric.PSNR.html.md#deepinv.loss.metric.PSNR).
    [See the libraries’ evaluation metrics](https://deepinv.org/user_guide/training/loss.html.md#loss).
  * **online_measurements** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Generate the measurements in an online manner at each iteration by calling
    `physics(x)`.
  * **physics_generator** (*None* *,* [*deepinv.physics.generator.PhysicsGenerator*](https://deepinv.org/api/stubs/deepinv.physics.generator.PhysicsGenerator.html.md#deepinv.physics.generator.PhysicsGenerator)) – Optional physics generator for generating
    the physics operators. If not None, the physics operators are randomly sampled at each iteration using the generator.
    Should be used in conjunction with `online_measurements=True`.
  * **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device)) – gpu or cpu.
  * **plot_images** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Plot the ground-truth and estimated images.
  * **save_folder** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Directory in which to save plotted reconstructions.
    Images are saved in the `save_folder/images` directory
  * **plot_convergence_metrics** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – plot the metrics to be plotted w.r.t iteration.
  * **verbose** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Output training progress information in the console.
  * **plot_measurements** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Plot the measurements y. default=True.
  * **show_progress_bar** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – Show progress bar.
  * **compare_no_learning** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – If `True`, the linear reconstruction is compared to the network reconstruction.
  * **no_learning_method** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Reconstruction method used for the no learning comparison. Options are `'A_dagger'`,
    `'A_adjoint'`, `'prox_l2'`, or `'y'`. Default is `'A_adjoint'`. The user can modify the no-learning method
    by overwriting the [`no_learning_inference`](https://deepinv.org/api/stubs/deepinv.Trainer.html.md#deepinv.Trainer.no_learning_inference) method
* **Returns:**
  A dictionary with the metrics computed on the test set, where the keys are the metric names, and include
  the average and standard deviation of the metric, timing and peak GPU memory usage information. Timings correspond to total test time in seconds.

## Examples using `test`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
