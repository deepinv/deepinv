# plot_parameters

### deepinv.utils.plot_parameters(model, init_params=None, save_dir=None, show=True)

Plot the parameters of the model before and after training.
This can be used after training Unfolded optimization models.

* **Parameters:**
  * **model** ([*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – the model whose parameters are plotted. The parameters are contained in the dictionary
    `params_algo` attribute of the model.
  * **init_params** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – the initial parameters of the model, before training. Defaults to `None`.
  * **save_dir** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str) *,* [*pathlib.Path*](https://docs.python.org/3.12/library/pathlib.html#pathlib.Path)) – the directory where to save the plot. Defaults to `None`.
  * **show** ([*bool*](https://docs.python.org/3.12/library/functions.html#bool)) – whether to show the plot. Defaults to `True`.

## Examples using `plot_parameters`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
