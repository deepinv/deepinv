from __future__ import annotations

import warnings
from deepinv.utils import AverageMeter, get_timestamp, plot, plot_curves, get_device
import os
import numpy as np
from tqdm import tqdm
import torch
from torch.amp import GradScaler, autocast
from pathlib import Path
from contextlib import nullcontext
from dataclasses import dataclass, field
from deepinv.loss import Loss, SupLoss, BaseLossScheduler
from deepinv.loss.metric import PSNR, Metric
from deepinv.physics import Physics
from deepinv.physics.generator import PhysicsGenerator
from deepinv.utils.plotting import prepare_images
from deepinv.utils.tensorlist import TensorList
from deepinv.utils.nn import devices_equal
from deepinv.datasets.base import check_dataset, batch_as_dict
from deepinv.models.base import Reconstructor
from torchvision.utils import save_image
import torchvision.transforms.functional as TF
import inspect
import time


class BatchDict(dict):
    r"""Dict returned by :meth:`Trainer.get_samples` and friends.

    Behaves as a regular dict with keys ``"x"``, ``"y"``, ``"physics"`` and any additional batch data
    (e.g. ``"mask"``). For backward compatibility, tuple unpacking ``x, y, physics = out`` and integer
    indexing ``out[0]`` still return the legacy ``(x, y, physics)`` values, but emit a
    ``DeprecationWarning``.

    .. warning::

        This class is temporary for the deprecation period and will be removed in a future version,
        at which point a plain dict will be returned.
    """

    _legacy_keys = ("x", "y", "physics")

    def _legacy_warn(self):
        warnings.warn(
            "Unpacking or indexing the output of `get_samples` as a tuple (x, y, physics) is deprecated. "
            "Use dict access instead, e.g. `out['x']`, `out['y']`, `out['physics']`.",
            DeprecationWarning,
            stacklevel=3,
        )

    def __iter__(self):
        self._legacy_warn()
        return iter([self[k] for k in self._legacy_keys])

    def __getitem__(self, key):
        if isinstance(key, int):
            self._legacy_warn()
            return [self[k] for k in self._legacy_keys][key]
        return super().__getitem__(key)


@dataclass
class Trainer:
    r"""Trainer(model, physics, optimizer, train_dataloader, ...)
    Trainer class for training a reconstruction network.

    .. seealso::

        See the :ref:`User Guide <trainer>` for more details and for how to adapt the trainer to your needs.

        See :ref:`sphx_glr_auto_examples_models_demo_training.py` for a simple example of how to use the trainer.

    Training can be done by calling the :func:`deepinv.Trainer.train` method, whereas
    testing can be done by calling the :func:`deepinv.Trainer.test` method.

    |sep|

    .. tip::

        The training code can synchronize with MLOps tools like `Weights & Biases <https://wandb.ai/site>`_ and `MLflow <https://mlflow.org>`_
        for logging and visualization by setting ``wandb_vis=True`` or ``mlflow_vis=True``.

    Parameters are described below, grouped into **Basics**, **Optimization**, **Evaluation**, **Physics Generators**,
    **Model Saving**, **Comparing with Pseudoinverse Baseline**, **Plotting**, **Verbose** and **Weights & Biases**.

    :Basics:

    The **dataloaders** should return data in the correct format for DeepInverse: see :ref:`datasets user guide <datasets>` for
    how to use predefined datasets, create datasets, or generate datasets. These will be checked automatically with :func:`deepinv.datasets.check_dataset`.

    If the dataloaders do not return
    measurements `y`, then you should use the `online_measurements=True` option which generates measurements in an online manner (optionally with parameters), running
    under the hood `y=physics(x)` or `y=physics(x, **params)`. Otherwise if dataloaders do return measurements `y`, set `online_measurements=False` (default) otherwise
    `y` will be ignored and new measurements will be generated online.

    .. tip::

        If your dataloaders do not return `y` but you do not want online measurements, use :func:`deepinv.datasets.generate_dataset` to generate a dataset
        of offline measurements from a dataset of `x` and a `physics`.

    :param deepinv.models.Reconstructor, torch.nn.Module model: Reconstruction network, which can be :ref:`any reconstruction network <reconstructors>`.
        or any other custom reconstruction network.
    :param deepinv.physics.Physics, list[deepinv.physics.Physics] physics: :ref:`Forward operator(s) <physics_list>`.
    :param torch.utils.data.DataLoader, list[torch.utils.data.DataLoader] train_dataloader: Train data loader(s), see :ref:`datasets user guide <datasets>`
        for how we expect data to be provided.
    :param bool online_measurements: Generate new measurements `y` in an online manner at each iteration by calling
        `y=physics(x)`. If `False` (default), the measurements are loaded from the training dataset.
    :param str, torch.device device: Device on which to run the training (e.g., 'cuda', 'mps' or 'cpu'). Default is first 'cuda' and second 'mps' if available, otherwise 'cpu'.
    :param bool, str mixed_precision: Mixed precision to use. If False, standard float32 training is performed. If True, defaults to float16.
        If a string, that dtype will be used (only 'float16' / 'fp16' and 'bfloat16' / 'bf16' are supported.) Mixed-precision is only used for training steps, not eval or test.

    |sep|

    :Optimization:

    :param None, torch.optim.Optimizer optimizer: Torch optimizer for training the network. Default is ``None``.
    :param int epochs: Number of training epochs.
        Default is 100. The trainer will perform gradient steps equal to the `min(epochs*n_batches, max_batch_steps)`.
    :param int max_batch_steps: Number of gradient steps per iteration.
        Default is `1e10`. The trainer will perform batch steps equal to the `min(epochs*n_batches, max_batch_steps)`.
    :param None, torch.optim.lr_scheduler.LRScheduler scheduler: Torch scheduler for changing the learning rate across iterations. Default is ``None``.
    :param deepinv.loss.Loss, list[deepinv.loss.Loss] losses: Loss or list of losses used for training the model.
        Optionally wrap losses using a loss scheduler for more advanced training.
        :ref:`See the libraries' training losses <loss>`.
        Where relevant, the underlying metric should have ``reduction=None`` as we perform the averaging
        using :class:`deepinv.utils.AverageMeter` to deal with uneven batch sizes. Default is :class:`supervised loss <deepinv.loss.SupLoss>`.
    :param float grad_clip: Gradient clipping value for the optimizer. If None, no gradient clipping is performed. Default is None.
    :param bool optimizer_step_multi_dataset: If ``True``, the optimizer step is performed once on all datasets. If ``False``, the optimizer step is performed on each dataset separately.

    .. note::

        The losses and evaluation metrics can be chosen from :ref:`our training losses <loss>` or :ref:`our metrics <metric>`

        Custom losses can be used, as long as it takes as input ``(x, x_net, y, physics, model)``
        and returns a tensor of length `batch_size` (i.e. `reduction=None` in the underlying metric, as we perform averaging to deal with uneven batch sizes),
        where ``x`` is the ground truth, ``x_net`` is the network reconstruction :math:`\inversef{y}{A}`,
        ``y`` is the measurement vector, ``physics`` is the forward operator
        and ``model`` is the reconstruction network. Note that not all inputs need to be used by the loss,
        e.g., self-supervised losses will not make use of ``x``.

        Custom metrics can also be used in the exact same way as custom losses.

    .. note::

        When ``optimizer_step_multidataset=True`` and ``grad_clip`` is performed, mixed-precision with ``float16`` will clip the gradient from each dataset separately ``clip(g1) + clip(g2)``,
        while in other modes, the sum of all gradients is clipped ``clip(g1 + g2)``. Therefore, different behavior is possible in this setting between ``float16`` and other precision modes.

    |sep|

    :Evaluation:

    .. note::

        - **Supervised evaluation**: If ground-truth data is available for validation, use any
          :ref:`full reference metric <full-reference-metrics>`, e.g. :class:`PSNR <deepinv.loss.metric.PSNR>`.

        - **Self-supervised evaluation**: If no ground-truth data is available for validation, it is
          still possible to validate using:

          #. :ref:`no reference metrics <no-reference-metrics>`, e.g. :class:`NIQE <deepinv.loss.metric.NIQE>`
          #. :ref:`self-supervised losses <self-supervised-losses>` with
             ``compute_eval_losses=True`` and ``metrics=None``.

             Additionally, in this case, we recommend setting ``compute_train_metrics=False`` to avoid computing
             metrics in ``model.train()`` mode. This is required by many self-supervised losses,
             such as :class:`SplittingLoss <deepinv.loss.SplittingLoss>` or
             :class:`R2RLoss <deepinv.loss.R2RLoss>`, which behave differently in
             ``model.train()`` and ``model.eval()`` modes.

             For early-stopping with self-supervised losses, `early_stop_on_losses` must also be `True`.

    :param None, torch.utils.data.DataLoader, list[torch.utils.data.DataLoader] eval_dataloader: Evaluation data loader(s),
        see :ref:`datasets user guide <datasets>` for how we expect data to be provided.
    :param Metric, list[Metric], None metrics: Metric or list of metrics used for evaluating the model.
        They should have ``reduction=None`` as we perform the averaging using :class:`deepinv.utils.AverageMeter` to deal with uneven batch sizes.
        :ref:`See the libraries' evaluation metrics <metric>`. Default is :class:`PSNR <deepinv.loss.metric.PSNR>`.
    :param int eval_interval: Number of epochs (or train iters, if ``log_train_batch=True``) between each evaluation of
        the model on the evaluation set. Default is ``1``.
    :param bool compute_train_metrics: If `False`, do not compute metrics during training on train set.
        If `True` (default), during training all metrics are computed on the training dataloader.

        .. warning::

            If `compute_train_metrics=True` the metrics are computed using the model prediction during training (i.e., in `model.train()` mode) to avoid an additional
            forward pass. This can lead to metrics that are different at test time when the model is in `model.eval()` mode,
            and/or produce errors if the network does not provide the same output shapes under train and eval modes (e.g., which is the case of :class:`some self-supervised losses <deepinv.loss.ReducedResolutionLoss>`).

    :param bool compute_eval_losses: If ``True``, the losses are computed during evaluation. Default is ``False``. This is useful
        when using self-supervised losses for evaluation and early-stopping or to make sure that the model is performing
        similarly on losses on the train and eval sets.
    :param None, int early_stop: If not ``None``, the training stops when the first evaluation metric is not improving
        after `early_stop` passes over the eval dataset. Default is ``None`` (no early stopping).
        The user can modify the strategy for saving the best model by overriding the :func:`deepinv.Trainer.stop_criterion` method.
    :param bool early_stop_on_losses: Early stop using losses computed on the eval set instead of metrics: useful for stopping when
        using a self-supervised loss or when ground truth is unavailable. Default is ``False``.
        If `True`, requires `compute_eval_losses` to be `True`.
    :param bool log_train_batch: if ``True``, log train batch and eval-set metrics and losses for each train batch during training.
        This is useful for visualizing train progress inside an epoch, not just over epochs.
        If ``False`` (default), log average over dataset per epoch (standard training).


    .. tip::
        If a validation dataloader `eval_dataloader` is provided, the trainer will also **save the best model** according to the
        first metric in the list, using the following format:
        ``save_path/yyyy-mm-dd_hh-mm-ss/ckp_best.pth.tar``. The user can modify the strategy for saving the best model
        by overriding the :func:`deepinv.Trainer.save_best_model` method.
        The best model can be also loaded using the :func:`deepinv.Trainer.load_best_model` method.

    |sep|

    :Physics Generators:

    :param None, deepinv.physics.generator.PhysicsGenerator physics_generator: Optional :ref:`physics generator <physics_generators>` for generating
        the physics operators. If not `None`, the physics operators are randomly sampled at each iteration using the generator.
        Should be used in conjunction with ``online_measurements=True``, no effect when ``online_measurements=False``. Also see ``loop_random_online_physics``. Default is ``None``.
    :param bool loop_random_online_physics: if `True`, resets the physics generator **and** noise model back to its initial state at the beginning of each epoch,
        so that the same measurements are generated each epoch. Requires `shuffle=False` in dataloaders. If `False`, generates new physics every epoch.
        Used in conjunction with ``online_measurements=True`` and `physics_generator` or noise model in `physics`, no effect when ``online_measurements=False``. Default is ``False``.

    .. warning::

        If the physics changes at each iteration for online measurements (e.g. if `physics_generator` is used to generate random physics operators or noise model is used),
        the generated measurements will randomly vary each epoch.
        If this is not desired (i.e. you want the same online measurements each epoch), set ``loop_random_online_physics=True``.
        This resets the physics generator and noise model's random generators every epoch.

        **Caveat**: this requires ``shuffle=False`` in your dataloaders.

        An alternative, safer solution is to generate and save params offline using :func:`deepinv.datasets.generate_dataset`.
        The params dict will then be automatically updated every time data is loaded.

    |sep|

    :Model Saving:

    :param str save_path: Directory in which to save the trained model. Default is ``"."`` (current folder).
    :param int ckp_interval: The model is saved every ``ckp_interval`` epochs. Default is ``1``.
    :param str ckpt_pretrained: path of the pretrained checkpoint. If `None` (default), no pretrained checkpoint is loaded.

    Training details are saved every ``ckp_interval`` epochs in the following format

    ::

        save_path/yyyy-mm-dd_hh-mm-ss/ckp_{epoch}.pth.tar

    where ``.pth.tar`` file contains a dictionary with the keys:

    - `epoch`: current epoch number when saved
    - `state_dict`: model parameters state dictionary
    - `loss`: loss history on train set
    - `train_metrics`: metric history on train set
    - `eval_loss`: loss history on eval set
    - `eval_metrics`: metric history on eval set
    - `optimizer`: optimizer state dictionary, or ``None`` if not used
    - `scheduler`: learning rate scheduler state dictionary, or ``None`` if not used

    |sep|

    :Comparison with Pseudoinverse Baseline:

    :param bool compare_no_learning: If ``True``, the no learning method is compared to the network reconstruction. Default is ``False``.
    :param str, Reconstructor no_learning_method: Reconstruction method used for the no learning comparison. Options are ``'A_dagger'``, ``'A_adjoint'``,
        ``'prox_l2'``, or ``'y'``. Default is ``'A_adjoint'``. The user can also provide a custom method by overriding the
        :func:`no_learning_inference <deepinv.Trainer.no_learning_inference>` method. Default is ``'A_adjoint'``.

    |sep|

    :Plotting:

    :param bool plot_images: Plots reconstructions every ``ckp_interval`` epochs. Default is ``False``.
    :param bool plot_measurements: Plot the measurements y, default is ``True``.
    :param bool plot_convergence_metrics: Plot convergence metrics for model, default is ``False``.
    :param str rescale_mode: Rescale mode for plotting images. Default is ``'clip'``.

    |sep|

    :Verbose:

    :param bool verbose: Output training progress information in the console. Default is ``True``.
    :param bool verbose_individual_losses: **Deprecated.** This parameter is deprecated and will be removed in a future version.
        Individual losses are now always added to logs when multiple losses are present. Default is ``None``.
    :param bool show_progress_bar: Show a progress bar during training. Default is ``True``.
    :param int freq_update_progress_bar: progress bar postfix update frequency (measured in iterations). Defaults to 1.
        Increasing this may speed up training.
    :param bool check_grad: Compute and print the gradient norm at each iteration. Default is ``False``.

    |sep|

    :Weights & Biases:

    :param bool wandb_vis: Logs data onto Weights & Biases, see https://wandb.ai/ for more details. Default is ``False``.
    :param dict wandb_setup: Dictionary with the setup for wandb, see https://docs.wandb.ai/quickstart for more details. Default is ``{}``.
    :param int plot_interval: Frequency of plotting images to MLOps tools (wandb or MLflow) during evaluation (at the end of each epoch).
        If ``1``, plots at each epoch. Default is ``1``.

    |sep|

    :MLflow:

    :param bool mlflow_vis: Logs data onto MLflow, see https://mlflow.org/ for more details. Default is ``False``.
    :param dict mlflow_setup: Dictionary with the setup for mlflow, see https://www.mlflow.org/docs/latest/python_api/mlflow.html#mlflow.start_run for more details. Default is ``{}``.
    :param bool non_blocking_transfers: Use non-blocking host-to-device transfers for data loading. Default is ``True`` only when device is cuda. If device is not cuda, then this is forced to `False`.
        See `PyTorch docs <https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html>`_ for more details.
        It is advised to enable `pin_memory=True` in the dataloader when using this option for best performance.

    """

    model: torch.nn.Module
    physics: Physics | list[Physics]
    optimizer: torch.optim.Optimizer | None
    train_dataloader: torch.utils.data.DataLoader | list[torch.utils.data.DataLoader]
    epochs: int = 100
    max_batch_steps: int = 10**10
    losses: Loss | BaseLossScheduler | list[Loss] | list[BaseLossScheduler] = SupLoss()
    eval_dataloader: (
        torch.utils.data.DataLoader | list[torch.utils.data.Dataloader] | None
    ) = None
    early_stop: None | int = None
    scheduler: torch.optim.lr_scheduler.LRScheduler = None
    online_measurements: bool = False
    physics_generator: PhysicsGenerator | list[PhysicsGenerator] = None
    loop_random_online_physics: bool = False
    optimizer_step_multi_dataset: bool = True
    metrics: Metric | list[Metric] | None = field(default_factory=PSNR)
    compute_train_metrics: bool = True
    early_stop_on_losses: bool = False
    device: str | torch.device = get_device(verbose=False)
    ckpt_pretrained: str | None = None
    save_path: str | Path | None = "."
    compare_no_learning: bool = False
    no_learning_method: str | Reconstructor = "A_adjoint"
    grad_clip: float = None
    check_grad: bool = False
    wandb_vis: bool = False
    mlflow_vis: bool = False
    wandb_setup: dict = field(default_factory=dict)
    mlflow_setup: dict = field(default_factory=dict)
    ckp_interval: int = 1
    eval_interval: int = 1
    plot_interval: int = 1
    plot_images: bool = False
    plot_measurements: bool = True
    plot_convergence_metrics: bool = False
    rescale_mode: str = "clip"
    display_losses_eval: bool = None
    compute_eval_losses: bool = False
    log_train_batch: bool = False
    verbose: bool = True
    verbose_individual_losses: bool = None
    show_progress_bar: bool = True
    freq_update_progress_bar: int = 1
    mixed_precision: bool | str = False
    non_blocking_transfers: bool = True

    def __post_init__(self):
        self.device = torch.device(self.device)
        if self.display_losses_eval is not None:
            warnings.warn(
                "Argument 'display_losses_eval' is deprecated and will be removed in a future version. "
                f"Use 'compute_eval_losses' instead. Setting 'compute_eval_losses' to {self.display_losses_eval}...",
                DeprecationWarning,
                stacklevel=2,
            )
            self.compute_eval_losses = self.display_losses_eval
        if self.verbose_individual_losses is not None:
            warnings.warn(
                "Argument 'verbose_individual_losses' is deprecated and will be removed in a future version. "
                "Individual losses are now always added to logs when multiple losses are present.",
                DeprecationWarning,
                stacklevel=2,
            )
        # Cache flag for whether model.forward accepts 'update_parameters'
        self._model_accepts_update_parameters = False
        if isinstance(self.mixed_precision, str):
            if self.mixed_precision not in ["float16", "bfloat16", "fp16", "bf16"]:
                raise ValueError(
                    f'Mixed precision only supports "float16" and "bfloat16", got {self.mixed_precision}. For full float32 training, simply pass mixed_precision=False.'
                )
            self.mixed_precision = {
                "float16": torch.float16,
                "fp16": torch.float16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
            }[self.mixed_precision]
        if isinstance(
            self.mixed_precision, torch.dtype
        ) and self.mixed_precision not in [torch.float16, torch.bfloat16]:
            raise ValueError(
                f"For mixed-precision training, only float16 and bfloat16 are supported, but got torch dtype {self.mixed_precision}"
            )
        if isinstance(self.mixed_precision, bool) and self.mixed_precision:
            self.mixed_precision = torch.float16  # Default AMP dtype
        if not isinstance(self.mixed_precision, (bool, torch.dtype)):
            raise ValueError(
                f"mixed_precision must be a str, bool, or torch.dtype, but got {self.mixed_precision} of type {type(self.mixed_precision)}"
            )
        if self.mixed_precision and self.device.type != "cuda":
            warnings.warn(
                "Trainer running with AMP, but not training on CUDA device. Performance speedup not guaranteed."
            )
        if self.mixed_precision:
            warnings.warn(
                "Trainer running with AMP. This is not expected to work with models in complex dtypes."
            )
            warnings.warn(
                "Trainer running with AMP. This is an experimental feature, if issues are encountered, we appreciate bug reports."
            )

        if self.non_blocking_transfers and not devices_equal(self.device, "cuda"):
            warnings.warn(
                "non_blocking_transfers=True can only be used when device is cuda. Setting non_blocking_transfers=False..."
            )
            self.non_blocking_transfers = False

    def setup_train(self, train: bool = True, **kwargs):
        r"""
        Set up the training process.

        It initializes the wandb logging, the different metrics, the save path, the physics and dataloaders,
        and the pretrained checkpoint if given.

        :param bool train: whether model is being trained.
        """
        if not isinstance(self.train_dataloader, (list, tuple)):
            self.train_dataloader = [self.train_dataloader]

        if self.eval_dataloader is not None and not isinstance(
            self.eval_dataloader, (list, tuple)
        ):
            self.eval_dataloader = [self.eval_dataloader]

        for loader in self.train_dataloader + (
            self.eval_dataloader if self.eval_dataloader is not None else []
        ):
            if loader is not None and isinstance(loader, torch.utils.data.DataLoader):
                check_dataset(loader.dataset)
                # Suggest enabling pinned memory to make non-blocking H2D copies effective on CUDA
                if (
                    self.non_blocking_transfers
                    and devices_equal(self.device, "cuda")
                    and hasattr(loader, "pin_memory")
                    and not loader.pin_memory
                ):
                    warnings.warn(
                        "non_blocking_transfers=True but DataLoader.pin_memory=False; set pin_memory=True to overlap host-device copies with compute.",
                        stacklevel=2,
                    )
                    # See: https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html#conclusion

        self.save_path = Path(self.save_path) if self.save_path else None

        self.G = len(self.train_dataloader)

        if (
            self.wandb_setup != {}
            and self.wandb_setup is not None
            and not self.wandb_vis
        ):
            warnings.warn(
                "wandb_vis is False but wandb_setup is provided. Wandb deactivated (wandb_vis=False)."
            )

        if (
            self.mlflow_setup != {}
            and self.mlflow_setup is not None
            and not self.mlflow_vis
        ):  # pragma: no cover
            warnings.warn(
                "mlflow_vis is False but mlflow_setup is provided. Mlflow deactivated (mlflow_vis=False)."
            )

        if self.physics_generator is not None and not self.online_measurements:
            warnings.warn(
                "Physics generator is provided but online_measurements is False. Physics generator will not be used."
            )
        elif (
            self.physics_generator is not None
            and self.online_measurements
            and self.loop_random_online_physics
        ):
            warnings.warn(
                "Generated measurements repeat each epoch. Ensure that dataloader is not shuffling."
            )

        self.epoch_start = 0

        self.conv_metrics = None
        # wandb initialization
        if self.wandb_vis:
            import wandb

            if wandb.run is None:
                wandb.init(**self.wandb_setup)

        if self.mlflow_vis:
            import mlflow

            if mlflow.active_run() is None:
                mlflow.start_run(**self.mlflow_setup)

        if not isinstance(self.losses, (list, tuple)):
            self.losses = [self.losses]

        for l in self.losses:
            self.model = l.adapt_model(self.model)

        if self.metrics is None:
            self.metrics = []

        if not isinstance(self.metrics, (list, tuple)):
            self.metrics = [self.metrics]

        if len(self.metrics) == 0 and not train:
            self.compute_eval_losses = True
            warnings.warn(
                "As no metrics were provided for testing, "
                "evaluating with provided losses instead of metrics"
            )

        # losses
        self.logs_total_loss_train = AverageMeter("Training loss", ":.2e")
        self.logs_losses_train = [
            AverageMeter("Training loss " + l.__class__.__name__, ":.2e")
            for l in self.losses
        ]

        self.logs_total_loss_eval = AverageMeter("Validation loss", ":.2e")
        self.logs_losses_eval = [
            AverageMeter("Validation loss " + l.__class__.__name__, ":.2e")
            for l in self.losses
        ]

        self.loss_history = {}
        self.eval_loss_history = {}
        for l in self.losses:
            self.loss_history[l.__class__.__name__] = []
            self.eval_loss_history[l.__class__.__name__] = []

        # metrics
        self.logs_metrics_train = [
            AverageMeter("Training metric " + l.__class__.__name__, ":.2e")
            for l in self.metrics
        ]

        self.logs_metrics_eval = [
            AverageMeter("Validation metric " + l.__class__.__name__, ":.2e")
            for l in self.metrics
        ]
        if self.compare_no_learning:
            self.logs_metrics_no_learning = [
                AverageMeter("Validation metric " + l.__class__.__name__, ":.2e")
                for l in self.metrics
            ]

        self.eval_metrics_history = {}
        self.train_metrics_history = {}
        for l in self.metrics:
            self.eval_metrics_history[l.__class__.__name__] = []
            self.train_metrics_history[l.__class__.__name__] = []

        # gradient clipping
        if train and self.check_grad:
            self.check_grad_val = AverageMeter("Gradient norm", ":.2e")

        if self.save_path:
            # NOTE: Two separate training should not write to the same
            # directory. For this reason, we make sure the directory does not
            # already exist.
            dir_path = f"{self.save_path}/{get_timestamp()}"
            # Acquire the output directory (might fail with an exception)
            os.makedirs(dir_path, exist_ok=False)
            self.save_path = dir_path
        else:
            self.save_path = None

        # count the overall training parameters
        if self.verbose and train:
            params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            print(f"The model has {params} trainable parameters")

        # make physics and data_loaders of list type
        if not isinstance(self.physics, (list, tuple)):
            self.physics = [self.physics]

        if self.physics_generator is not None and not isinstance(
            self.physics_generator, (list, tuple)
        ):
            self.physics_generator = [self.physics_generator]

        self.save_folder_im = None

        if self.early_stop is not None and self.eval_dataloader is None:
            warnings.warn(
                "early_stop is set but no eval_dataloader is provided. early_stop will be ignored."
            )
        elif isinstance(self.early_stop, bool):  # for backwards compatibility
            if self.early_stop:
                self.early_stop = 3
                warnings.warn(
                    "early_stop should be an integer or None. Setting early_stop=3. "
                    "This behaviour will be deprecated in future versions.",
                    DeprecationWarning,
                )
            else:
                self.early_stop = None
        elif self.early_stop is not None:
            if not (
                isinstance(self.early_stop, int) and self.early_stop > 0
            ):  # pragma: no cover
                raise ValueError("early_stop should be a positive integer or None.")

        if self.early_stop:
            if self.early_stop_on_losses:
                if len(self.losses) <= 0:  # pragma: no cover
                    raise ValueError(
                        "At least one loss should be provided for early stopping "
                        "if early_stop_on_losses=True."
                    )
                if not self.compute_eval_losses:  # pragma: no cover
                    raise ValueError(
                        "compute_eval_losses should be True when "
                        "early_stop_on_losses is True."
                    )
            else:
                if len(self.metrics) <= 0:  # pragma: no cover
                    raise ValueError(
                        "At least one metric should be provided for early stopping "
                        "if early_stop_on_losses=False."
                    )
        if (
            self.freq_update_progress_bar == 1
            and self.verbose
            and self.show_progress_bar
        ):
            warnings.warn(
                "Update progress bar frequency of 1 may slow down training on GPU. Consider setting freq_update_progress_bar > 1."
            )

        _ = self.load_model()

        if train and self.epochs <= self.epoch_start:
            warnings.warn(
                f"No training will be done because epochs ({self.epochs}) <= loaded epoch_start ({self.epoch_start}) from checkpoint."
            )

        # Cache whether model.forward accepts 'update_parameters' to avoid per-call inspect
        try:
            sig = inspect.signature(self.model.forward)
            self._model_accepts_update_parameters = (
                "update_parameters" in sig.parameters
            )
        except (ValueError, TypeError, AttributeError):
            self._model_accepts_update_parameters = False

        self.scaler = GradScaler(
            device=self.device.type, enabled=self.mixed_precision == torch.float16
        )

    def load_model(
        self, ckpt_pretrained: str | Path = None, strict: bool = True
    ) -> dict:
        """Load model from checkpoint.

        :param str ckpt_pretrained: checkpoint filename. If `None`, use checkpoint passed to class init.
            If not `None`, override checkpoint passed to class.
        :param bool strict: strict load weights to model.
        :return: if checkpoint loaded, return checkpoint dict, else return ``None``
        """
        if ckpt_pretrained is None and self.ckpt_pretrained is not None:
            ckpt_pretrained = self.ckpt_pretrained
            # Set to None to prevent it being loaded again
            self.ckpt_pretrained = None

        if ckpt_pretrained is not None:
            checkpoint = torch.load(
                ckpt_pretrained, map_location=self.device, weights_only=False
            )
            self.model.load_state_dict(checkpoint["state_dict"], strict=strict)
            msg = "Model"
            if "optimizer" in checkpoint and self.optimizer is not None:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
                msg += ", optimizer"
            if "scheduler" in checkpoint and self.scheduler is not None:
                self.scheduler.load_state_dict(checkpoint["scheduler"])
                msg += ", scheduler"
            if "wandb_id" in checkpoint and self.wandb_vis:
                self.wandb_setup["id"] = checkpoint["wandb_id"]
                self.wandb_setup["resume"] = "allow"
                msg += ", wandb_id"
            if "mlflow_id" in checkpoint and self.mlflow_vis:  # pragma: no cover
                self.mlflow_setup["run_id"] = checkpoint["mlflow_id"]
                msg += ", mlflow_id"
            if "epoch" in checkpoint:
                self.epoch_start = checkpoint["epoch"] + 1
                msg += ", epoch_start"

            if self.verbose:
                print(f"{msg} successfully loaded from checkpoint: {ckpt_pretrained}")
            return checkpoint

    def log_metrics_mlops(self, logs: dict, step: int, train: bool = True):
        r"""
        Log the metrics to MLOps tools including wandb and MLflow.

        It logs the metrics to wandb and MLflow.

        :param dict logs: Dictionary containing the metrics to log.
        :param int step: Current step to log. If ``Trainer.log_train_batch=True``, this is the batch iteration, if ``False`` (default), this is the epoch.
        :param bool train: If ``True``, the model is trained, otherwise it is evaluated.
        """
        if step is None:
            raise ValueError("wandb logging step must be specified.")

        if not train:
            logs = {"Eval " + str(key): val for key, val in logs.items()}

        if self.wandb_vis:
            import wandb

            wandb.log(logs, step=step)

        if self.mlflow_vis:
            import mlflow

            mlflow.log_metrics(logs, step=step)

    def check_clip_grad(self):
        r"""
        Check the gradient norm and perform gradient clipping if necessary.

        """
        grad_norm = None
        if self.grad_clip is not None:
            # Total norm as a single vector over all parameters
            self.scaler.unscale_(self.optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip
            )

        if self.check_grad:
            if grad_norm is not None:
                grad_norm = grad_norm.pow(2).sum().sqrt().item()
            else:
                self.scaler.unscale_(self.optimizer)
                grads = [
                    param.grad.detach().flatten()
                    for param in self.model.parameters()
                    if param.grad is not None
                ]
                grad_norm = torch.cat(grads).norm().item()
            self.check_grad_val.update(grad_norm)

        return grad_norm

    def get_autocast_context(self):
        if self.mixed_precision in [torch.float16, torch.bfloat16]:
            return autocast(device_type=self.device.type, dtype=self.mixed_precision)
        return nullcontext()

    def get_samples_online(self, iterators, g):
        r"""
        Get the samples for the online measurements.

        In this setting, a new sample is generated at each iteration by calling the physics operator.

        Assumes the dataloader returns ground truth `x`, or tuples of (`x`, `params`), or a dict with `"x"` key and optional `"params"` key. Note that `params` are ignored if a physics generator is provided.

        :param list iterators: List of dataloader iterators.
        :param int g: Current dataloader index.
        :returns: a dict with keys ``"x"``, ``"y"``, ``"physics"`` and any additional batch data
            (e.g. ``"mask"``) passed to the metrics.
        """
        data = next(iterators[g])
        data = batch_as_dict(data)

        if "x" not in data:
            raise ValueError(
                "Dataloader must return ground truth `x` for online measurements."
            )

        if "y" in data:
            warnings.warn(
                f"Generating online measurements requires dataloader to return tensor `x` or (tensor `x`, dict `params`) but got key 'y' in dataloader output. Discarding 'y' and using online measurements instead."
            )

        x, params = data["x"], data.get("params", {})

        x = x.to(self.device, non_blocking=self.non_blocking_transfers)
        physics = self.physics[g]

        if self.physics_generator is not None:
            if "params" in data:  # not empty params
                warnings.warn(
                    "Physics generator is provided but dataloader also returns params. Ignoring params from dataloader."
                )
            params = self.physics_generator[g].step(batch_size=x.size(0))

        # Update parameters both via update and, if implemented in physics, via forward pass
        physics.update(**params)
        y = physics(x, **params)

        out = BatchDict(self._extra_batch_data(data))
        out["x"], out["y"], out["physics"] = x, y, physics
        return out

    def get_samples_offline(self, iterators, g):
        r"""
        Get the samples for the offline measurements.

        In this setting, samples have been generated offline and are loaded from the dataloader.
        You can override this function to add custom data.

        If the dataloader returns 3-tuples, this is assumed to be ``(x, y, params)`` where
        ``params`` is a dict of physics generator params. These params are then used to update
        the physics. The dataloader batch can also be a dict with ``"x"``, ``"y"`` and optional
        ``"params"`` keys (see :func:`deepinv.datasets.check_dataset`).

        :param list iterators: List of dataloader iterators.
        :param int g: Current dataloader index.
        :returns: a dict with keys ``"x"``, ``"y"``, ``"physics"`` and any additional batch data
            (e.g. ``"mask"``) passed to the metrics.
        """
        data = next(iterators[g])
        data = batch_as_dict(data)

        if "y" not in data:
            raise ValueError(
                "If online_measurements=False, the dataloader should output a dict with key 'y' (and optionally 'x' or 'params')"
            )

        x, y, params = data.get("x", None), data["y"], data.get("params", None)
        batch_size_y = y[0].size(0) if isinstance(y, TensorList) else y.size(0)

        if x is not None:
            batch_size_x = x[0].size(0) if isinstance(x, TensorList) else x.size(0)

            if batch_size_x != batch_size_y:  # pragma: no cover
                raise ValueError(
                    f"Data x, y must have same batch size, but got {batch_size_x}, {batch_size_y}"
                )

            x = x.to(self.device, non_blocking=self.non_blocking_transfers)

        y = y.to(self.device, non_blocking=self.non_blocking_transfers)
        physics = self.physics[g]

        if params is not None:
            params = {
                k: (
                    p.to(self.device, non_blocking=self.non_blocking_transfers)
                    if isinstance(p, torch.Tensor)
                    else p
                )
                for k, p in params.items()
            }
            physics.update(**params)

        out = BatchDict(self._extra_batch_data(data))
        out["x"], out["y"], out["physics"] = x, y, physics
        return out

    def _extra_batch_data(self, data: dict) -> dict:
        r"""Extract additional batch data (e.g. ``mask``) to be passed to the metrics.

        Any key of the dataloader batch dict other than ``"x"``, ``"y"`` and ``"params"`` is returned
        here, with tensors moved to the trainer device.

        :param dict data: batch in dict format (see :func:`deepinv.datasets.base.batch_as_dict`).
        :returns: dict of additional batch data.
        """
        return {
            k: (
                v.to(self.device, non_blocking=self.non_blocking_transfers)
                if isinstance(v, torch.Tensor)
                else v
            )
            for k, v in data.items()
            if k not in ("x", "y", "params")
        }

    def get_samples(self, iterators, g):
        r"""
        Get the samples.

        This function returns a dict containing the data necessary for the model inference:
        the measurement, the ground truth, and the current physics operator, plus any additional batch data.

        :param list iterators: List of dataloader iterators.
        :param int g: Current dataloader index.
        :returns: a dict with keys ``"x"``, ``"y"``, ``"physics"`` and any additional batch data
            (e.g. ``"mask"``) passed to the metrics. For backward compatibility, tuple unpacking
            ``x, y, physics = out`` is still supported but deprecated.
        """
        if self.online_measurements:  # the measurements y are created on-the-fly
            out = self.get_samples_online(iterators, g)
        else:  # the measurements y were pre-computed
            out = self.get_samples_offline(iterators, g)

        if isinstance(out, (tuple, list)):  # legacy override returning a tuple
            warnings.warn(
                "Returning a tuple (x, y, physics) from `get_samples_online`/`get_samples_offline` is deprecated. "
                "Return a dict with keys 'x', 'y', 'physics' (and any extra data) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            out = BatchDict({"x": out[0], "y": out[1], "physics": out[2]})
        elif not isinstance(out, BatchDict):
            out = BatchDict(out)

        x = out.get("x")
        if x is not None:  # If x is None, we are in unsupervised case
            if torch.isinf(x).any() or torch.isnan(x).any():
                warnings.warn("x contains NaN or inf values.")

        return out

    def model_inference(self, y, physics, x=None, train=True, **kwargs):
        r"""
        Perform the model inference.

        It returns the network reconstruction given the samples.

        :param torch.Tensor y: Measurement.
        :param deepinv.physics.Physics physics: Current physics operator.
        :param torch.Tensor x: Optional ground truth, used for computing convergence metrics.
        :returns: The network reconstruction.
        """

        # check if the forward has 'update_parameters' method (cached), and if so, update the parameters
        if self._model_accepts_update_parameters:
            kwargs["update_parameters"] = True

        if train:
            self.model.train()
            with self.get_autocast_context():
                x_net = self.model(y, physics, **kwargs)
            return x_net
        else:
            self.model.eval()
            with torch.no_grad():
                if self.plot_convergence_metrics:
                    x_net, self.conv_metrics = self.model(
                        y,
                        physics,
                        x_gt=x,
                        compute_metrics=True,
                        **kwargs,
                    )
                else:
                    x_net = self.model(y, physics, **kwargs)

            return x_net

    def compute_loss(
        self,
        physics,
        x,
        y,
        train: bool = True,
        epoch: int = None,
        step: bool = False,
        **kwargs,
    ):
        r"""
        Compute the loss and perform the backward pass.

        It evaluates the reconstruction network, computes the losses, and performs the backward pass.

        :param deepinv.physics.Physics physics: Current physics operator.
        :param torch.Tensor x: Ground truth.
        :param torch.Tensor y: Measurement.
        :param bool train: If ``True``, the model is trained, otherwise it is evaluated.
        :param int epoch: current epoch.
        :param bool step: Whether to perform an optimization step when computing the loss.
        :param kwargs: additional batch data (e.g. ``mask``) returned by the dataloader, passed to each loss.
        :returns: (tuple) The network reconstruction x_net (for plotting and computing metrics) and
            the logs (for printing the training progress).
        """
        logs = {}

        if train and step:
            # set_to_none=True can slightly reduce overhead vs. zeroing memory
            self.optimizer.zero_grad(set_to_none=True)

        if train or self.compute_eval_losses:
            # Evaluate reconstruction network
            x_net = self.model_inference(y=y, physics=physics, x=x, train=True)

            # Compute the losses
            loss_total = 0
            for k, l in enumerate(self.losses):
                if train:  # we only do mixed precision when training
                    with self.get_autocast_context():
                        loss = l(
                            x=x,
                            x_net=x_net,
                            y=y,
                            physics=physics,
                            model=self.model,
                            epoch=epoch,
                            **kwargs,
                        )
                else:
                    loss = l(
                        x=x,
                        x_net=x_net,
                        y=y,
                        physics=physics,
                        model=self.model,
                        epoch=epoch,
                        **kwargs,
                    )
                loss_total += loss.mean()
                meters = (
                    self.logs_losses_train[k] if train else self.logs_losses_eval[k]
                )
                meters.update(loss.detach().cpu().numpy())
                if len(self.losses) > 1:
                    logs[l.__class__.__name__] = meters.avg

            meters = self.logs_total_loss_train if train else self.logs_total_loss_eval
            meters.update(loss_total.item())
            logs[f"TotalLoss"] = meters.avg
        else:
            loss_total = 0
            x_net = None

        if train:
            self.scaler.scale(loss_total).backward()  # Backward the total loss

            # GradScaler forbids calling unscale_() more than once per optimizer between step() calls.
            defer_clip = (
                self.scaler.is_enabled()
                and self.optimizer_step_multi_dataset
                and not step
            )
            if not defer_clip:
                norm = self.check_clip_grad()
                if norm is not None:
                    logs["gradient_norm"] = self.check_grad_val.avg

            if step:
                self.scaler.step(self.optimizer)  # Optimizer step
                self.scaler.update()

        return loss_total, x_net, logs

    def compute_metrics(
        self, x, x_net, y, physics, logs, train=True, epoch: int = None, **kwargs
    ):
        r"""
        Compute the metrics.

        It computes the metrics over the batch.

        :param torch.Tensor x: Ground truth.
        :param torch.Tensor x_net: Network reconstruction.
        :param torch.Tensor y: Measurement.
        :param deepinv.physics.Physics physics: Current physics operator.
        :param dict logs: Dictionary containing the logs for printing the training progress.
        :param bool train: If ``True``, the model is trained, otherwise it is evaluated.
        :param int epoch: current epoch.
        :param kwargs: additional batch data (e.g. ``mask``) returned by the dataloader, passed to each metric.
        :returns: The reconstructed signal during eval (if `x_net=None`) and the logs with the metrics
        """

        if len(self.metrics) > 0 and (
            not (train and self.compute_train_metrics) or x_net is None
        ):
            # re-evaluate the model in eval mode if needed
            x_net = self.model_inference(y=y, physics=physics, x=x, train=False)

        # Compute the metrics over the batch
        with torch.no_grad():
            for k, l in enumerate(self.metrics):
                metric = l(
                    x=x,
                    x_net=x_net,
                    y=y,
                    physics=physics,
                    model=self.model,
                    **kwargs,
                )

                current_log = (
                    self.logs_metrics_train[k] if train else self.logs_metrics_eval[k]
                )
                current_log.update(metric.detach().cpu().numpy())
                logs[l.__class__.__name__] = current_log.avg

                if not train and self.compare_no_learning:
                    x_lin = self.no_learning_inference(y, physics)
                    no_learning_model = self._NoLearningModel(trainer=self)
                    metric = l(
                        x=x,
                        x_net=x_lin,
                        y=y,
                        physics=physics,
                        model=no_learning_model,
                        **kwargs,
                    )
                    self.logs_metrics_no_learning[k].update(
                        metric.detach().cpu().numpy()
                    )
                    logs[f"{l.__class__.__name__} no learning"] = (
                        self.logs_metrics_no_learning[k].avg
                    )
        return x_net, logs

    def no_learning_inference(self, y, physics):
        r"""
        Perform the no learning inference.

        By default it returns the (linear) pseudo-inverse reconstruction given the measurement.

        :param torch.Tensor y: Measurement.
        :param deepinv.physics.Physics physics: Current physics operator.
        :returns: Reconstructed image.
        """

        y = y.to(self.device)
        if isinstance(self.no_learning_method, Reconstructor):
            x_nl = self.no_learning_method(y, physics)
        elif self.no_learning_method == "A_adjoint" and hasattr(physics, "A_adjoint"):
            if isinstance(physics, torch.nn.DataParallel):
                x_nl = physics.module.A_adjoint(y)
            else:
                x_nl = physics.A_adjoint(y)
        elif self.no_learning_method == "A_dagger" and hasattr(physics, "A_dagger"):
            if isinstance(physics, torch.nn.DataParallel):
                x_nl = physics.module.A_dagger(y)
            else:
                x_nl = physics.A_dagger(y)
        elif self.no_learning_method == "prox_l2" and hasattr(physics, "prox_l2"):
            # this is a regularized version of the pseudo-inverse, with an l2 regularization
            # with parameter set to 5.0 for a mild regularization
            if isinstance(physics, torch.nn.DataParallel):
                x_nl = physics.module.prox_l2(0.0, y, 5.0)
            else:
                x_nl = physics.prox_l2(0.0, y, 5.0)
        elif self.no_learning_method == "y":
            x_nl = y
        else:
            raise ValueError(
                f"No learning reconstruction method {self.no_learning_method} not recognized or physics does not implement it"
            )

        return x_nl

    class _NoLearningModel(Reconstructor):
        def __init__(self, *, trainer: Trainer):
            super().__init__()
            self.trainer = trainer

        def forward(self, y, physics, **kwargs):
            if kwargs:
                warnings.warn(
                    f"The learning-free model in Trainer expects no keyword argument, but got {list(kwargs.keys())}. "
                    "You might be using metrics which pass extra arguments to the trained model but the learning-free model does not use them.",
                    UserWarning,
                    stacklevel=1,
                )
            return self.trainer.no_learning_inference(y, physics)

    def step(
        self,
        epoch,
        progress_bar,
        train_ite: int = None,
        train: bool = True,
        last_batch: bool = False,
        update_progress_bar=False,
    ):
        r"""
        Train/Eval a batch.

        It performs the forward pass, the backward pass, and the evaluation at each iteration.

        :param int epoch: Current epoch.
        :param progress_bar: `tqdm <https://tqdm.github.io/docs/tqdm/>`_ progress bar.
        :param int train_ite: train iteration, only needed for logging if ``Trainer.log_train_batch=True``
        :param bool train: If ``True``, the model is trained, otherwise it is evaluated.
        :param bool last_batch: If ``True``, the last batch of the epoch is being processed.
        :returns: The current physics operator, the ground truth, the measurement, and the network reconstruction.
        """
        if train and self.optimizer_step_multi_dataset:
            self.optimizer.zero_grad(set_to_none=True)  # Clear stored gradients

        # random permutation of the dataloaders
        G_perm = np.random.permutation(self.G)
        loss = 0

        if self.log_train_batch and train:
            self.reset_metrics()

        for g in G_perm:  # for each dataloader
            samples = self.get_samples(
                self.current_train_iterators if train else self.current_eval_iterators,
                g,
            )
            x, y, physics_cur = samples["x"], samples["y"], samples["physics"]
            extra = {
                k: v for k, v in samples.items() if k not in ("x", "y", "physics")
            }

            # Compute loss and perform backprop
            loss_cur, x_net, logs = self.compute_loss(
                physics_cur,
                x,
                y,
                train=train,
                epoch=epoch,
                step=(not self.optimizer_step_multi_dataset),
                **extra,
            )
            loss += loss_cur

            # compute metrics
            if self.compute_train_metrics or not train:
                if x_net is not None:
                    x_net = x_net.detach()

                x_net, logs = self.compute_metrics(
                    x, x_net, y, physics_cur, logs, train=train, epoch=epoch, **extra
                )

            # Update the progress bar
            if update_progress_bar:  # implicit syncing with gpu, slow
                progress_bar.set_postfix(logs)

        if self.log_train_batch and train:
            self.log_metrics_mlops(logs, step=train_ite, train=train)

        if train and self.optimizer_step_multi_dataset:
            if self.scaler.is_enabled():
                # Gradients from all datasets have now been accumulated
                norm = self.check_clip_grad()
                if norm is not None:
                    logs["gradient_norm"] = self.check_grad_val.avg
            self.scaler.step(self.optimizer)  # Optimizer step
            self.scaler.update()

        if last_batch:
            if self.verbose and not self.show_progress_bar:
                print(
                    f"{'Train' if train else 'Eval'} epoch {epoch}:"
                    f" {', '.join([f'{k}={round(v, 3)}' for (k, v) in logs.items()])}"
                )

            if self.log_train_batch and train:
                logs["step"] = train_ite
            elif train:
                logs["step"] = epoch
                self.log_metrics_mlops(logs, step=epoch, train=train)
            elif self.log_train_batch:  # train=False
                logs["step"] = train_ite
                self.log_metrics_mlops(logs, step=train_ite, train=train)
            else:
                self.log_metrics_mlops(logs, step=epoch, train=train)

            self.plot(
                epoch,
                physics_cur,
                x,
                y,
                x_net.detach() if x_net is not None else None,
                train=train,
            )

    def plot(self, epoch, physics, x, y, x_net, train=True):
        r"""
        Plot ground truths, measurements and reconstructions and at test time, optionally save them.

        .. note::

            Images can be saved to disk at test time by providing a value for the parameter ``save_folder_im``
            when calling the method :func:`deepinv.Trainer.test`. Note that in that case, every test sample is saved and not only the first ones.

        :param int epoch: Current epoch.
        :param deepinv.physics.Physics physics: Current physics operator.
        :param torch.Tensor x: Ground truth.
        :param torch.Tensor y: Measurement.
        :param torch.Tensor x_net: Network reconstruction.
        :param bool train: If ``True``, the model is trained, otherwise it is evaluated.
        """
        post_str = "Training" if train else "Eval"

        plot_images = self.plot_images and ((epoch + 1) % self.plot_interval == 0)
        save_images = self.save_folder_im is not None

        if plot_images or save_images:
            if self.compare_no_learning:
                x_nl = self.no_learning_inference(y, physics)
            else:
                x_nl = None

            imgs, titles, grid_image, caption = prepare_images(
                x, y=y, x_net=x_net, x_nl=x_nl, rescale_mode=self.rescale_mode
            )

        if plot_images:
            plot(
                imgs,
                titles=titles,
                show=self.plot_images,
                return_fig=True,
                rescale_mode=self.rescale_mode,
            )

            if self.wandb_vis:
                import wandb

                log_dict_post_epoch = {}
                images = wandb.Image(
                    grid_image,
                    caption=caption,
                )
                log_dict_post_epoch[post_str + " samples"] = images
                log_dict_post_epoch["step"] = epoch
                wandb.log(log_dict_post_epoch, step=epoch)

            if self.mlflow_vis:
                import mlflow

                image = TF.to_pil_image(grid_image, mode="RGB")
                mlflow.log_metrics({"step": epoch}, step=epoch)
                mlflow.log_image(image, key=f"{post_str} samples", step=epoch)

        if save_images:
            for k, img in enumerate(imgs):  # ground truths, reconstructions, etc.
                img_name = f"{self.save_folder_im}/{titles[k]}/"
                Path(img_name).mkdir(parents=True, exist_ok=True)
                for i in range(img.size(0)):
                    entry = img[i].unsqueeze(0)
                    save_image(entry, img_name + f"{self.img_counter + i}.png")

            self.img_counter += imgs[0].size(0)

        if self.conv_metrics is not None:
            plot_curves(
                self.conv_metrics,
                save_dir=f"{self.save_folder_im}/convergence_metrics/",
                show=True,
            )
            self.conv_metrics = None

    def save_model(self, filename, epoch, state=None):
        r"""
        Save the model.

        It saves the model every ``ckp_interval`` epochs in ``save_path/filename``.

        :param str filename: checkpoint filename.
        :param int epoch: Current epoch.
        :param dict state: custom objects to save with model
        """
        if state is None:
            state = {}

        if not self.save_path:
            return

        os.makedirs(str(self.save_path), exist_ok=True)
        state = state | {
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "loss": self.loss_history,
            "train_metrics": self.train_metrics_history,
            "eval_loss": self.eval_loss_history,
            "eval_metrics": self.eval_metrics_history,
            "optimizer": self.optimizer.state_dict() if self.optimizer else None,
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
        }
        if self.wandb_vis:
            import wandb

            state["wandb_id"] = wandb.run.id

        if self.mlflow_vis:
            import mlflow

            state["mlflow_id"] = mlflow.active_run().info.run_id

        torch.save(
            state,
            Path(self.save_path) / Path(filename),
        )

    def reset_metrics(self):
        r"""
        Reset the metrics.
        """
        self.img_counter = 0

        self.logs_total_loss_train.reset()
        self.logs_total_loss_eval.reset()

        for l in self.logs_losses_train:
            l.reset()

        for l in self.logs_losses_eval:
            l.reset()

        for l in self.logs_metrics_train:
            l.reset()

        for l in self.logs_metrics_eval:
            l.reset()

        if hasattr(self, "check_grad_val"):
            self.check_grad_val.reset()

    def save_best_model(self, epoch, train_ite, **kwargs):
        r"""
        Save the best model using validation metrics.

        By default, uses validation based on first metric. If no metric is provided (e.g. in self-supervised learning),
        uses the first loss on the eval dataset instead (requires having `compute_eval_losses=True`).

        Override this method to provide custom criterion.

        :param int epoch: Current epoch.
        :param int train_ite: Current training batch iteration, equal to (current epoch :math:`\times`
            number of batches) + current batch within epoch
        """
        k = 0  # index of the first metric
        if len(self.metrics) == 0:
            history = self.eval_loss_history[self.losses[k].__class__.__name__]
            lower_better = True
            if len(history) == 0:
                warnings.warn(
                    "No metric provided and no eval loss computed yet, can't save best model."
                )
                return  # no eval loss computed yet
        else:
            history = self.eval_metrics_history[self.metrics[k].__class__.__name__]
            lower_better = getattr(self.metrics[k], "lower_better", True)

        best_metric = min(history) if lower_better else max(history)
        curr_metric = history[-1]
        if (lower_better and curr_metric <= best_metric) or (
            not lower_better and curr_metric >= best_metric
        ):
            # Saving the model
            self.save_model("ckp_best.pth.tar", epoch)
            if self.verbose:
                print(f"Best model saved at epoch {epoch + 1}")

    def load_best_model(self):
        r"""
        Load the best model.

        It loads the model from the checkpoint saved during training.

        :returns: The model.
        """
        if not self.save_path:
            raise ValueError(
                "No save path provided. Please provide a save path to load the best model."
            )
        else:
            self.load_model(
                ckpt_pretrained=Path(self.save_path) / Path("ckp_best.pth.tar")
            )
        return self.model

    def stop_criterion(self, epoch, train_ite, **kwargs):
        r"""
        Stop criterion for early stopping.

        By default, stops optimization when first eval metric doesn't improve in the last 3 evaluations.

        If `early_stop_on_losses=True` (default is `False`)
        uses the first loss on the eval dataset instead (requires having `compute_eval_losses=True`).

        Override this method to early stop on a custom condition.

        :param int epoch: Current epoch.
        :param int train_ite: Current training batch iteration, equal to (current epoch :math:`\times` number
            of batches) + current batch within epoch
        :param dict metric_history: Dictionary containing the metrics history, with the metric name as key.
        :param list metrics: List of metrics used for evaluation.
        """
        k = 0  # use first metric

        if self.early_stop_on_losses:
            history = self.eval_loss_history[self.losses[k].__class__.__name__]
            lower_better = True
        else:
            history = self.eval_metrics_history[self.metrics[k].__class__.__name__]
            lower_better = getattr(self.metrics[k], "lower_better", True)

        best_metric = min(history) if lower_better else max(history)
        best_epoch = history.index(best_metric) * self.eval_interval

        stop = epoch > self.early_stop * self.eval_interval + best_epoch
        if stop and self.verbose:
            print(
                f"Early stopping triggered at epoch {epoch} as validation metrics have not improved in "
                f"the last {self.early_stop} validation steps. Disable it with early_stop=None, or "
                f"modify early_stop>0 to wait for more validation steps."
            )

        return stop

    def train(
        self,
    ):
        r"""
        Train the model.

        It performs the training process, including the setup, the evaluation, the forward and backward passes,
        and the visualization.

        :returns: The trained model.
        """
        self.setup_train()
        stop_flag = False
        for epoch in range(self.epoch_start, self.epochs):
            self.reset_metrics()

            ## Training
            self.current_train_iterators = [
                iter(loader) for loader in self.train_dataloader
            ]

            batches = min(
                [len(loader) - loader.drop_last for loader in self.train_dataloader]
            )

            if self.loop_random_online_physics and self.physics_generator is not None:
                for physics_generator in self.physics_generator:
                    physics_generator.reset_rng()

                for physics in self.physics:
                    if hasattr(physics.noise_model, "reset_rng"):
                        physics.noise_model.reset_rng()

            self.model.train()
            for i in (
                progress_bar := tqdm(
                    range(batches),
                    dynamic_ncols=True,
                    disable=(not self.verbose or not self.show_progress_bar),
                )
            ):
                progress_bar.set_description(f"Train epoch {epoch + 1}/{self.epochs}")
                last_batch = i == batches - 1
                train_ite = (epoch * batches) + i
                self.step(
                    epoch,
                    progress_bar,
                    train_ite=train_ite,
                    train=True,
                    last_batch=last_batch,
                    update_progress_bar=(i % self.freq_update_progress_bar == 0),
                )

                if self.log_train_batch or last_batch:
                    # store losses history
                    for idx, l in enumerate(self.losses):
                        self.loss_history[l.__class__.__name__].append(
                            self.logs_losses_train[idx].avg
                        )

                perform_eval = self.eval_dataloader and (
                    (
                        (epoch % self.eval_interval == 0 or epoch + 1 == self.epochs)
                        and not self.log_train_batch
                    )
                    or (
                        (i % self.eval_interval == 0 or i + 1 == batches)
                        and self.log_train_batch
                    )
                )
                if perform_eval and (last_batch or self.log_train_batch):
                    ## Evaluation
                    self.current_eval_iterators = [
                        iter(loader) for loader in self.eval_dataloader
                    ]

                    eval_batches = min(
                        [
                            len(loader) - loader.drop_last
                            for loader in self.eval_dataloader
                        ]
                    )

                    # close train progress bar
                    progress_bar.update(1)
                    progress_bar.close()
                    for j in (
                        eval_progress_bar := tqdm(
                            range(eval_batches),
                            dynamic_ncols=True,
                            disable=(not self.verbose or not self.show_progress_bar),
                            colour="green",
                        )
                    ):
                        eval_progress_bar.set_description(
                            f"Eval epoch {epoch + 1}/{self.epochs}"
                        )
                        self.step(
                            epoch,
                            eval_progress_bar,
                            train_ite=train_ite,
                            train=False,
                            last_batch=(j == eval_batches - 1),
                            update_progress_bar=(
                                i % self.freq_update_progress_bar == 0
                            ),
                        )

                    # store losses history
                    if self.compute_eval_losses:
                        for idx, l in enumerate(self.losses):
                            self.eval_loss_history[l.__class__.__name__].append(
                                self.logs_losses_eval[idx].avg
                            )

                    if self.compute_train_metrics:
                        for midx, m in enumerate(self.metrics):
                            self.train_metrics_history[m.__class__.__name__].append(
                                self.logs_metrics_train[midx].avg
                            )

                    # store metrics history
                    for midx, m in enumerate(self.metrics):
                        self.eval_metrics_history[m.__class__.__name__].append(
                            self.logs_metrics_eval[midx].avg
                        )

                    self.save_best_model(epoch, train_ite)

                    if self.early_stop is not None:
                        stop_flag = self.stop_criterion(epoch, train_ite)

                if train_ite + 1 > self.max_batch_steps:
                    stop_flag = True
                    progress_bar.update(1)
                    progress_bar.close()
                    break

            if self.scheduler:
                self.scheduler.step()

            if (
                epoch > 0 and epoch % self.ckp_interval == 0
            ) or epoch + 1 == self.epochs:
                self.save_model(f"ckp_{epoch}.pth.tar", epoch)

            if stop_flag:
                break

        if self.wandb_vis:
            import wandb

            wandb.finish()

        if self.mlflow_vis:
            import mlflow

            mlflow.end_run()

        return self.model

    def test(
        self,
        test_dataloader,
        save_path: str | Path = None,
        compare_no_learning: bool = True,
        log_raw_metrics: bool = False,
        metrics: Metric | list[Metric] | None = None,
    ) -> dict:
        r"""
        Test the model, compute metrics and plot images.

        .. note::

            It is possible to save the reconstructed images along with the ground truths and measurements by specifying a value for the parameter ``save_path``. Note that in this case, every test sample is saved and not only the first ones.

        :param torch.utils.data.DataLoader, list[torch.utils.data.DataLoader] test_dataloader: Test data loader(s), see :ref:`datasets user guide <datasets>`
            for how we expect data to be provided.
        :param str save_path: Path to the directory where to save the plotted images if desired (optional).
        :param bool compare_no_learning: If ``True``, the linear reconstruction is compared to the network reconstruction.
        :param bool log_raw_metrics: if `True`, also return non-aggregated metrics as a list.
        :param Metric, list[Metric], None metrics: Metric or list of metrics used for evaluation. If
            ``None``, uses the metrics provided during Trainer initialization.
        :returns: dict of metrics, timings (in sec) and peak GPU memory usage (in GB) results with means and stds.

        .. note::

                Timings correspond to total time for `test` to run, which also includes time to load data and compute metrics.
                Therefore, the reported runtime will be greater than just model inference timings.
        """
        if metrics is not None:
            self.metrics = metrics
        self.compare_no_learning = compare_no_learning

        # Disable mlops and visualization during testing
        former_values = (
            self.wandb_vis,
            self.wandb_setup,
            self.mlflow_vis,
            self.mlflow_setup,
            self.log_train_batch,
        )
        self.wandb_vis = False
        self.wandb_setup = {}
        self.mlflow_vis = False
        self.mlflow_setup = {}
        self.log_train_batch = False
        self.setup_train(train=False)
        self.save_folder_im = save_path

        self.reset_metrics()

        if not isinstance(test_dataloader, (list, tuple)):
            test_dataloader = [test_dataloader]

        for loader in test_dataloader:
            if isinstance(loader, torch.utils.data.DataLoader):  # pragma: no cover
                check_dataset(loader.dataset)

        self.current_eval_iterators = [iter(loader) for loader in test_dataloader]

        batches = min([len(loader) - loader.drop_last for loader in test_dataloader])

        # reset peak GPU memory usage counter
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        perf_counter_start = time.perf_counter()
        for i in (
            progress_bar := tqdm(
                range(batches),
                dynamic_ncols=True,
                disable=(not self.verbose or not self.show_progress_bar),
            )
        ):
            progress_bar.set_description(f"Test")
            self.step(
                0,
                progress_bar,
                train=False,
                last_batch=(i == batches - 1),
                update_progress_bar=(i % self.freq_update_progress_bar == 0),
            )

        (
            self.wandb_vis,
            self.wandb_setup,
            self.mlflow_vis,
            self.mlflow_setup,
            self.log_train_batch,
        ) = former_values

        if self.verbose:
            print("Test results:")

        out = {}
        for k, l in enumerate(self.logs_metrics_eval):
            if compare_no_learning:
                name = self.metrics[k].__class__.__name__ + " no learning"
                out[name] = self.logs_metrics_no_learning[k].avg
                out[name + "_std"] = self.logs_metrics_no_learning[k].std
                if log_raw_metrics:
                    out[name + "_vals"] = self.logs_metrics_no_learning[k].vals
                if self.verbose:
                    print(
                        f"{name}: {self.logs_metrics_no_learning[k].avg:.3f} +- {self.logs_metrics_no_learning[k].std:.3f}"
                    )

            name = self.metrics[k].__class__.__name__
            out[name] = l.avg
            out[name + "_std"] = l.std
            if log_raw_metrics:
                out[name + "_vals"] = l.vals
            if self.verbose:
                print(f"{name}: {l.avg:.3f} +- {l.std:.3f}")

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        perf_counter_end = time.perf_counter()
        elapsed_time = perf_counter_end - perf_counter_start

        # add runtime info
        out["runtime"] = elapsed_time
        if torch.cuda.is_available():
            # report in GB
            out["peak_gpu_memory_usage"] = (
                torch.cuda.max_memory_allocated() / (1024**3)
                if torch.cuda.is_available()
                else None
            )

        return out
