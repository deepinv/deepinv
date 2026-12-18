from __future__ import annotations

import os
from typing import Any, Callable, Literal
import warnings

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as dist_nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Dataset
from torch.utils.data.distributed import DistributedSampler

from deepinv.loss.metric import Metric
from deepinv.distributed.framework.distributed_utils import gather_metric_scores


def _reject_ddp_higher_order_gradient(grad: torch.Tensor) -> torch.Tensor:
    """Raise an error before DDP modifies a differentiable gradient in-place."""
    if torch.is_grad_enabled() or grad.requires_grad:
        raise RuntimeError(
            "Higher-order gradients are not supported by "
            "DistributedContext.distributed_data_parallel(). Use the "
            "autograd-aware DeepInv synchronization path without DDP instead."
        )
    return grad


def _global_gradient_allreduce_hook(ctx: DistributedContext, bucket):
    """Reduce a DDP gradient bucket over all ranks (inner and data-parallel) at once."""
    tensor = bucket.buffer()
    if ctx.gradient_reduction == "mean":
        # Divide before the sum, as DDP does, to avoid overflow in low precision.
        tensor.div_(ctx.global_world_size)
    return (
        dist.all_reduce(tensor, group=dist.group.WORLD, async_op=True)
        .get_future()
        .then(lambda future: future.value()[0])
    )


class DistributedContext:
    r"""
    Context manager for distributed computing.

    Handles:
    - Initialization/destruction of the process group (if `RANK` / `WORLD_SIZE` environment variables exist)
    - Backend choice: NCCL when one-GPU-per-process per node, else Gloo.
    - Device selection based on `LOCAL_RANK` and visible GPUs
    - Sharding helpers and tiny communication helpers

    .. note::
        The world size refers to the total number of processes (usually one per GPU).
        The rank of a process refers to its unique ID in the range [0, world_size-1].

    By default, all processes work on the same sample. If `inner_world_size` is set, each inner group of consecutive ranks works on its own sample, and gradients are synchronized across groups (data parallelism).
    Collectives and :meth:`local_indices` use the inner group by default.

    :param str | None backend: backend to use for distributed communication. If `None` (default), automatically selects NCCL for GPU or Gloo for CPU.
    :param bool cleanup: whether to clean up the process group on exit. Default is `True`.
    :param int | None seed: random seed for reproducible results. If provided, behavior depends on `seed_offset`. Default is `None`.
    :param bool seed_offset: whether to add rank offset to seed (each rank gets `seed + rank`). Default is `True`.
        When `True`: each process uses a unique seed for diverse random sequences.
        If `inner_world_size` is set, processes of the same inner group share the same seed.
        When `False`: all processes share the same seed for synchronized randomness.
    :param bool deterministic: whether to use deterministic cuDNN operations. Default is `False`.
    :param str | None device_mode: device selection mode. Options are `'cpu'`, `'gpu'`, or `None` for automatic. Default is `None`.
    :param int | None inner_world_size: number of processes working on the same sample. Must divide the world size. If `None` (default), all processes work on the same sample.
    :param str gradient_reduction: `'mean'` (default) or `'sum'`, how gradients are reduced across processes.

    """

    def __init__(
        self,
        backend: str | None = None,
        cleanup: bool = True,
        seed: int | None = None,
        seed_offset: bool = True,
        deterministic: bool = False,
        device_mode: str | None = None,
        inner_world_size: int | None = None,
        gradient_reduction: Literal["mean", "sum"] = "mean",
    ):
        r"""
        Initialize the distributed context manager.
        """
        if inner_world_size is not None and (
            isinstance(inner_world_size, bool)
            or not isinstance(inner_world_size, int)
            or inner_world_size < 1
        ):
            raise ValueError("inner_world_size must be a positive integer or None")
        if gradient_reduction not in ("mean", "sum"):
            raise ValueError("gradient_reduction must be either 'mean' or 'sum'")

        self.backend = backend
        self.cleanup = cleanup
        self.seed = seed
        self.seed_offset = seed_offset
        self.deterministic = deterministic
        self.device_mode = device_mode  # "cpu", "gpu", or None (auto)
        self._requested_inner_world_size = inner_world_size
        self.gradient_reduction = gradient_reduction

        # set in __enter__
        self.created_dist = False
        self.use_dist = False
        self.global_world_size = 1
        self.global_rank = 0
        self.world_size = 1  # alias of global_world_size
        self.rank = 0  # alias of global_rank
        self.local_rank = 0
        self.local_world_size = 1
        self.inner_group = None
        self.inner_rank = 0
        self.inner_world_size = 1
        self.inner_group_ranks = [0]
        self.dp_group = None
        self.dp_rank = 0
        self.dp_world_size = 1
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dist_wrapper_cache: dict[str, Callable[..., Any]] = {}
        self._param_sync_scheduled_tasks: set[int] = set()
        self._param_sync_pending: dict[int, dict[int, torch.nn.Parameter]] = {}
        self._ddp_managed_parameter_ids: set[int] = set()

    def __enter__(self):
        # Detect whether we should initialize a process group
        env_has_dist = ("RANK" in os.environ) and ("WORLD_SIZE" in os.environ)
        should_init_pg = (not dist.is_initialized()) and env_has_dist

        # Count GPUs *visible to this process* (respects CUDA_VISIBLE_DEVICES)
        visible_gpus = torch.cuda.device_count()
        cuda_ok = torch.cuda.is_available() and (visible_gpus > 0)

        # Get number of processes and ranks
        self.local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.rank = int(os.environ.get("RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))

        if should_init_pg:
            backend = self.backend
            if backend is None:
                if self.device_mode == "cpu":
                    backend = "gloo"
                elif self.device_mode == "gpu":
                    if not dist.is_nccl_available():
                        raise RuntimeError(
                            "GPU mode requested but NCCL backend not available"
                        )
                    backend = "nccl"
                else:
                    # Auto mode
                    if (
                        cuda_ok
                        and dist.is_nccl_available()
                        and (self.local_world_size <= visible_gpus)
                    ):
                        backend = "nccl"
                    else:
                        backend = "gloo"

            dist.init_process_group(backend=backend)
            self.created_dist = True

        # Refresh flags from the actual PG (in case we didn't init)
        self.use_dist = dist.is_initialized()
        if self.use_dist:
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
        self.global_world_size = self.world_size
        self.global_rank = self.rank

        # ---- Device selection ----
        if self.device_mode == "cpu":
            # Force CPU mode
            self.device = torch.device("cpu")
        elif self.device_mode == "gpu":
            # Force GPU mode (require CUDA)
            if not cuda_ok:
                raise RuntimeError(
                    "GPU mode requested but CUDA not available or no visible GPUs"
                )
            if visible_gpus == 1:
                # GPU isolation is handled externally - use the only visible GPU
                dev_index = 0
            else:
                # Multiple GPUs visible - map local_rank to device index
                dev_index = self.local_rank % visible_gpus
            self.device = torch.device(f"cuda:{dev_index}")
            torch.cuda.set_device(self.device)
        else:
            # Auto mode
            if cuda_ok:
                # When CUDA_VISIBLE_DEVICES is set externally (e.g., by SLURM/submitit),
                # each process sees only its assigned GPU(s). In this case, if there's
                # only 1 visible GPU per process, just use cuda:0 for all processes.
                # Otherwise, map local_rank onto visible devices.
                if visible_gpus == 1:
                    # GPU isolation is handled externally - use the only visible GPU
                    dev_index = 0
                else:
                    # Multiple GPUs visible - map local_rank to device index
                    dev_index = self.local_rank % visible_gpus

                self.device = torch.device(f"cuda:{dev_index}")
                torch.cuda.set_device(self.device)
            else:
                self.device = torch.device("cpu")

        try:
            self._create_topology()
        except Exception:
            # __exit__ is not called when __enter__ raises.
            if self.created_dist and dist.is_initialized():
                dist.destroy_process_group()
                self.created_dist = False
            raise
        self._post_init_setup()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.cleanup and self.created_dist and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
            dist.destroy_process_group()

    # ----------------------
    # Process groups
    # ----------------------
    def _create_topology(self) -> None:
        """Create the inner groups (same sample) and data-parallel groups (different samples)."""
        world = self.global_world_size
        inner = self._requested_inner_world_size or world
        if world % inner != 0:
            raise ValueError(
                "inner_world_size must divide the global world size, got "
                f"inner_world_size={inner} and global_world_size={world}"
            )

        self.inner_world_size = inner
        self.dp_world_size = world // inner
        self.dp_rank, self.inner_rank = divmod(self.global_rank, inner)

        start = self.dp_rank * inner
        self.inner_group_ranks = list(range(start, start + inner))

        # e.g. world=4, inner=2: inner groups [0, 1], [2, 3] and dp groups [0, 2], [1, 3]
        if self.use_dist:
            self.inner_group = self._new_group(
                [list(range(i, i + inner)) for i in range(0, world, inner)]
            )
            if self.dp_world_size > 1:
                self.dp_group = self._new_group(
                    [list(range(i, world, inner)) for i in range(inner)]
                )

    def _new_group(self, groups: list[list[int]]) -> dist.ProcessGroup:
        """Create all groups (every rank must take part) and return the one of this rank."""
        if len(groups) == 1:
            return dist.group.WORLD
        own_group = None
        for ranks in groups:
            group = dist.new_group(ranks=ranks)
            if self.global_rank in ranks:
                own_group = group
        return own_group

    # ----------------------
    # Post-init knobs
    # ----------------------
    def _post_init_setup(self):
        # Seeding (rank offset for reproducible-but-unique RNG per process)
        if self.seed is not None:
            # Processes working on the same sample must share the same seed
            offset = (
                self.rank if self._requested_inner_world_size is None else self.dp_rank
            )
            s = self.seed + (offset if (self.use_dist and self.seed_offset) else 0)
            torch.manual_seed(s)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)

        # Deterministic cuDNN
        if self.deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True

    # ----------------------
    # Sharding
    # ----------------------
    def local_indices(self, num_items: int) -> list[int]:
        r"""
        Get local indices for this rank within its inner group, based on round robin sharding.

        :param int num_items: total number of items to shard.
        :return: list of indices assigned to this rank.
        """
        indices = [
            i
            for i in range(num_items)
            if (i % self.inner_world_size) == self.inner_rank
        ]

        # Warning for efficiency, but allow empty indices (don't raise error)
        if self.inner_world_size > 1 and len(indices) == 0:
            warnings.warn(
                f"Inner rank {self.inner_rank} has no work items to process "
                f"(num_items={num_items}, inner_world_size={self.inner_world_size}). "
                f"Consider reducing inner_world_size or increasing the workload for better efficiency.",
                UserWarning,
            )

        return indices

    # ----------------------
    # Data parallelism
    # ----------------------
    @property
    def is_global_main(self) -> bool:
        """Whether this process is global rank zero."""
        return self.global_rank == 0

    @property
    def is_inner_main(self) -> bool:
        """Whether this process is rank zero in its inner group."""
        return self.inner_rank == 0

    def distributed_data_sampler(
        self,
        dataset: Dataset,
        shuffle: bool = True,
        seed: int | None = None,
        drop_last: bool = False,
    ) -> DistributedSampler:
        r"""
        Create a sampler giving the same samples within an inner group and different ones across groups.

        Call `sampler.set_epoch(epoch)` before each shuffled epoch.

        :param torch.utils.data.Dataset dataset: dataset to sample from.
        :param bool shuffle: whether to shuffle the samples. Default is `True`.
        :param int | None seed: shuffling seed. If `None` (default), uses the seed of the context.
        :param bool drop_last: drop the last samples instead of repeating some to get an even split. Default is `False`.
        :return: the sampler.
        """
        if seed is None:
            seed = self.seed or 0
        return DistributedSampler(
            dataset,
            num_replicas=self.dp_world_size,
            rank=self.dp_rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )

    def sync_metric(self, metric: Metric) -> Metric:
        r"""Gather per-sample metric scores across data-parallel replicas.

        Scores computed where they may feed a backward pass are left local.
        All ranks must call the metric the same number of times.

        :param deepinv.loss.metric.Metric metric: metric, modified in place.
        :return: the same metric, gathering the scores of all groups.
        """
        metric.register_forward_hook(
            lambda module, args, output: gather_metric_scores(self, output)
        )
        return metric

    def distributed_data_parallel(
        self, module: torch.nn.Module, **kwargs
    ) -> torch.nn.Module:
        r"""
        Wrap a module with PyTorch DDP to train on different samples across inner groups.

        Call :func:`deepinv.distributed.distribute` on the module first. DDP then synchronizes its gradients over all processes. Higher-order gradients are not supported.

        :param torch.nn.Module module: module to wrap.
        :param kwargs: additional arguments for :class:`torch.nn.parallel.DistributedDataParallel`.
        :return: the DDP module, or `module` unchanged if there is a single inner group.
        """
        if not isinstance(module, torch.nn.Module):
            raise TypeError(
                "distributed_data_parallel() expects a torch.nn.Module; "
                "register standalone parameters on a module before wrapping it"
            )
        if "process_group" in kwargs:
            raise TypeError(
                "distributed_data_parallel() selects ctx.dp_group; "
                "do not pass process_group"
            )
        if self.dp_world_size == 1:
            return module
        if self.inner_world_size == 1 and self.gradient_reduction == "sum":
            raise ValueError(
                "gradient_reduction=sum is not supported with pure DDP; "
                "use gradient_reduction=mean"
            )
        if not self.use_dist or self.dp_group is None:
            raise RuntimeError("The data-parallel process group is not initialized")
        if self.device.type == "cuda" and "device_ids" not in kwargs:
            kwargs["device_ids"] = [self.device.index]
            kwargs.setdefault("output_device", self.device.index)
        if any(
            getattr(p, "_deepinv_gradient_reduction", self.gradient_reduction)
            != self.gradient_reduction
            for p in module.parameters()
        ):
            raise ValueError(
                "DDP-managed parameters must use ctx.gradient_reduction; "
                "remove the per-parameter average override or align it with the context"
            )
        # DDP only syncs the initial weights over dp_group.
        for p in module.parameters():
            if p.requires_grad:
                self.broadcast(p.data)
        ddp = DistributedDataParallel(module, process_group=self.dp_group, **kwargs)
        self._ddp_managed_parameter_ids.update(id(p) for p in module.parameters())
        for p in module.parameters():
            if p.requires_grad:
                p.register_hook(_reject_ddp_higher_order_gradient)
        if self.inner_world_size > 1:
            ddp.register_comm_hook(self, _global_gradient_allreduce_hook)
        return ddp

    def is_ddp_managed_parameter(self, parameter: torch.nn.Parameter) -> bool:
        r"""Whether DDP synchronizes the gradient of `parameter`."""
        return id(parameter) in self._ddp_managed_parameter_ids

    # ----------------------
    # Collectives (over the inner group by default)
    # ----------------------
    def _default_group(self, group):
        return self.inner_group if group is None else group

    def _inner_src_to_global(self, src: int, group) -> int:
        """Convert an inner source rank to the global rank expected by PyTorch."""
        if group is not None:
            return src
        if not 0 <= src < self.inner_world_size:
            raise ValueError(
                f"inner source rank must be in [0, {self.inner_world_size}), got {src}"
            )
        return self.inner_group_ranks[src]

    def _collective(
        self, fn: Callable, fn_functional: Callable, x: torch.Tensor, **kwargs
    ) -> torch.Tensor:
        if not self.use_dist:
            return x

        # Training/autograd path: return functional output (no copy-back).
        if x.requires_grad:
            if fn_functional is None:
                raise AttributeError(
                    f"No functional autograd path available for '{fn.__name__}'"
                )
            return fn_functional(x, **kwargs)

        # Inference path: use in-place distributed op for memory efficiency.
        fn(x, **kwargs)
        return x

    def all_reduce(
        self,
        x: torch.Tensor,
        op: dist.ReduceOp = dist.ReduceOp.SUM,
        group=None,
    ) -> torch.Tensor:
        group = self._default_group(group)
        return self._collective(
            dist.all_reduce, dist_nn.all_reduce, x, op=op, group=group
        )

    def broadcast(self, x: torch.Tensor, src: int = 0, group=None) -> torch.Tensor:
        global_src = self._inner_src_to_global(src, group)
        group = self._default_group(group)
        return self._collective(
            dist.broadcast, dist_nn.broadcast, x, src=global_src, group=group
        )

    def all_gather(self, x: torch.Tensor, group=None) -> torch.Tensor:
        r"""
        Gather one tensor per rank and return a stacked tensor of shape
        `(group_size, *x.shape)`.
        """
        if not self.use_dist:
            return x.unsqueeze(0)

        group = self._default_group(group)
        if x.requires_grad:
            try:
                gathered = dist_nn.all_gather(x, group=group)
            except AttributeError as e:
                raise AttributeError(
                    "No functional autograd path available for 'all_gather'"
                ) from e
            if isinstance(gathered, torch.Tensor):
                return gathered
            return torch.stack(list(gathered), dim=0)

        out_list = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
        dist.all_gather(out_list, x, group=group)
        return torch.stack(out_list, dim=0)

    def all_gather_object(self, obj_list: list, obj: Any, group=None):
        if not self.use_dist:
            if len(obj_list) > 0:
                obj_list[0] = obj
            return None
        return dist.all_gather_object(obj_list, obj, group=self._default_group(group))

    def broadcast_object_list(
        self, object_list: list, src: int = 0, device=None, group=None
    ):
        if not self.use_dist:
            return object_list
        global_src = self._inner_src_to_global(src, group)
        kwargs = {"src": global_src, "group": self._default_group(group)}
        if device is not None:
            kwargs["device"] = device
        return dist.broadcast_object_list(object_list, **kwargs)

    def barrier(self, group=None):
        """Synchronize the inner group by default."""
        if self.use_dist:
            return dist.barrier(group=self._default_group(group))
        return None

    def __getattr__(self, name):
        if name in self._dist_wrapper_cache:
            return self._dist_wrapper_cache[name]

        # Fallback to dist for less common APIs (new_group, etc.).
        if hasattr(dist, name):

            def wrapper(*args, **kwargs):
                if self.use_dist:
                    return getattr(dist, name)(*args, **kwargs)
                return None

            self._dist_wrapper_cache[name] = wrapper
            return wrapper
        raise AttributeError(
            f"'{type(self).__name__}' object has no attribute '{name}'"
        )
