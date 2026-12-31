from __future__ import annotations
import warnings
from pathlib import Path

import torch
from torch.nn import Module

from deepinv.optim.prior import PnP
from deepinv.optim.data_fidelity import L2
from deepinv.models import DnCNN, Denoiser
from deepinv.models.utils import get_weights_url, load_state_dict_from_url
from deepinv.optim import BaseOptim
from deepinv.optim.optim_iterators import HQSIteration


class MoDL(BaseOptim):
    """MoDL unfolded network.

    The model is a simple unrolled network using half-quadratic splitting
    where the prox is replaced by a trainable denoising prior.

    This was proposed for MRI reconstruction in :footcite:t:`aggarwal2018modl`.

    :param Denoiser, torch.nn.Module denoiser: backbone denoiser model. If ``None``, uses :class:`deepinv.models.DnCNN`
    :param int num_iter: number of unfolded layers ("cascades"), defaults to 3.
    :param bool apply_denoiser_first: if ``True`` (default), the denoiser is applied before the data consistency step in each cascade, as in the original MoDL paper. If ``False``, the data consistency step is applied first.
    :param str, pathlib.Path, None pretrained: Set ``"m4raw_t2_multicoil_r4"`` for four-coil M4Raw T2 brain MRI.
        This requires the default denoiser, three cascades and denoiser-first order.
        See :ref:`sphx_glr_auto_examples_models_demo_modl_m4raw.py` for calibration and scaling.
        For a local state dictionary, match the architecture and cascade order used in training.
        Loaded models start in evaluation mode. Defaults to random initialization.

    """

    def __init__(
        self,
        denoiser: Denoiser | Module = None,
        num_iter: int = 3,
        apply_denoiser_first: bool = None,
        pretrained: str | Path | None = None,
    ):
        if pretrained is not None and not isinstance(pretrained, (str, Path)):
            raise TypeError(
                "pretrained must be None, 'm4raw_t2_multicoil_r4' or a checkpoint path."
            )
        named = pretrained == "m4raw_t2_multicoil_r4"
        if named and (
            denoiser is not None
            or num_iter != 3
            or (apply_denoiser_first is not None and not apply_denoiser_first)
        ):
            raise ValueError(
                "M4Raw requires the default denoiser, three cascades and denoiser-first order."
            )
        if apply_denoiser_first is None:  # pragma: no cover
            apply_denoiser_first = True
            warnings.warn(
                "MoDL now applies the denoiser before the data consistency term, as in the original work. "
                "To get the behavior from previous deepinv versions, set apply_denoiser_first=False."
            )

        # Select the data fidelity term
        data_fidelity = L2()

        # If the prior dict value is initialized with a table of length max_iter, then a distinct model is trained for each
        # iteration. For fixed trained model prior across iterations, initialize with a single model.
        denoiser = (
            denoiser
            if denoiser is not None
            else DnCNN(
                in_channels=2,  # real + imaginary parts
                out_channels=2,
                pretrained=None,
                depth=7,
            )
        )
        prior = PnP(denoiser=denoiser)

        # Unrolled optimization algorithm parameters
        lambda_reg = [1.0] * num_iter  # initialization of the regularization parameter
        stepsize = [1.0] * num_iter  # initialization of the step sizes.
        sigma_denoiser = [0.01] * num_iter  # initialization of the denoiser parameters
        params_algo = (
            {  # wrap all the restoration parameters in a 'params_algo' dictionary
                "stepsize": stepsize,
                "g_param": sigma_denoiser,
                "lambda_reg": lambda_reg,
            }
        )

        trainable_params = [
            "lambda_reg",
            "stepsize",
            "g_param",
        ]  # define which parameters from 'params_algo' are trainable

        # Define the unfolded trainable model.
        super(MoDL, self).__init__(
            HQSIteration(g_first=apply_denoiser_first),
            max_iter=num_iter,
            trainable_params=trainable_params,
            data_fidelity=data_fidelity,
            prior=prior,
            params_algo=params_algo,
            unfold=True,
        )

        if pretrained is None:
            return

        if named:
            filename = "modl_m4raw_t2_multicoil_r4-3a0070ed0e9e.pth"
            state = load_state_dict_from_url(
                get_weights_url("modl", filename),
                file_name=filename,
                check_hash=True,
                weights_only=True,
                map_location="cpu",
            )
        else:
            path = Path(pretrained)
            if not path.is_file():
                raise FileNotFoundError(
                    f"Expected 'm4raw_t2_multicoil_r4' or a checkpoint file, got {pretrained!r}."
                )
            state = torch.load(path, map_location="cpu", weights_only=True)

        self.load_state_dict(state, strict=True)
        self.eval()
