from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F

if torch.__version__ > "1.2.0":
    affine_grid = lambda theta, size: F.affine_grid(theta, size, align_corners=True)
    grid_sample = lambda input, grid, mode="bilinear": F.grid_sample(
        input, grid, align_corners=True, mode=mode
    )
else:
    affine_grid = F.affine_grid
    grid_sample = F.grid_sample


def fan_beam_grid(
    theta: torch.Tensor,
    image_size: int,
    fan_parameters: dict[str, int | float],
    dtype=torch.float,
    device: torch.device | str = "cpu",
):
    scale_factor = 2.0 / (image_size * fan_parameters["pixel_spacing"])
    n_detector_pixels = fan_parameters["n_detector_pixels"]
    source_radius = fan_parameters["source_radius"] * scale_factor
    detector_radius = fan_parameters["detector_radius"] * scale_factor
    detector_spacing = fan_parameters["detector_spacing"] * scale_factor
    detector_length = detector_spacing * (n_detector_pixels - 1)

    R = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]],
        dtype=dtype,
        device=device,
    )
    base_grid = affine_grid(R, torch.Size([1, 1, n_detector_pixels, image_size]))
    x_vals = base_grid[0, 0, :, 0]
    dist_scaling = (
        0.5
        * detector_length
        * (x_vals + source_radius)
        / (source_radius + detector_radius)
    )
    base_grid[:, :, :, 1] *= dist_scaling[None, None, :]
    base_grid = base_grid.reshape(-1, 2)
    rot_matrix = torch.tensor(
        [[theta.cos(), theta.sin()], [-theta.sin(), theta.cos()]],
        dtype=dtype,
        device=device,
    )
    base_grid = base_grid @ rot_matrix.T
    base_grid = base_grid.reshape(1, n_detector_pixels, image_size, 2).transpose(1, 2)
    return base_grid


# constants
SQRT2 = (2 * torch.ones(1)).sqrt()


def fftfreq(n):
    val = 1.0 / n
    results = torch.zeros(n)
    N = (n - 1) // 2 + 1
    p1 = torch.arange(0, N)
    results[:N] = p1
    p2 = torch.arange(-(n // 2), 0)
    results[N:] = p2
    return results * val


def deg2rad(x: int | float | torch.Tensor) -> torch.Tensor:
    return x * 4 * torch.ones(1, device=x.device, dtype=x.dtype).atan() / 180


class AbstractFilter(nn.Module):
    def __init__(self, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.dtype = dtype

    def forward(self, x: torch.Tensor, dim: int = -2) -> torch.Tensor:
        r"""Apply a high-pass filter to input sinogram ``x``.

        :param torch.Tensor x: CT measurements of shape [B,C,N,A] (or [B,C,..,A,N]
        with ``astra`` convention).
        :param int dim: Following the shape convention of the input, ``dim`` specifies
        along which dimension to apply the filter. By default, it assumes the
        [B,C,N,A] convention. (default: -2)
        :return: Filtered input x.
        """
        is_3d = len(x.shape) == 5

        # useful in 3D to store intermediate filtering steps
        out = torch.empty_like(x)

        input_size = x.shape[dim]
        projection_size_padded = max(
            64, int(2 ** (2 * torch.tensor(input_size)).float().log2().ceil())
        )
        pad_width = projection_size_padded - input_size

        f = self._get_fourier_filter(projection_size_padded, device=x.device)
        fourier_filter = self.create_filter(f)
        if dim == 2 or dim == -2:
            fourier_filter = fourier_filter.unsqueeze(-1)

        if is_3d:
            # in 3D the measurements always follow `astra` convention
            B, C, H, A, N = x.shape
            for i in range(H):
                out[:, :, i] = self.filter(x[:, :, i], fourier_filter, pad_width, dim)
        else:
            out[:] = self.filter(x, fourier_filter, pad_width, dim)

        return out.contiguous()

    def filter(
        self,
        x: torch.Tensor,
        fourier_filter: torch.Tensor,
        pad_width: int,
        dim: int = 3,
    ) -> torch.Tensor:
        r"""Filter input ``x`` with ``fourier_filter``.

        :param torch.Tensor x: Sinogram of shape [B,C,N,A] (or [B,C,A,N] with ``astra``
        convention) with N the detector dimension to filter, and A the angular dimension.
        :param torch.Tensor fourier_filter: 1D Fourier filter
        :param int pad_width: Extra padding of the input to speed up computation
        and limit artifacts
        :param int dim: Dimension along which to filter.
        :return: Filtered input x.
        """

        input_size = x.shape[dim]

        if dim == 3 or dim == -1:
            # horizontal padding --> assume that the input is of shape (B,C,A,N)
            padded_tensor = F.pad(x, (0, pad_width, 0, 0))
        elif dim == 2 or dim == -2:
            # vertical padding --> assume that the input is of shape (B,C,N,A)
            padded_tensor = F.pad(x, (0, 0, 0, pad_width))

        projection = torch.fft.rfft(padded_tensor, dim=dim) * fourier_filter

        result = torch.fft.irfft(projection, dim=dim)

        if dim == 2 or dim == -2:
            return result[:, :, :input_size, :]
        elif dim == 3 or dim == -1:
            return result[:, :, :, :input_size]

    def _get_fourier_filter(self, size, device: str | torch.device = "cpu"):
        n = torch.cat(
            [torch.arange(1, size / 2 + 1, 2), torch.arange(size / 2 - 1, 0, -2)]
        )

        f = torch.zeros(size, dtype=self.dtype, device=device)
        f[0] = 0.25
        f[1::2] = -1 / (torch.pi * n) ** 2

        fourier_filter = torch.fft.rfft(f, dim=-1)

        return 2 * fourier_filter

    def create_filter(self, f):
        raise NotImplementedError


class RampFilter(AbstractFilter):
    def __init__(self, **kwargs):
        super(RampFilter, self).__init__(**kwargs)

    def create_filter(self, f):
        return f


class Radon(nn.Module):
    r"""
    Sparse Radon transform operator.


    :param int in_size: the size of the input image (assumed square).
    :param torch.Tensor theta: the angles at which the Radon transform is computed. Default is ``torch.arange(180)``.
    :param bool circle: if ``True``, the input image is assumed to be a circle. Default is ``False``.
    :param bool parallel_computation: if ``True``, all projections are performed in parallel. Requires more memory but is faster on GPUs.
    :param bool fan_beam: If ``True``, use fan beam geometry, if ``False`` use parallel beam
    :param dict fan_parameters: Only used if fan_beam is ``True``. Contains the parameters defining the scanning geometry. The dict should contain the keys:

        - "pixel_spacing" defining the distance between two pixels in the image, default: 0.5 / (in_size)

        - "source_radius" distance between the x-ray source and the rotation axis (middle of the image), default: 57.5

        - "detector_radius" distance between the x-ray detector and the rotation axis (middle of the image), default: 57.5

        - "n_detector_pixels" number of pixels of the detector, default: 258

        - "detector_spacing" distance between two pixels on the detector, default: 0.077

        The default values are adapted from the geometry in :footcite:t:`khalil2023hyperspectral`.
        where pixel spacing, source and detector radius and detector spacing are given in cm.
        Note that a to small value of n_detector_pixels*detector_spacing can lead to severe circular artifacts in any reconstruction.
    :param torch.dtype dtype: the data type of the output. Default is torch.float.
    :param str, torch.device device: the device of the output. Default is torch.device('cpu').
    """

    def __init__(
        self,
        in_size: int,
        theta: torch.Tensor | None = None,
        circle: bool = False,
        parallel_computation: bool = True,
        fan_beam: bool = False,
        fan_parameters: dict[str, int | float] = None,
        dtype: torch.dtype = torch.float,
        device: torch.device | str = torch.device("cpu"),
    ):
        super().__init__()
        self.circle = circle
        theta = theta if theta is not None else torch.arange(180, device=device)
        self.register_buffer("theta", theta, persistent=False)
        self.dtype = dtype
        self.parallel_computation = parallel_computation
        self.fan_beam = fan_beam
        self.fan_parameters = fan_parameters
        if fan_beam:
            if self.fan_parameters is None:
                self.fan_parameters = {}
            if not "pixel_spacing" in self.fan_parameters.keys():
                if in_size is None:  # pragma: no cover
                    raise ValueError(
                        "Either input size or pixel spacing has to be given"
                    )
                self.fan_parameters["pixel_spacing"] = 0.5 / in_size
            if not "source_radius" in self.fan_parameters.keys():
                self.fan_parameters["source_radius"] = 57.5
            if not "detector_radius" in self.fan_parameters.keys():
                self.fan_parameters["detector_radius"] = 57.5
            if not "n_detector_pixels" in self.fan_parameters.keys():
                self.fan_parameters["n_detector_pixels"] = 258
            if not "detector_spacing" in self.fan_parameters.keys():
                self.fan_parameters["detector_spacing"] = 0.077

        all_grids = self._create_grids(self.theta, in_size, circle, device=device)
        if self.parallel_computation:
            self.register_buffer(
                "all_grids",
                torch.cat([all_grids[i] for i in range(len(self.theta))], 2),
                persistent=False,
            )
        else:
            self.register_buffer("all_grids", all_grids, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""

        :param torch.Tensor x: the input image.
        """
        N, C, W, H = x.shape
        if W != H:  # pragma: no cover
            raise ValueError("Input image must be square")

        if not self.circle:
            diagonal = SQRT2 * W
            pad = int((diagonal - W).ceil())
            new_center = (W + pad) // 2
            old_center = W // 2
            pad_before = new_center - old_center
            pad_width = (pad_before, pad - pad_before)
            x = F.pad(x, (pad_width[0], pad_width[1], pad_width[0], pad_width[1]))

        if self.circle:
            yax = (
                2
                * (
                    torch.arange(W, dtype=torch.float, device=x.device)[None, :].expand(
                        W, -1
                    )[None, None, :, :]
                )
                / (W - 1)
                - 1.0
            )
            xax = yax.transpose(-2, -1)
            mask = (xax**2 + yax**2 <= 1).to(torch.float)
            x = x * mask

        N, C, W, _ = x.shape

        if self.parallel_computation:
            rotated_par = grid_sample(
                x, self.all_grids.expand(N, -1, -1, -1).to(x.device)
            )
            out = (
                rotated_par.sum(2).reshape(N, C, len(self.theta), -1).transpose(-2, -1)
            )
        else:
            out = torch.zeros(
                N,
                C,
                self.all_grids[0].shape[-2],
                len(self.theta),
                device=x.device,
                dtype=self.dtype,
            )

            for i in range(len(self.theta)):
                rotated = grid_sample(
                    x, self.all_grids[i].repeat(N, 1, 1, 1).to(x.device)
                )
                out[..., i] = rotated.sum(2)
        return out

    def _create_grids(
        self,
        angles: torch.Tensor,
        grid_size: int,
        circle: bool,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        if not circle:
            grid_size = int((SQRT2 * grid_size).ceil())
        all_grids = []
        for theta in angles:
            theta = deg2rad(theta)
            if self.fan_beam:
                all_grids.append(
                    fan_beam_grid(
                        theta,
                        grid_size,
                        self.fan_parameters,
                        dtype=self.dtype,
                        device=device,
                    )
                )
            else:
                R = torch.tensor(
                    [[[theta.cos(), theta.sin(), 0], [-theta.sin(), theta.cos(), 0]]],
                    dtype=self.dtype,
                    device=device,
                )
                all_grids.append(
                    affine_grid(R, torch.Size([1, 1, grid_size, grid_size]))
                )
        return torch.stack(all_grids)


class IRadon(nn.Module):
    r"""
    Inverse sparse Radon transform operator.


    :param int in_size: the size of the input image  (assumed square).
    :param torch.Tensor theta: the angles at which the Radon transform is computed. Default is torch.arange(180).
    :param bool circle: if True, the input image is assumed to be a circle. Default is False.
    :param use_filter: if True, the ramp filter is applied to the input image. Default is True.
    :param int out_size: the size of the output image. If None, the size is the same as the input image.
    :param bool parallel_computation: if True, all projections are performed in parallel. Requires more memory but is faster on GPUs.
    :param torch.dtype dtype: the data type of the output. Default is torch.float.
    :param str, torch.device device: the device of the output. Default is torch.device('cpu').
    """

    def __init__(
        self,
        in_size: int,
        theta: torch.Tensor | None = None,
        circle: bool = False,
        use_filter: bool = True,
        out_size: int | None = None,
        parallel_computation: bool = True,
        dtype: torch.dtype = torch.float,
        device: str | torch.device = torch.device("cpu"),
    ):
        super().__init__()
        self.circle = circle
        theta = theta if theta is not None else torch.arange(180, device=device)
        self.register_buffer("theta", theta, persistent=False)
        self.out_size = out_size
        self.in_size = in_size
        self.parallel_computation = parallel_computation
        self.dtype = dtype

        ygrid, xgrid = self._create_yxgrid(in_size, circle, device=device)
        self.register_buffer("xgrid", xgrid, persistent=False)
        self.register_buffer("ygrid", ygrid, persistent=False)

        all_grids = self._create_grids(self.theta, in_size, circle, device=device)
        if self.parallel_computation:
            self.register_buffer(
                "all_grids",
                torch.cat([all_grids[i] for i in range(len(self.theta))], 2),
                persistent=False,
            )
        else:
            self.register_buffer("all_grids", all_grids, persistent=False)

        self.filter = RampFilter(dtype=self.dtype) if use_filter else lambda x: x

    def forward(self, x: torch.Tensor, filtering: bool = True) -> torch.Tensor:
        r"""

        :param torch.Tensor x: the input image.
        :param bool filtering: if True, the ramp filter is applied to the input image. Default is True.
        """
        it_size = x.shape[2]
        ch_size = x.shape[1]

        x = self.filter(x) if filtering else x

        if self.parallel_computation:
            reco = grid_sample(x, self.all_grids.repeat(x.shape[0], 1, 1, 1))
            reco = reco.reshape(x.shape[0], ch_size, it_size, len(self.theta), it_size)
            reco = reco.sum(-2)
        else:
            reco = torch.zeros(
                x.shape[0],
                ch_size,
                it_size,
                it_size,
                device=x.device,
                dtype=self.dtype,
            )
            for i_theta in range(len(self.theta)):
                reco += grid_sample(
                    x, self.all_grids[i_theta].repeat(reco.shape[0], 1, 1, 1)
                )

        if not self.circle:
            W = self.in_size
            diagonal = it_size
            pad = int(torch.tensor(diagonal - W, dtype=torch.float).ceil())
            new_center = (W + pad) // 2
            old_center = W // 2
            pad_before = new_center - old_center
            pad_width = (pad_before, pad - pad_before)
            reco = F.pad(
                reco, (-pad_width[0], -pad_width[1], -pad_width[0], -pad_width[1])
            )

        if self.circle:
            reconstruction_circle = (self.xgrid**2 + self.ygrid**2) <= 1
            reconstruction_circle = reconstruction_circle.repeat(
                x.shape[0], ch_size, 1, 1
            )
            reco[~reconstruction_circle] = 0.0

        reco = reco * torch.pi / (2 * len(self.theta))

        if self.out_size is not None:
            pad = (self.out_size - self.in_size) // 2
            reco = F.pad(reco, (pad, pad, pad, pad))

        return reco

    def _create_yxgrid(
        self, in_size: int, circle: bool, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not circle:
            in_size = int((SQRT2 * in_size).ceil())
        unitrange = torch.linspace(-1, 1, in_size, dtype=self.dtype, device=device)
        ygrid, xgrid = torch.meshgrid(unitrange, unitrange, indexing="ij")
        return ygrid, xgrid

    def _XYtoT(self, theta: int | float | torch.Tensor) -> torch.Tensor:
        T = self.xgrid * (deg2rad(theta)).cos() - self.ygrid * (deg2rad(theta)).sin()
        return T

    def _create_grids(
        self,
        angles: torch.Tensor,
        grid_size: int,
        circle: bool,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        if not circle:
            grid_size = int((SQRT2 * grid_size).ceil())
        all_grids = []
        for i_theta in range(len(angles)):
            # tensor division (not Python float) so a single angle yields NaN instead of ZeroDivisionError
            x_val = (
                torch.tensor(i_theta * 2.0, dtype=self.dtype, device=device)
                / (len(angles) - 1)
                - 1.0
            )
            # X.shape = (grid_size, grid_size), a view: torch.cat below copies anyway
            X = x_val.expand(grid_size, grid_size)
            Y = self._XYtoT(angles[i_theta])
            all_grids.append(
                torch.cat((X.unsqueeze(-1), Y.unsqueeze(-1)), dim=-1).unsqueeze(0)
            )
        return torch.stack(all_grids)


# autograd wrapper
class ApplyRadon(torch.autograd.Function):
    r"""
    (Static) Autograd Wrapper for the Radon transform and its adjoint.

    It can be called by ``ApplyRadon.apply(x, radon, iradon, adjoint)`` and with inputs specified as follows:

    :param torch.Tensor x: Input tensor, i.e., the input image if ``adjoint==False`` and the measurement tensor if ``adjoint==True``.
    :param Radon radon: Radon object used.
    :param IRadon iradon: Inverse Radon object used for the adjoint.
    :param bool adjoint: if ``True`` the ``ApplyRadon.apply(x, radon, iradon, adjoint)`` refers to the adjoint of the Radon transform, otherwise to the forward.
    """

    @staticmethod
    def forward(
        x,
        radon,
        iradon,
        adjoint,
    ):
        if adjoint:
            # IRadon is not exactly the adjoint but a rescaled version of it...
            return iradon(x, filtering=False) / torch.pi * (2 * len(iradon.theta))
        else:
            return radon(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.radon = inputs[1]
        ctx.iradon = inputs[2]
        ctx.adjoint = inputs[3]

    @staticmethod
    def backward(ctx, grad_output):
        return (
            ApplyRadon.apply(grad_output, ctx.radon, ctx.iradon, not ctx.adjoint),
            None,
            None,
            None,
        )
