.. _denoisers:

Denoisers
=========

The :class:`deepinv.models.Denoiser` base class describe
denoisers that take a noisy image as input and return a denoised image.
They can be used as a building block for plug-and-play restoration, for building unrolled architectures,
for :ref:`artifact removal networks <artifact>`, or as standalone denoisers. All denoisers have a
:func:`forward <deepinv.models.Denoiser.forward>` method that takes a
noisy image and a noise level (which generally corresponds to the standard deviation of the noise)
as input and returns a denoised image:

    >>> import torch
    >>> import deepinv as dinv
    >>> denoiser = dinv.models.DRUNet()
    >>> sigma = 0.1
    >>> image = torch.ones(1, 3, 32, 32) * .5
    >>> noisy_image = image + torch.randn(1, 3, 32, 32) * sigma
    >>> denoised_image = denoiser(noisy_image, sigma)

.. note::

    Some denoisers (e.g., :class:`deepinv.models.DnCNN`) do not use the information about the noise level.
    In this case, the noise level is ignored.

.. _deep-denoisers:

Deep denoisers
~~~~~~~~~~~~~~
We provide the following list of deep denoising architectures,
which are based on CNN, Transformer or hybrid CNN-Transformer modules. Several denoisers accept an optional `dim` keyword at initialization, allowing to build the 2D or 3D variant.
See :ref:`pretrained-weights` for more information on pretrained denoisers.

.. list-table:: Deep denoisers
   :widths: 15 25 15 15 10 10
   :header-rows: 1

   * - Model
     - Type
     - Tensor Size (C, H, W)
     - Pretrained Weights
     - Noise level aware
     - 3D variant
   * - :class:`deepinv.models.AutoEncoder`
     - Fully connected
     - Any
     - No
     - No
     - No
   * - :class:`deepinv.models.UNet`
     - CNN
     - Any C; H,W>8
     - No
     - No
     - Yes
   * - :class:`deepinv.models.DnCNN`
     - CNN
     - Any C, H, W
     - RGB, grayscale
     - No
     - Yes
   * - :class:`deepinv.models.DRUNet`
     - CNN-UNet
     - Any C; H,W>8
     - RGB, grayscale
     - Yes
     - Yes
   * - :class:`deepinv.models.GSDRUNet`
     - CNN-UNet
     - Any C; H,W>8
     - RGB, grayscale
     - Yes
     - No
   * - :class:`deepinv.models.SCUNet`
     - CNN-Transformer
     - Any C, H, W
     - No
     - No
     - No
   * - :class:`deepinv.models.SwinIR`
     - CNN-Transformer
     - Any C, H, W
     - RGB
     - No
     - No
   * - :class:`deepinv.models.DiffUNet`
     - CNN with self-attention
     - Any C; H,W = 64, 128, 256, ...
     - RGB
     - Yes
     - No
   * - :class:`deepinv.models.Restormer`
     - CNN-Transformer
     - Any C, H, W
     - RGB, grayscale, deraining, deblurring
     - No
     - No
   * - :class:`deepinv.models.MPRNet`
     - CNN
     - Any C; H, W divisible by 8
     - RGB (real-noise denoising), deblurring
     - No
     - Yes
   * - :class:`deepinv.models.ICNN`
     - CNN
     - Any C; H, W = 128, 256,...
     - No
     - No
     - Yes
   * - :class:`deepinv.models.NCSNpp`
     - CNN-Transformer
     - Any C, H, W
     - RGB, diffusion
     - Yes
     - No
   * - :class:`deepinv.models.ADMUNet`
     - CNN with self-attention
     - Any C, H, W
     - RGB, diffusion
     - Yes
     - No
   * - :class:`deepinv.models.DScCP`
     - Unrolled
     - Any C, H, W
     - RGB
     - Yes
     - Yes
   * - :class:`deepinv.models.RAM`
     - CNN-UNet
     - C=1, 2, 3; H,W>8
     - C=1, 2, 3
     - Yes
     - No
   * - :class:`deepinv.models.FFDNet`
     - CNN
     - Any C; H,W must be even
     - RGB, grayscale
     - Yes
     - No
   * - :class:`deepinv.models.NECTR`
     - Learned non-local filter (CNN)
     - Any C, H, W
     - No
     - Yes (optional)
     - No
   * - :class:`deepinv.models.NECTRUNet`
     - Learned non-local filter (CNN-UNet)
     - Any C, H, W
     - No
     - Yes (optional)
     - No
.. _non-learned-denoisers:

Classical denoisers
~~~~~~~~~~~~~~~~~~~
All denoisers in this list are non-learned (except for EPLL)
and rely on hand-crafted priors. Some of these denoisers also support 3D data,
underlined in the table below by (D) in the tensor size which accounts for depth dimension.

.. list-table:: Non-Learned Denoisers Overview
   :widths: 30 30 30
   :header-rows: 1

   * - Model
     - Info
     - Tensor Size (C, H, W)
   * - :class:`deepinv.models.BM3D`
     - Patch-based denoiser
     - C=1 or C=3, any H, W.
   * - :class:`deepinv.models.BM4D`
     - Patch-based denoiser
     - Any C, D, H, W.
   * - :class:`deepinv.models.BilateralFilter`
     - Distance and range kernel-based filter
     - Any C, H, W
   * - :class:`deepinv.models.MedianFilter`
     - Non-learned filter
     - Any C, H, W
   * - :class:`deepinv.models.TVDenoiser`
     - :class:`Total variation prior <deepinv.optim.TVPrior>`
     - Any C, (D), H, W
   * - :class:`deepinv.models.TVL1Denoiser`
     - :class:`Total variation L1 prior <deepinv.optim.TVL1Prior>`
     - Any C, (D), H, W
   * - :class:`deepinv.models.TGVDenoiser`
     - Total generalized variation prior
     - Any C, (D), H, W
   * - :class:`deepinv.models.WaveletDenoiser`
     - :class:`Sparsity in orthogonal wavelet domain <deepinv.optim.WaveletPrior>`
     - Any C, (D), H, W
   * - :class:`deepinv.models.WaveletDictDenoiser`
     - Sparsity in overcomplete wavelet domain
     - Any C, (D), H, W
   * - :class:`deepinv.models.EPLLDenoiser`
     - Learned patch-prior
     - C=1 or C=3, any H, W

.. _model-utils:

Model Utilities
~~~~~~~~~~~~~~~

Poisson-Gaussian denoisers
^^^^^^^^^^^^^^^^^^^^^^^^^^
The Gaussian denoisers in the library can be turned into Poisson-Gaussian denoisers using the variance-stabilizing Anscombe transform.
The class :class:`deepinv.models.AnscombeDenoiser` wraps any Gaussian denoiser and applies the Anscombe transform to the input
and the inverse transform to the output of the denoiser, allowing you to use Gaussian denoisers for Poisson-Gaussian noise.
Moreover, some denoisers such as :class:`deepinv.models.RAM` are natively trained for Poisson-Gaussian noise,
and other denoisers such as :class:`deepinv.models.DRUNet` can receive spatial noise levels, allowing them to be used for Poisson-Gaussian noise as well.
See :ref:`sphx_glr_auto_examples_physics_demo_anscombe.py`.

Equivariant denoisers
^^^^^^^^^^^^^^^^^^^^^
Denoisers can be turned into equivariant denoisers by wrapping them with the
:class:`deepinv.models.EquivariantDenoiser` class, which symmetrizes the denoiser
with respect to a transform from our :ref:`available transforms <transform>` such as :class:`deepinv.transform.Rotate`
or :class:`deepinv.transform.Reflect`. You retain full flexibility by passing in the transform of choice.
The denoising can either be averaged over the entire group of transformation (making the denoiser equivariant) or
performed on 1 or n transformations sampled uniformly at random in the group, making the denoiser a Monte-Carlo
estimator of the exact equivariant denoiser.

Complex denoisers
^^^^^^^^^^^^^^^^^
Most denoisers in the library are designed to process real images. However, some problems, e.g., phase retrieval,
require processing complex-valued images. The function :class:`deepinv.models.complex.to_complex_denoiser` can convert any real-valued denoiser into
a complex-valued denoiser. It can be simply called by ``complex_denoiser = to_complex_denoiser(denoiser)``.

Dynamic networks
^^^^^^^^^^^^^^^^
When using time-varying (i.e. dynamic) data of 5D shape (B,C,T,H,W), the reconstruction network must be adapted
using :class:`deepinv.models.TimeAveragingNet`.

To adapt any existing network to take dynamic data as independent time-slices, :class:`deepinv.models.TimeAgnosticNet`
creates a time-agnostic wrapper that flattens the time dimension into the batch dimension.


MMSE denoiser
^^^^^^^^^^^^^^
The :class:`deepinv.models.MMSE` class implements the closed-form MMSE denoiser assuming that the prior distribution is a Dirac-mixture based on a given dataset.
This closed-form denoiser can be used to obtain a performance upper-bound on deep denoisers trained to approximate the MMSE.


.. _model-wrappers:

Wrappers
~~~~~~~~
We provide wrappers to use models from other libraries as DeepInv denoisers.

Model from HuggingFace Diffusers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Any diffusion model from the `HuggingFace Diffusers library <https://huggingface.co/docs/diffusers/index>`_ can be wrapped as a DeepInv denoiser
using the :class:`deepinv.models.DiffusersDenoiserWrapper` class. A model can be instantiated as simply as follows:

    >>> from deepinv.models import DiffusersDenoiserWrapper
    >>> denoiser = DiffusersDenoiserWrapper(mode_id="google/ddpm-ema-celebahq-256")

It can be used as any other DeepInv denoiser ``denoised_image = denoiser(noisy_image, sigma)``. It also supports conditional denoising as long as the underlying model does.
This wrapper allows you to leverage state-of-the-art diffusion models for other inverse problems beyond image generation, in particular for posterior sampling.
See :ref:`this example <sphx_glr_auto_examples_sampling_demo_diffusers.py>` for more details.
