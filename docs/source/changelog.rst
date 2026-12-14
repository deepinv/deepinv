Change Log
=================
This change log is for the `main` branch. It contains changes for each release, with the pull-request link and author of each change.


Current
-------

New Features
^^^^^^^^^^^^
- Add ultrasound imaging physics :class:`deepinv.physics.UltrasoundWithZea` for any ultrasound transmit scheme, using `zea <https://zea.readthedocs.io/>`_ beamforming pipeline as adjoint (:gh:`1187` by `Tristan Stevens`_)
- Add time-of-flight measurements to :class:`deepinv.physics.PET` in 2D and 3D (:gh:`1359` by `Maxime Toussaint`_ and `Thibaut Modrzyk`_)
- Add :class:`deepinv.physics.AngularSpectrumPropagation` physics for a broader class of wave propagation and inherit :class:`deepinv.physics.FresnelPropagation` for simulating wave propagation in the Fresnel domain (:gh:`1418` by `Sebastian Eberle`_).
- Add Bayer phases, multispectral filter arrays and custom tiles of band indices to :class:`deepinv.physics.Demosaicing` (:gh:`1495` by `Vicky De Ridder`_)
- Add ``mask_first`` to :class:`deepinv.physics.TiledSpaceVaryingBlur` to select source- or output-weighted convolutions, preserving output weighting as the default (:gh:`1499` by `Minh Hai Nguyen`_).
- Add Noise2Void, a self-supervised denoising loss (:gh:`1275` by `Vicky De Ridder`_)
- Add :class:`deepinv.sampling.DDRMDataFidelity` and :class:`deepinv.sampling.DiffPIRDataFidelity` noisy data-fidelity terms, accept the DiffPIR noise parameter :math:`\zeta` as a float ``variance`` in :class:`deepinv.sampling.AncestralSolver`, and refactor :class:`deepinv.sampling.DDRM` and :class:`deepinv.sampling.DiffPIR` on top of :class:`deepinv.sampling.PosteriorDiffusion` and the SDE solvers, with a new example ``demo_diffusion_samplers.py`` that replaces the DPS, DiffPIR and DDRM examples (:gh:`1479` by `Minh Hai Nguyen`_)
- Add the ``sigma_t`` argument to :class:`deepinv.sampling.VariancePreservingDiffusion` and :class:`deepinv.sampling.VarianceExplodingDiffusion` for a custom noise level, and accept an SDE instance as the ``schedule`` of :class:`deepinv.sampling.DPS`, :class:`deepinv.sampling.DiffPIR` and :class:`deepinv.sampling.DDRM` (:gh:`1479` by `Minh Hai Nguyen`_)
- Add :class:`deepinv.models.BM4D` for volumetric image denoising (:gh:`1203` by `Kaibo Tang`_)
- Add the `norm` parameter to :class:`deepinv.models.DnCNN` for optional batch or instance normalization (:gh:`1346` by `Alex Chudasama`_).
- Add :func:`deepinv.optim.linear.lsmr`, the LSMR iterative solver for least-squares problems (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Add dtype attribute to :class:`deepinv.utils.TensorList` (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Add stagnation tolerance to all linear solvers, default via precision-type (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Add :class:`deepinv.utils.TensorList` support to :func:`deepinv.optim.linear.conjugate_gradient` and :func:`deepinv.optim.linear.lsqr` (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Add :func:`deepinv.physics.scattering.linear_array_sensors` for plane-wave ultrasound with :class:`deepinv.physics.Scattering`, and a new example ``demo_ultrasound_invivo_FWI.py`` on full waveform inversion of in-vivo ultrasound data (by `Julian Tachella`_)

Changed
^^^^^^^
- Reorganize the landing page, and advertise research works using DeepInverse (:gh:`1412` by `Thibaut Modrzyk`_)
- (Breaking) Deprecate the ``etab`` argument of :class:`deepinv.sampling.DDRM` and the ``lambda_`` argument of :class:`deepinv.sampling.DiffPIR`, both replaced by ``weight``, (:gh:`1479` by `Minh Hai Nguyen`_)
- (Breaking) Deprecate the ``sigmas`` argument of :class:`deepinv.sampling.DDRM`, which is now ignored: use ``num_steps`` instead (``num_steps=n`` matches ``sigmas=numpy.linspace(1, 0, n)`` with the default ``schedule`` and ``solver``), or a solver instance for custom time steps (:gh:`1479` by `Minh Hai Nguyen`_)
- (Breaking) :class:`deepinv.sampling.DiffPIR` and :class:`deepinv.sampling.DDRM` now start from the distribution of the SDE at the first time step: the ``x_init`` argument of their ``forward`` is the noisy initial state of the diffusion, no longer an initial image in :math:`[0, 1]` (:gh:`1479` by `Minh Hai Nguyen`_)
- (Breaking) The arguments of :class:`deepinv.sampling.DDRM` after ``sigmas``, and the ``device`` argument of :class:`deepinv.sampling.DiffPIR`, must now be passed by keyword. The attributes ``DDRM.sigmas``, ``DDRM.etab``, ``DiffPIR.lambda_`` and ``DiffPIR.seq`` are removed, and ``DiffPIR.data_fidelity`` is now a :class:`deepinv.sampling.DiffPIRDataFidelity` wrapping the given data-fidelity term (:gh:`1479` by `Minh Hai Nguyen`_)
- (Breaking) :class:`deepinv.models.MoDL` now applies the denoiser before the data consistency step, as done in the original work. Set ``apply_denoiser_first=False`` to get the behavior from previous deepinv versions (:gh:`1530` by `Vicky De Ridder`_)
- Deprecate the ``model`` argument of :class:`deepinv.sampling.DiffPIR`, replaced by ``denoiser``, and passing ``seed`` as the third positional argument of the ``forward`` of :class:`deepinv.sampling.DDRM` and :class:`deepinv.sampling.DiffPIR`, use ``seed=`` instead (:gh:`1479` by `Samuel Hurault`_)
- Test-time padding of :class:`deepinv.models.Restormer` and :class:`deepinv.models.PromptIR` now use reflection, :func:`deepinv.models.utils.test_pad` now accepts a ``padding_mode`` argument (:gh:`1481` by `Vicky De Ridder`_)
- Update Python version to 3.11 (:gh:`1187` by `Andrew Wang`_)
- Unify the residual-based convergence criterion across linear solvers (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Make :func:`deepinv.optim.linear.lsqr` condition limit and the :func:`deepinv.optim.linear.conjugate_gradient` numerical-stability constant ``eps`` precision-dependent rather than fixed (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Reduce redundant operator applications and temporary allocations in :func:`deepinv.optim.linear.least_squares`, :func:`deepinv.optim.linear.lsqr` and :func:`deepinv.optim.linear.bicgstab` (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- :class:`deepinv.physics.Scattering` computes the Green operator to the receivers only once when all transmitters share the same receivers, reducing its memory by the number of transmitters (by `Julian Tachella`_)

Fixed
^^^^^
- Fixed computation of XY / YZ / XZ size ratios in :func:`deepinv.utils.plot_ortho3D` (:gh:`1492` by `Florian Sarron`_)
- Fix the posterior mean and variance of :class:`deepinv.sampling.DiffusionSampler`, :class:`deepinv.sampling.ULA` and :class:`deepinv.sampling.SKRock`, which counted the initial state of the chain (e.g. :math:`A^{\top} y`) as a sample, also when a burn-in period is set (:gh:`1479` by `Minh Hai Nguyen`_)
- Fix :class:`deepinv.sampling.HeunSolver` on a step that ends at :math:`t = 0`, which returned NaN with :class:`deepinv.sampling.VariancePreservingDiffusion`: as in EDM, the correction is skipped on this step (:gh:`1479` by `Minh Hai Nguyen`_)
- Fix the ``seed`` argument of :class:`deepinv.sampling.PosteriorDiffusion` (and :class:`deepinv.sampling.DPS`), which was ignored when the solver has no random number generator: the global random state of PyTorch is now seeded instead (:gh:`1479` by `Samuel Hurault`_)
- Fix :class:`deepinv.sampling.PosteriorDiffusion`, :class:`deepinv.sampling.DPS`, :class:`deepinv.sampling.DDRM` and :class:`deepinv.sampling.DiffPIR` on Apple MPS devices, which do not support ``torch.float64``: computations now fall back to ``torch.float32`` on MPS, also after ``.to("mps")`` (:gh:`1479` by `Samuel Hurault`_)
- Fixed the prior parameter ``g_param`` not being passed to the thresholding parameter ``ths`` of :meth:`deepinv.optim.WaveletPrior.prox` and :meth:`deepinv.optim.L1Prior.prox`, so learned thresholds in unfolded algorithms are now actually used (:gh:`1498` by `Vicky De Ridder`_)
- Fixed trainable unfolded parameters sharing storage when initialized as ``[t] * max_iter``, so each iteration now gets an independent ``torch.nn.Parameter`` (:gh:`1498` by `Vicky De Ridder`_)
- Fix the pinhole of :class:`deepinv.physics.generator.ConfocalBlurGenerator3D`, now sampled on the pixel grid with the right radius (:gh:`1501` by `Florian Sarron`_)
- Fix the differentiability of :class:`deepinv.physics.generator.DiffractionBlurGenerator3D` and :class:`deepinv.physics.generator.ConfocalBlurGenerator3D` (:gh:`1501` by `Florian Sarron`_)
- Compute per-sample statistics in :class:`deepinv.loss.metric.Metric` when ``norm_inputs="standardize"``, instead of statistics over the whole batch (:gh:`1317` by `digvijaysing`_)
- Fix :func:`deepinv.optim.linear.least_squares` silently ignoring the regularization ``gamma`` and prior ``z`` for square operators (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Fix ``tol`` getting set to 0 when ``b=0`` in :func:`deepinv.optim.linear.bicgstab` (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Fix zero-initialisation in :func:`deepinv.optim.linear.lsqr` when ``x0`` is a scalar (:gh:`1277` by `Maurice Steinberg`_ and `Sebastian Neumayer`_)
- Fix :class:`deepinv.physics.Scattering` with square linear solvers (e.g. ``solver="BiCGStab"``), which failed with an unexpected ``min_iter`` argument (by `Julian Tachella`_)
- Fix NaN values in the Green kernel of :class:`deepinv.physics.Scattering` when a frequency of the FFT grid coincides with the background wavenumber (by `Julian Tachella`_)


v0.4.3
------
New Features
^^^^^^^^^^^^
- Add :func:`deepinv.utils.load_raw` to load a camera raw file as a Pytorch tensor along with a metadata dictionary containing ISP hyper-parameters (:gh:`1361` by `Raphael Achddou`_)
- Add physics :class:`deepinv.physics.UltrasoundPlaneWave` for ultrasound plane-wave imaging, which can simulate and reconstruct raw RF data. (:gh:`1338` by `Adrien Besson`_)
- Add pretrained SwinIR weights for 2x super-resolution (:gh:`1304` by `Vicky De Ridder`_)
- Add :class:`deepinv.sampling.PiGDMDataFidelity`, :class:`deepinv.sampling.MomentMatchingDataFidelity`, :class:`deepinv.sampling.ALDDataFidelity`, :class:`deepinv.sampling.ScoreSDEDataFidelity` and :class:`deepinv.sampling.ILVRDataFidelity` noisy data-fidelity terms for diffusion posterior sampling, with a new example ``demo_noisy_data_fidelity.py`` (:gh:`1279` by `Samuel Hurault`_)
- Publish the docs in ``llms.txt`` format using the `sphinx-llm <https://github.com/NVIDIA/sphinx-llm>`_ extension (:gh:`1362` by `Julian Tachella`_)
- Add distributed backward propagation and training for samples too large to fit on a single device (:gh:`1088` by `Benoît Malézieux`_)
- Add :func:`deepinv.physics.TomographyWithAstra.from_astra_geometry` to build the operator directly from pre-created ``astra`` geometries (:gh:`1102` by `Margaret Duff`_)
- Add downloadable pretrained weights to :class:`deepinv.models.FFDNet` (:gh:`1357` by `Vicky De Ridder`_)
- Add :func:`deepinv.utils.plot` to disable image rescaling with ``rescale_mode=None``. (:gh:`1339` by `Delphine Doutsas`_)
- Add :class:`deepinv.datasets.CalgarySliceDataset` for raw MRI data from Calgary-Campinas dataset(:gh:`1374` by `Andrew Wang`_)
- Add :class:`deepinv.models.DIRECTModel` pretrained models for MRI (Joint IC-Net, Recurrent VarNet, vSHARP, XPDNet etc.) (:gh:`1374` by `Andrew Wang`_)
- Add :func:`deepinv.utils.load_ismrmrd_raw` to load data with ``ismrmrd`` library (:gh:`1374` by `Andrew Wang`_)
- Add :class:`deepinv.physics.NonCartesianMRI` non-Cartesian MRI physics with ``mri-nufft`` (:gh:`1381` by `Andrew Wang`_)
- Add :class:`deepinv.datasets.DeteCTDataset` dataset for real CT sinograms (:gh:`1378` by `Andrew Wang`_)
- Add :class:`deepinv.datasets.Set5HR`, :class:`deepinv.datasets.BSD100HR`, :class:`deepinv.datasets.McMaster` and :class:`deepinv.datasets.Kodak24` datasets (:gh:`1382` by `Vicky De Ridder`_)
- Add ptychography acquisition geometries :class:`deepinv.physics.PtychographyGeometry`, :class:`deepinv.physics.FarFieldPtychographyGeometry` and :class:`deepinv.physics.NearFieldPtychographyGeometry`, allowing to convert physical scan positions to pixel shifts (:gh:`1379` by `Shantanu Kodgirwar`_)
- Add :class:`deepinv.models.WienerDeconvolution` for closed-form Wiener deconvolution (:gh:`1315` by `Ashish Verma`_)
- Add :class:`deepinv.optim.RDP` prior (:gh:`1322` by `Thibaut Modrzyk`_)
- Add :class:`deepinv.optim.BSREM` algorithm for emission tomography and new PET demos (:gh:`1322` by `Thibaut Modrzyk`_)
- Add blind Richardson-Lucy algorithm :class:`deepinv.optim.BlindRL` for blind deconvolution along with a demo (:gh:`988` by `Thibaut Modrzyk`_)
- Add colorblind palette and marker cyclers to :func:`deepinv.utils.plotting.config_matplotlib` (:gh:`1420` by `Thibaut Modrzyk`_)
- Add :class:`deepinv.optim.SmoothedTVPrior` prior (:gh:`1326` by `Kushagra Shukla`_)
- Add :class:`deepinv.models.MPRNet` restoration model, with pretrained weights for real-world denoising and deblurring (:gh:`1450` by `Vicky De Ridder`_)
- Add :class:`deepinv.sampling.AncestralSolver`, :class:`deepinv.sampling.DDPMSolver` and :class:`deepinv.sampling.DDIMSolver`, generalizing the DDPM and DDIM samplers to the SDE framework of :class:`deepinv.sampling.DiffusionSDE` and :class:`deepinv.sampling.PosteriorDiffusion` (:gh:`1445` by `Minh Hai Nguyen`_)
- Add ``index_params_into_batch`` option to :class:`deepinv.transform.Transform` to index transforms params into batch element, rather than transforming every image with every param. Useful for applying per-image transforms in a batch (:gh:`1355` by `Andrew Wang`_)
- Add ``mask_first`` option to :class:`deepinv.physics.SpaceVaryingBlur` and :func:`deepinv.physics.functional.product_convolution2d` (:gh:`1347` by `Julian Tachella`_)
- Add :func:`deepinv.utils.phantoms.generate_nema_iec_phantom` and :class:`deepinv.utils.phantoms.NEMAIECPhantomDataset` (:gh:`1237` by `Smriti Pradhan`_ and `Thibaut Modrzyk`_)

Changed
^^^^^^^
- :class:`deepinv.physics.Ptychography` takes``geometry`` (:gh:`1379` by `Shantanu Kodgirwar`_)
- Return segmentation labels from :func:`deepinv.utils.phantoms.generate_pet_phantom` (:gh:`1359` by `Thibaut Modrzyk`_)
- (Breaking) change :meth:`deepinv.physics.LinearPhysics.adjointness_test` to compute a (more interpretable) relative error with respect to the operator norm (:gh:`1328` by `Julian Tachella`_)
- Remove dependency on timm for SwinIR and SCUNet (:gh:`1304` by `Vicky De Ridder`_)
- Center the titles above each figure in :func:`deepinv.utils.plot_ortho3D` (:gh:`1322` by `Thibaut Modrzyk`_)
- Make the implementation of :class:`deepinv.transform.Shift` parallel with respect to the number of transforms (:gh:`1408` by `Jérémy Scanvic`_)
- (Breaking) :class:`deepinv.sampling.DPS` now uses :class:`deepinv.sampling.DDPMSolver` by default, which matches the original implementation. The previous Euler solver is available with ``solver="euler"``, and ``solver`` also accepts ``"ddpm"``, ``"ddim"`` or a solver instance (:gh:`1445` by `Minh Hai Nguyen`_)
- Deprecate ``max_iter`` argument in :class:`deepinv.models.DEAL` in favor of ``outer_iter`` and ``inner_iter`` (:gh:`1443` by `Paul Bernard`_)
- Fix :class:`deepinv.loss.TVLoss` to support 3D volumes, which previously ignored the last spatial dimension and were wrongly normalized (:gh:`1446` by `Vicky De Ridder`_)
- (Breaking) All transforms must have named param arguments of ``_transform()`` in order for the transform to be invertible (:gh:`1355` by `Andrew Wang`_)
- :meth:`deepinv.transform.Transform.inverse` with ``batchwise=False`` raises an error when a param doesn't have length ``n_trans`` instead of silently dropping it (:gh:`1355` by `Andrew Wang`_)
- Revert the scaling of diffusion sampling iterates back to [-1, 1] range. Also ensure inputs to physics are scaled back to [0,1] (:gh:`1413` by `Minh Hai Nguyen`_)
- Add :class:`deepinv.transform.RotateViaShear` transform class and deprecate the functional :func:`deepinv.transform.rotate_via_shear` API (:gh:`1436` by `Jonathan Varela`_)

Fixed
^^^^^
- Apply random transforms consistently to paired ground truths and measurements in :class:`deepinv.datasets.ImageFolder` and :class:`deepinv.datasets.HDF5Dataset` (:gh:`1054` by `Rusheel Sharma`_)
- Fix :func:`deepinv.physics.PtychographyLinearOperator.A_adjoint` corrected to consider the conjugate of the probe (:gh:`1353` by `Shantanu Kodgirwar`_)
- Fix description of channels in documentation of :class:`deepinv.datasets.NBUDataset` and provide link for more information on the dataset (:gh:`1348` by `Delphine Doutsas`_)
- Fix inversion in :class:`deepinv.transform.Homography` transforms (:gh:`1395` by `Jérémy Scanvic`_)
- Fix global optim step size increased by failed backtracking in :class:`deepinv.optim.FixedPoint` (:gh:`1314` by `Thibaut Modrzyk`_)
- Fix incorrect shapes (H, W, D) to match deepinv's convention (D, H, W) in :class:`deepinv.datasets.BrainWebPET` and :class:`deepinv.physics.PET` (:gh:`1322` by `Thibaut Modrzyk`_)
- ``clamp_output=False`` would not work in :class:`deepinv.models.DEAL` (:gh:`1443` by `Paul Bernard`_)
- Fix :class:`deepinv.transform.Homography` inverse ignoring ``batchwise=False``, which gave ``n_trans**2`` images in ``symmetrize`` when ``n_trans>1`` (:gh:`1355` by `Andrew Wang`_)
- Fix chained transforms silently giving wrong results in ``symmetrize`` when a sub-transform's params don't have length ``n_trans``, e.g. ``Shift(n_trans=2) * (Rotate(n_trans=3) | Reflect(n_trans=3))``, which now raises an error (:gh:`1355` by `Andrew Wang`_)
- Fix the ``mask_first=False`` pretrained :class:`deepinv.models.KernelIdentificationNetwork` (:gh:`1347` by `Julian Tachella`_)
- Raise informative error when filter is not set in :class:`deepinv.physics.Blur` and :class:`deepinv.physics.BlurFFT` (:gh:`1337` by `Romain Vo`_)
- Plotting functions no longer modify the matplotlib configuration (:gh:`1429` by `Kushagra Shukla`_)



v0.4.2
------
New Features
^^^^^^^^^^^^
- Add :class:`deepinv.loss.metric.RecoveryCoefficient` Recovery Coefficient (RC) metric to evaluate reconstructed activity relative to ground truth within a mask, with dtype-aware numerical stability and a dedicated loss transformation for training (:gh:`1228` by `Kushagra Shukla`_)
- Add 2D and 3D :class:`deepinv.physics.PET` (:gh:`1099` by `Julian Tachella`_)
- Add support for multi-channel (chromatic) diffraction PSFs in :class:`deepinv.physics.generator.DiffractionBlurGenerator` with physically consistent wavelength scaling of the pupil cut-off frequency and Zernike coefficients.  (:gh:`1242` by `Pierre Weiss`_ and `Florian Sarron`_)
- Add caching to demo/archive downloads (:gh:`1234` by `Julian Tachella`_)
- Add :func:`deepinv.utils.load_tiff` to load images/ volumes from TIFF files (:gh:`1249` by `Andrew Wang`_)
- Add :func:`deepinv.utils.plot_napari` to interactively view 2D images/3D vols with napari (:gh:`1249` by `Andrew Wang`_)
- Add support for :func:`Liu-Jia padding <deepinv.physics.functional.liu_jia_pad>` (:gh:`934` by `Jérémy Scanvic`_)
- Add support for TV-L1 priors :class:`deepinv.optim.TVL1Prior` (:gh:`1236` by `Sarra Amiri`_)
- Add support for mixed-precision (float16 and bfloat16) to the trainer (:gh:`1208` by `Vicky De Ridder`_)
- Add :class:`deepinv.optim.OSEM` algorithm for tomographic reconstruction and update PET demos to showcase OSEM (:gh:`1255` by `Thibaut Modrzyk`_)
- Add utilities for subsetted tomography physics :func:`deepinv.physics.split_physics` and :func:`deepinv.physics.split_measurements` (:gh:`1255` by `Thibaut Modrzyk`_)
- Add :class:`deepinv.loss.metric.NRMSE` metric (:gh:`1255` by `Thibaut Modrzyk`_)
- Add espirit_crop parameter to control ESPIRiT multicoil MRI map estimation (:gh:`1263` by `Andrew Wang`_)
- Add :class:`deepinv.loss.metric.BRISQUE` and :class:`deepinv.loss.metric.NIMA` no-reference image quality metrics (:gh:`1310` by `Julian Tachella`_)
- Add :class:`deepinv.datasets.BrainWebPET` (:gh:`1286` by `Thibaut Modrzyk`_)
- Add ``use_dict_output`` option to every dataset class, returning a dict ``{"x", "y", "params"}`` instead of a tuple; propagate support to all deepinv internals (:gh:`1244` by `Romain Vo`_)

Changed
^^^^^^^
- (Breaking) Drop support for deprecated parameters `num_channels` in :class:`deepinv.physics.generator.PSFGenerator`, :class:`deepinv.physics.generator.GaussianBlurGenerator`, :class:`deepinv.physics.generator.MotionBlurGenerator`, :class:`deepinv.physics.generator.DiffractionBlurGenerator`, :class:`deepinv.physics.generator.DiffractionBlurGenerator3D` (:gh:`1242` by `Pierre Weiss`_ and `Florian Sarron`_)
- Extend :func:`DST-I <deepinv.physics.functional.dst1>` to make it n-dimensional and add an option to have it compute the regular DST-I instead of the non-standard sign-flipped orthogonal variant (:gh:`934` by `Jérémy Scanvic`_)
- Extend: :class:`deepinv.optim.MLEM` now supports :class:`deepinv.physics.PET` (:gh:`1255` by `Thibaut Modrzyk`_)
- (Breaking) Make :class:`deepinv.optim.TVPrior()` compute an explicit choice of subgradient instead of using autodiff. (:gh:`1271` by `Thibaut Modrzyk`_)
- Extend: :class:`deepinv.models.DEAL` now accepts two new arguments: `inner_iter` and `outer_iter`. (:gh:`1335` by `Paul Bernard`_)

Fixed
^^^^^
- Deprecate the `theta` attribute from :class:`deepinv.physics.Tomography` (:gh:`1262` by `Matthieu Terris`_)
- Remove redundant parameters `unitary` and `compute_inverse` from :class:`deepinv.physics.RandomPhaseRetrieval` (:gh:`1220` by `Zhiyuan Hu`_)
- Add :class:`deepinv.utils.DownloadError` to avoid CI errors when downloading demos/datasets (:gh:`1234` by `Julian Tachella`_)
- Remove unconditional dtype conversion to `torch.cfloat` in :func:`deepinv.optim.phase_retrieval.spectral_methods` (:gh:`1216` by `Zhiyuan Hu`_)
- Let quickstart run as default on Apple MPS, and all BM3D and DPIR to be used on MPS (:gh:`1263` by `Andrew Wang`_)
- Fix physics and rng devices incorrectly compared in noise and physics and add better device equal checking (:gh:`1263` by `Andrew Wang`_)
- Deprecate `deepinv.models.WaveletDenoiser.thresold_2D` and `deepinv.models.WaveletDenoiser.thresold_func` in favor of :func:`deepinv.models.WaveletDenoiser.threshold_2D` and :func:`deepinv.models.WaveletDenoiser.threshold_func` (:gh:`1266` by `Paul Bernard`_)
- Fix kwargs applications in parent constructor calls in the constructors of :class:`deepinv.sampling.EDMDiffusionSDE`, :class:`deepinv.sampling.SongDiffusionSDE` and :class:`deepinv.sampling.VariancePreservingDiffusion` (:gh:`1278` by `Jérémy Scanvic`_)
- Fix :func:`deepinv.transform.rotate_via_shear` for angles outside :math:`[0, 2pi)` (:gh:`1236` by `Sarra Amiri`_)
- Fix inversion in :class:`deepinv.transform.Reflect` (:gh:`1236` by `Sarra Amiri`_)
- (Breaking) Have `x_shift` represent horizontal shifts and `y_shift` vertical shifts in :class:`deepinv.transform.Shift` (:gh:`1236` by `Sarra Amiri`_)
- Force trainer non_blocking_transfers=False on MPS and CPU (:gh:`1311` by `Andrew Wang`_)
- Fix :class:`deepinv.physics.PET` incorrect device attribution of attenuation and background on update and incorrect handling of batched attenuation  (:gh:`1331` by `Thibaut Modrzyk`_)




v0.4.1
------
New Features
^^^^^^^^^^^^
- Add :class:`deepinv.models.DEAL` model (:gh:`1107` by `Hossein Alimohammadi`_)
- Add install guidelines for different platforms (`pixi`, `conda`, `pip`, `uv`) in docs (:gh:`1108` by `Julian Tachella`_)
- Add :class:`deepinv.optim.SIRT` algorithm for tomographic reconstruction (:gh:`985` by `Thibaut Modrzyk`_)
- Add :class:`deepinv.optim.MLEM` algorithm for Poisson inverse problems (:gh:`1051` by `Thibaut Modrzyk`_)
- Add the equivariant splitting loss :class:`deepinv.loss.EquivariantSplittingLoss` with equivariant reconstructors :class:`deepinv.models.EquivariantReconstructor` and virtual physics :class:`deepinv.physics.VirtualLinearPhysics` (:gh:`881` by `Jérémy Scanvic`_)
- Add `DEEPINV_CACHE_DIR` environment variable to set the cache directory for datasets and pretrained weights (:gh:`1105` by `Minh Hai Nguyen`_)
- Add :class:`deepinv.models.SRResNet` (the generator of SRGAN) for single image super-resolution. (:gh:`1164` by `Vicky De Ridder`_)
- NIQE weight fitting on custom datasets, using :class:`deepinv.loss.metric.NIQE.create_weights` (:gh:`911` by `Vicky De Ridder`_)
- Add :class:`deepinv.loss.metric.GMSD`, the Gradient Magnitude Similarity Deviation metric (:gh:`1171` by `Vicky De Ridder`_)
- Add :class:`deepinv.models.FFDNet` for non-blind Gaussian denoising (:gh:`1174` by `Vicky De Ridder`_)
- Extend :func:`deepinv.physics.functional.gaussian_blur` to 1D and 3D. Add :class:`deepinv.physics.generator.GaussianBlurGenerator` (:gh:`1152` by `Romain Vo`_)
- Add a fast re-implementation of BM3D for :class:`deepinv.models.BM3D` (:gh:`1195` by `Kaibo Tang`_)

Changed
^^^^^^^
- Refactor CI to use `pixi` for compatibility with mixed conda/pip environments (:gh:`1108` by `Julian Tachella`_)
- Add support for arbitrary learning-free reconstructors in the trainer (:gh:`881` by `Jérémy Scanvic`_)
- Make available every mask used at evaluation for splitting models :class:`deepinv.loss.SplittingLoss.SplittingModel` when ``eval_n_samples > 1`` (:gh:`881` by `Jérémy Scanvic`_)
- Deprecate `Loss.name` in favor of the class name as done in the trainer (:gh:`881` by `Jérémy Scanvic`_)
- Update references for single pixel demo (:gh:`1151` by `Laura C. Diaz-Delgado`_)
- Add changelog section to the contributing guidelines (:gh:`1153` by `Thibaut Modrzyk`_)
- Unify patching / tiling and unpatching / un-tiling logic in physics and utils, with support for padding and non-overlapping patches. Add :func:`deepinv.utils.image_to_patches` and :func:`deepinv.utils.patches_to_image` utility functions, and refactor physics to use them instead of `unfold` (:gh:`1104` by `Minh Hai Nguyen`_)
- New :class:`deepinv.loss.metric.NIQE` implementation, this drops PyIQA requirement, values given by NIQE vary between implementations (:gh:`911` by `Vicky De Ridder`_)
- (Breaking) Drop support for deprecated parameters replaced by `img_size` and `output_size` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of `deepinv.utils.metric` in favor of `deepinv.loss.metric` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of parameter `pinv` in :class:`deepinv.models.ArtifactRemoval` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of `deepinv.train` in favor of :class:`deepinv.Trainer` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of the deprecated parameter `eval_n_samples` in :meth:`deepinv.loss.SplittingLoss.adapt_model` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of the deprecated parameter `fast` in :class:`deepinv.physics.CompressedSensing` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of `deepinv.Trainer.log_metrics_wandb` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of parameter and attribute `freq_plot` in :class:`deepinv.Trainer` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of deprecated value `"old_sequency"` for parameter `ordering` in :class:`deepinv.physics.SinglePixelCamera` (:gh:`1210` by `Minh Hai Nguyen`_)
- (Breaking) Drop support of parameter `sigma` in :class:`deepinv.loss.R2RLoss` in favor of `noise_model` (:gh:`1210` by `Minh Hai Nguyen`_)

Fixed
^^^^^
- Add warning when options `reduce="mean"` and `reduce="none"` are used in :class:`deepinv.physics.StackedLinearPhysics`. Remove `reduction` argument from :class:`deepinv.distributed.framework.DistributedStackedLinearPhysics` (:gh:`1071` by `Romain Vo`_)
- Correct the value of ``Transform.n_trans`` in composed transformations (:gh:`881` by `Jérémy Scanvic`_)
- Add support for computing the evaluation loss for splitting losses like :class:`deepinv.loss.SplittingLoss` in the trainer (:gh:`881` by `Jérémy Scanvic`_)
- Add a deprecation warning in :func:`deepinv.utils.plot_inset` in favor of :func:`deepinv.utils.plot` with `plot_inset=True` (:gh:`1148` by `Paul Bernard`_).
- Fix dimensions mismatch in :class:`deepinv.physics.TomographyWithAstra` with 3D phantoms (:gh:`1137` by `Baptiste Legouix`_)
- Add warning and error handling for negative inputs in BlurFFT and Poisson noise (:gh:`1155` by `Thibaut Modrzyk`_)
- Fix a bug in the custom backward of the least-squares solvers for non-leaf tensors (:gh:`1146` by `Minh Hai Nguyen`_)
- Fix :class:`deepinv.sampling.DPS` instantiation and refactor to use new SDE interface (:gh:`1127` by `Minh Hai Nguyen`_)
- Fix a bug that caused :class:`deepinv.models.BM3D` to silently break for multi-channel images when the number of channels is not 3 (:gh:`1192` by `Kaibo Tang`_)
- Fix option "mode" for the wavelet transform, which was not correctly propagated; add this option in :class:`deepinv.models.WaveletDictDenoiser` (:gh:`1162` by `Irène Waldspurger`_)



v0.4.0
------
New Features
^^^^^^^^^^^^
- Add :class:`deepinv.models.WaveletNoiseEstimator` and :class:`deepinv.models.PatchCovarianceNoiseEstimator` for noise level estimation (:gh:`1015` by `Matthieu Terris`_)
- Add :class:`deepinv.physics.Scattering` physics for non-linear inverse scattering problems (:gh:`1020` by `Julian Tachella`_)
- Add :meth:`deepinv.physics.Physics.compute_norm` local operator norm computation for non-linear physics (:gh:`1020` by `Julian Tachella`_)
- Add :class:`deepinv.models.BilateralFilter` model (:gh:`997` by `Thomas Boulanger`_)
- Add distributed computing framework with :class:`deepinv.distributed.DistributedContext`, :class:`deepinv.distributed.framework.DistributedStackedPhysics`, :class:`deepinv.distributed.framework.DistributedProcessing`, :class:`deepinv.distributed.framework.DistributedDataFidelity` and :func:`deepinv.distributed.distribute` factory function. Supports multi-GPU/multi-process execution with physics-based and spatial tiling distribution strategies (:gh:`790`` by `Benoît Malézieux`_)
- Add :class:`deepinv.loss.metric.CosineSimilarity` to the metrics (:gh:`944` by `Avithal Lautman`_)
- New option to initialize 3D networks (DRUNet, DnCNN, DScCP) from pretrained 2D weights (:gh:`958` by `Romain Vo`_)
- Add option to pass a noise level map to DRUNet and RAM (:gh:`1056` by `Thomas Boulanger`_)
- Add :class:`deepinv.physics.TiledSpaceVaryingBlur` physics and :class:`deepinv.physics.generator.TiledBlurGenerator` (:gh:`1033` by `Minh Hai Nguyen`_ and `Paul Escande`_)

Changed
^^^^^^^
- (Breaking) Make :class:`deepinv.physics.BlurFFT` compute a true convolution (now) instead of cross-correlation (before). It is now equivalent to :class:`deepinv.physics.Blur` with `padding="circular"` (:gh:`825` by `Minh Hai Nguyen`_). For even kernel sizes, the output is now shifted by one pixel to the top-left compared to before.
- Refactor folder structure of least-squares solvers (:gh:`1011` by `Julian Tachella`_)
- Removed `eps` parameter from :func:`deepinv.optim.linear.conjugate_gradient` (:gh:`1011` by `Julian Tachella`_)
- :class:`deepinv.loss.metric.LPIPS` uses `torchmetrics` instead of `pyiqa`. (:gh:`1041` by `Andrew Wang`_)
- Remove `pyiqa` optional dep (:gh:`1041` by `Andrew Wang`_)
- Deprecated `verbose_individual_losses` parameter in :class:`deepinv.Trainer`. Individual losses are now always added to logs when multiple losses are present (:gh:`928` by `Tiberiu Sabau`_)
- Deprecate historical attributes in HDF5Dataset (:gh:`764` by `Jérémy Scanvic`_)

Fixed
^^^^^
- Implement/extend functional for 2D/3D convolution with spatial and FFT (:func:`deepinv.physics.functional.conv3d` and  :func:`deepinv.physics.functional.conv_transpose3d`), support all padding modes with equivalent outputs (:gh:`825` by `Minh Hai Nguyen`_)
- Fix ZeroPrior :class:`deepinv.optim.ZeroPrior` (:gh:`1001` by `Victor Sechaud`_)
- Fix single-disperser CASSI adjointness (:gh:`1029` by `Andrew Wang`_)
- Add :class:`deepinv.physics.ComposedPhysics`, :class:`deepinv.physics.ComposedLinearPhysics` to online documentation (:gh:`1000` by `Romain Vo`_)
- Have test ground truths returned in HDF5Dataset when present (:gh:`764` by `Jérémy Scanvic`_)
- Dispose of invalid physics parameters in HDF5Dataset loading (:gh:`764` by `Jérémy Scanvic`_)
- :func:`deepinv.utils.plot_ortho3D` doesn't perform sqrt on images (:gh:`1068` by `Andrew Wang`_)
- Deprecate `self.device` in :class:`deepinv.physics.LinearPhysics` and remove it from internal logic. Define it as a property until removed. (:gh:`989` by `Romain Vo`_)
- Sample a unique factor per batch in :class:`deepinv.physics.generator.DownsamplingGenerator` (:gh:`1085` by `Romain Vo`_)
- Add device argument to :class:`deepinv.physics.generator.GeneratorMixture` to fix mismatch with generator's device and extend test suite in `test_generators.py` (:gh:`1093` by `Romain Vo`_)


v0.3.7
------
New Features
^^^^^^^^^^^^
- Add :class:`deepinv.physics.LaplaceNoise` model (:gh:`921` by `Brayan Monroy`_)
- New way to create optimization models. Standard optimization algorithms (and their unfolded versions) can be created using their class name directly instead of using the `optim_builder` (or `unfolded_builder`) function. (:gh:`592` by `Samuel Hurault`_)
- New ``vmin`` and ``vmax`` arguments in :func:`deepinv.utils.plot` to set custom clipping bounds when using ``rescale_mode='clip'`` (:gh:`967` by `Thibaut Modrzyk`_)
- Added :func:`deepinv.utils.dirac_comb` and :func:`deepinv.utils.dirac_comb_like` (:gh:`946` by `Julian Tachella`_)
- Added `testmon <https://www.testmon.org/>`_ and conditional run of sphinx-gallery examples to CI to speed up tests (:gh:`966` by `Julian Tachella`_)
- Add :class:`kernel estimation network <deepinv.models.KernelIdentificationNetwork>` for blind deconvolution (:gh:`971` by `Julian Tachella`_)
- Add blind inverse problems section to reconstruction user guide (:gh:`971` by `Julian Tachella`_)
- Add :class:`deepinv.loss.metric.BlurStrength` and :class:`deepinv.loss.metric.SharpnessIndex` no-reference metrics for blind deblurring (:gh:`971` by `Julian Tachella`_)

Changed
^^^^^^^
- Faster :class:`deepinv.models.RAM` implementation by avoiding certain redundant computations (:gh:`946` by `Julian Tachella`_)
- (Breaking) Change :class:`deepinv.physics.TomographyWithAstra` physics interface to better match the interface of the PyTorch-based `Tomography` physics (:gh:`747` by `Alexander Skorikov`_)
- Add support for Poisson2Sparse (:gh:`677` by `Jérémy Scanvic`_)
- (Breaking) `Tomography` physics uses the true adjoint by default. `Tomography` and `TomographyWithAstra` implement the pseudo-inverse as the solution of a least-squares problem, with the option to use `fbp`. (:gh:`930` by `Romain Vo`_)
- :class:`deepinv.models.UNet` now accepts a new (optional) argument `channels_per_scale` to control the number of feature maps at each stage. It now also supports arbitrary number of scales and bias-free batchnorm is supported for 3D variant; also clean-up code (:gh:`976` by `Vicky De Ridder`_)
- Add a check in `deepinv.datasets.FMD` to avoid unnecessary downloads (:gh:`962` by `Jérémy Scanvic`_)
- Trainer checkpoint loading verbose (:gh:`982` by `Andrew Wang`_)

Fixed
^^^^^
- Fixed :class:`deepinv.sampling.DPS` initialization when measurements have different size than image (:gh:`946` by `Julian Tachella`_)
- Fixed :class:`deepinv.physics.Ptychography` `A_dagger` initialization bug (:gh:`946` by `Julian Tachella`_)
- Reduce CI cache size by using `uv` caching (:gh:`943` by `Minh Hai Nguyen`_)
- `generate_dataset` received a general refactor, now supports PIL image datasets and doesn't break when validation dataset returns `TensorList` (:gh:`948` by `Vicky De Ridder`_)
- test_physics.test_tomography correctly implements the pseudo-inverse test (:gh: `930` by `Romain Vo`_)
- :class:`deepinv.physics.Tomography` now correctly handles multi-channel data (:gh:`960` by `Julian Tachella`_)



v0.3.6
------
New Features
^^^^^^^^^^^^
- Add dataset for patch sampling from (large) nD images without loading entire images into memory (:gh:`806` by `Vicky De Ridder`_)
- Add support for 3D CNNs (:gh:`869` by `Vicky De Ridder`_)
- Add support for complex dtypes in :class:`deepinv.models.WaveletDenoiser`, :class:`deepinv.models.WaveletDictDenoiser` and :class:`deepinv.optim.WaveletPrior` (:gh:`738` by `Chaithya G R`_)
- dinv.io functions for loading DICOM, NIFTI, COS, GEOTIFF etc. (:gh:`768` by `Andrew Wang`_)
- Add `Open in Colab` button to examples (:gh:`907` by `Minh Hai Nguyen`_)
- Better diffraction blur generator with higher Zernike orders, rotation and apodization (:gh:`826` by `Minh Hai Nguyen`_)
- Rotation transform via shear operations :func:`deepinv.transform.rotate.rotate_via_shear` for reduced interpolation artifacts (:gh:`826` by `Minh Hai Nguyen`_)
- Zernike polynomials interface :class:`deepinv.physics.generator.Zernike` for any (n, m) order (:gh:`826` by `Minh Hai Nguyen`_)
- Integration with HuggingFace Diffusers library to use pretrained diffusion models as denoisers and for posterior sampling (:gh:`893` by `Minh Hai Nguyen`_)


Changed
^^^^^^^
- load_np_url now returns tensors, load_url helper function moved to io (:gh:`768` by `Andrew Wang`_)
- utils/signal.py renamed to signals.py to avoid stdlib conflict (:gh:`768` by `Andrew Wang`_)
- utils.get_data_home now creates folder if not exist (:gh:`768` by `Andrew Wang`_)
- Update attention computation to use :func:`torch.nn.functional.scaled_dot_product_attention` (:gh:`883` by `Minh Hai Nguyen`_)

Fixed
^^^^^
- (Breaking) Make the image saving logic in `Trainer` more conventional (:gh:`904` by `Jérémy Scanvic`_)
- Blur physics objects now put new filters to physics device regardless of input filter device (:gh:`844` by `Vicky De Ridder`_)
- Set14HR dataset now downloads from a different source (and has slightly different folderstructure), since old link broke. (:gh:`845` by `Vicky De Ridder`_)
- LsdirHR dataset now downloads from a different source (since old link broke) and correctly contains the specific folder images, instead of everything in root (:gh:`866` by `Vicky De Ridder`_)
- Fix typo in docstring of ItohFidelity and SpatialUnwrapping demo (:gh:`860` by `Brayan Monroy`_)
- Fix unhandled import error in CBSD68 if datasets is not installed (:gh:`868` by `Johannes Hertrich`_)
- Add support for complex signals in PSNR (:gh:`738` by `Jérémy Scanvic`_)
- Add a warning in SwinIR when upsampling parameters are inconsistent (:gh:`909` by `Jérémy Scanvic`_)
- Fix formula error in Zernike polynomials, extend to higher order (:gh:`826` by `Minh Hai Nguyen`_)
- Fix scaling of measurement and samples in posterior sampling with diffusion SDEs (:gh:`893` by `Minh Hai Nguyen`_)



v0.3.5
------
New Features
^^^^^^^^^^^^
- Add statistics for SAR imaging + fix variance of :class:`deepinv.physics.GammaNoise` in doc (:gh:`740` by `Louise Friot Giroux`_)
- Add imshow kwargs to plot (:gh:`791` by `Andrew Wang`_)
- Add :class:`deepinv.physics.RicianNoise` model (:gh:`805` by `Vicky De Ridder`_)
- Add manual physics to reduced resolution loss (:gh:`808` by `Andrew Wang`_)
- Multi-coil MRI coil-map estimation acceleration via CuPy (:gh:`781` by `Andrew Wang`_)
- Add SpatialUnwrapping forward model and ItohFidelity data fidelity (:gh:`723` by `Brayan Monroy`_)

Changed
^^^^^^^
- (Breaking) Make :class:`deepinv.datasets.HDF5Dataset` similar to :class:`deepinv.Trainer` in the unsupervised setting by using NaNs for ground truths instead of a copy of the measurements (:gh:`761` by `Jérémy Scanvic`_)
- Add ``squared`` parameter to ``LinearPhysics.compute_norm()`` and ``compute_sqnorm()`` method (:gh:`832` by `Jérémy Scanvic`_)
- Allow self-supervised eval by removing the model.eval() from Trainer.train() (:gh:`777` by `Julian Tachella`_)
- Make tqdm progress bar auto-resize (:gh:`835` by `Andrew Wang`_)
- (Breaking) Normalize the Tomography operator with proper spectral norm computation. Set the default normalization behavior to ``True`` for both CT operators (:gh:`715` by `Romain Vo`_)

Fixed
^^^^^
- Use the learning-free model for learning-free metrics in :class:`deepinv.Trainer` (:gh:`788` by `Jérémy Scanvic`_)
- Fix device :func:`deepinv.utils.dirac_like` and ``deepinv.physics.blur.bilinear_filter``, ``deepinv.physics.blur.bicubic_filter`` and ``deepinv.physics.blur.gaussian_blur`` filters (:gh:`785` by `Julian Tachella`_)
- Fix device :func:`deepinv.utils.dirac_like` and :func:`deepinv.physics.functional.bilinear_filter`, :func:`deepinv.physics.functional.bicubic_filter` and :func:`deepinv.physics.functional.gaussian_blur` filters (:gh:`785` by `Julian Tachella`_)
- Fix positivity + batching gamma least squares solvers (:gh:`785` by `Julian Tachella`_ and `Minh Hai Nguyen`_)
- Fix and test :class:`deepinv.models.RAM` scaling issues (:gh:`785` by `Julian Tachella`_)
- Reduced CI python version tests (:gh:`746` by `Matthieu Terris`_)
- Fix scaling issue in :class:`deepinv.sampling.DiffusionSDE` (:gh:`772` by `Minh Hai Nguyen`_)
- All splitting losses fixed to work with changing image sizes and with multicoil MRI (:gh:`778` by `Andrew Wang`_)
- :class:`deepinv.Trainer` treats batch of nans as no ground truth (:gh:`793` by `Andrew Wang`_)
- Save training loss history (:gh:`777` by `Julian Tachella`_)
- Fix docstring formatting in BDSDS500 dataset (:gh:`816` by `Brayan Monroy`_)
- Remove unnecessary tensor cloning from DDRM and DPS (:gh:`834` by `Vicky De Ridder`_)
- Change deprecated `torch.norm` calls to `torch.linalg.vector_norm` (:gh:`840` by `Minh Hai Nguyen`_)


v0.3.4
------
New Features
^^^^^^^^^^^^
- Quickstart tutorials + clean examples (:gh:`622` by `Andrew Wang`_)
- Dataset base class + :class:`deepinv.datasets.ImageFolder` and :class:`deepinv.datasets.TensorDataset` classes (:gh:`622` by `Andrew Wang`_)
- Added GitHub action checking import time (:gh:`680` by `Julian Tachella`_)
- Client model for server-side inference for using models in the cloud (:gh:`691` by `Andrew Wang`_)
- Reduced resolution self-supervised loss (:gh:`735` by `Andrew Wang`_)
- Add :func:`deepinv.utils.disable_tex` to disable LaTeX (:gh:`726` by `Andrew Wang`_)
- Add BSDS500 dataset (:gh:`749` by `Johannes Hertrich`_ and `Sebastian Neumayer`_)
- O(1) memory backprop for linear solver and example (:gh:`739` by `Minh Hai Nguyen`_)

Changed
^^^^^^^
- Move mixins to utils and reduce number of cross-submodule top-level imports (:gh:`680` by `Andrew Wang`_)
- :class:`deepinv.datasets.PatchDataset` returns tensors and not tuples (:gh:`622` by `Andrew Wang`_)

Fixed
^^^^^
- Fixed natsorted issue (:gh:`680` by `Julian Tachella`_)
- Fix full-reference metrics used with measurement-only dataset (:gh:`622` by `Andrew Wang`_)
- Batching :class:`deepinv.physics.generator.DownsamplingGenerator` in the case of multiple filters (:gh:`690` by `Matthieu Terris`_)
- NaN motion blur generator (:gh:`685` by `Matthieu Terris`_)
- Fix the condition for break in compute_norm (:gh:`699` by `Quentin Barthélemy`_)
- Python 3.9 backward compatibility and zip_strict (:gh:`707` by `Andrew Wang`_)
- Fix numerical instability of :func:`deepinv.optim.linear.bicgstab` solver (:gh:`739` by `Minh Hai Nguyen`_)


v0.3.3
------
New Features
^^^^^^^^^^^^

- Automatic A_adjoint, U_adjoint and V computation for user-defined physics (:gh:`658` by `Julian Tachella`_)
- Add :class:`deepinv.models.RAM` model (:gh:`524` by `Matthieu Terris`_)
- FastMRI better raw data loading: load targets from different folder for test sets, load mask from test set, prewhitening, normalisation (:gh:`608` by `Andrew Wang`_)
- SKM-TEA raw MRI dataset (:gh:`608` by `Andrew Wang`_)
- New downsampling physics that matches MATLAB bicubic imresize (:gh:`608` by `Andrew Wang`_)

Changed
^^^^^^^
- Rename the normalizing function `deepinv.utils.rescale_img` to :func:`deepinv.utils.normalize_signal` (:gh:`641` by `Jérémy Scanvic`_)
- Changed default linear solver from `CG` to :func:`deepinv.optim.linear.lsqr` (:gh:`658` by `Julian Tachella`_)
- Added positive clipping by default and gain minimum in :class:`deepinv.physics.PoissonGaussianNoise` (:gh:`658` by `Julian Tachella`_).

Fixed
^^^^^

- Fix downsampling generator batching (:gh:`608` by `Andrew Wang`_)
- Fix memory leak in :mod:`deepinv.physics.Tomography` when using autograd (:gh:`651` by `Minh Hai Nguyen`_)
- Fix the circular padded :class:`deepinv.models.UNet` (:gh:`653` by `Victor Sechaud`_)
- Clamp constant signals in :func:`deepinv.utils.normalize_signal` to ensure they are normalized (:gh:`641` by `Jérémy Scanvic`_)
- Fix ZeroNoise default missing in :class:`deepinv.physics.ZeroNoise` (:gh:`658` by `Julian Tachella`_)



v0.3.2
------
New Features
^^^^^^^^^^^^
- Add support for astra-toolbox CT operators (parallel, fan, cone) with :class:`deepinv.physics.TomographyWithAstra` (:gh:`474` by `Romain Vo`_)
- Add :meth:`deepinv.physics.Physics.clone` (:gh:`534` by `Jérémy Scanvic`_)

Changed
^^^^^^^
- Make autograd use the base linear operator for :func:`deepinv.physics.adjoint_function` (:gh:`519` by `Jérémy Scanvic`_)
- Parallelize the test suite making it 15% faster (:gh:`522` by `Jérémy Scanvic`_)
- Adjust backward paths for tomography (:gh:`535` by `Johannes Hertrich`_)
- Update python version to 3.10+ (:gh:`605` by `Minh Hai Nguyen`_)
- Update the library dependencies, issue template, codecov report on linux only (:gh:`654` by `Minh Hai Nguyen`_)

Fixed
^^^^^
- Fix the total loss reported by the trainer (:gh:`515` by `Jérémy Scanvic`_)
- Fix the gradient norm reported by the trainer (:gh:`520` by `Jérémy Scanvic`_)
- Fix that the max_pixel option in PSNR and SSIM and add analgous min_pixel option (:gh:`535` by `Johannes Hertrich`_)
- Fix some issues related to denoisers: ICNN grad not working inside torch.no_grad(), batch of image and batch of sigma for some denoisers (DiffUNet, BM3D, TV, Wavemet), EPLL error when batch size > 1 (:gh:`530` by `Minh Hai Nguyen`_)
- Batching WaveletPrior and fix iwt (:gh:`530` by `Minh Hai Nguyen`_)
- Fix on unreliable/inconsistent automatic choosing GPU with most free VRAM (:gh:`570` by Fedor Goncharov)



v0.3.1
----------------

New Features
^^^^^^^^^^^^

- Added :class:`deepinv.physics.SaltPepperNoise` for impulse noise (:gh:`472` by `Thomas Moreau`_).
- Add measurement augmentation VORTEX loss (:gh:`410` by `Andrew Wang`_)
- Add non-geometric data augmentations (noise, phase errors) (:gh:`410` by `Andrew Wang`_)
- Make :class:`deepinv.physics.generator.PhysicsGenerator.average` use batches (:gh:`488` by `Jérémy Scanvic`_)
- MRI losses subclass, weighted-SSDU, Robust-SSDU loss functions + more mask generators (:gh:`416` by `Keying Guo`_ and `Andrew Wang`_)
- Multi-coil MRI estimates sens maps with sigpy ESPIRiT, MRISliceTransform better loads raw data by estimating coil maps and generating masks (:gh:`416` by `Andrew Wang`_)
- Add HaarPSI metric + metric standardization (:gh:`416` by `Andrew Wang`_)
- Add ENSURE loss (:gh:`454` by `Andrew Wang`_)

Changed
^^^^^^^
- Added cake_cutting, zig_zag and xy orderings in :class:`deepinv.physics.SinglePixelCamera` physics (:gh:`475` by `Brayan Monroy`_).

Fixed
^^^^^
- Fix images not showing in sphinx examples (:gh:`478` by `Matthieu Terris`_)
- Fix plot_inset not showing (:gh:`455` by `Andrew Wang`_)
- Fix latex rendering in :func:`deepinv.utils.plotting.config_matplotlib`  (:gh:`452` by `Romain Vo`_)
- Get rid of unnecessary file system writes in :func:`deepinv.utils.get_freer_gpu` (:gh:`468` by `Jérémy Scanvic`_)
- Fixed sequency ordering in :class:`deepinv.physics.SinglePixelCamera` (:gh:`475` by `Brayan Monroy`_)
- Change array operations from numpy to PyTorch in :class:`deepinv.physics.SinglePixelCamera` (:gh:`483` by `Jérémy Scanvic`_)
- Get rid of commented out code (:gh:`485` by `Jérémy Scanvic`_)
- Changed :class:`deepinv.physics.SinglePixelCamera` parameters in demos (:gh:`493` by `Brayan Monroy`_)
- Improved code coverage by mocking datasets (:gh:`490` by `Jérémy Scanvic`_)
- Fix MRI mask generator update img_size on-the-fly not updating n_lines (:gh:`416` by `Andrew Wang`_)
- Upgrade deprecated typing.T types in the code base (:gh:`501` by `Jérémy Scanvic`_)

v0.3
----------------

New Features
^^^^^^^^^^^^
- Added early-stopping callback for :class:`deepinv.Trainer` and best model saving (:gh:`437` by `Julian Tachella`_ and `Andrew Wang`_)
- Add various generators for the physics module (downsampling, variable masks for inpainting, PoissonGaussian generators etc) (:gh:`384` by `Matthieu Terris`_)
- Add minres least squared solver (:gh:`425` by `Sebastian Neumayer`_ and `Johannes Hertrich`_)
- New least squared solvers (BiCGStab & LSQR) (:gh:`393` by `Julian Tachella`_)
- Typehints are used automatically in the documentation (:gh:`379` by `Julian Tachella`_)
- Add Ptychography operator in physics.phase_retrieval (:gh:`351` by `Victor Sechaud`_)
- Multispectral: NBU satellite image dataset, ERGAS+SAM metrics, PanNet, generalised pansharpening and decolorize (:gh:`371` by `Julian Tachella`_ and `Andrew Wang`_)
- StackedPhysics: class definition, loss and data-fidelity (:gh:`371` by `Julian Tachella`_ and `Andrew Wang`_)
- Added HyperSpectral Unmixing operator (:gh:`353` by Dongdong Chen and `Andrew Wang`_)
- Add CASSI operator (:gh:`377` by `Andrew Wang`_)

- Add validation dataset to data generator (:gh:`363` by `Andrew Wang`_)
- Add Rescale and ToComplex torchvision-style transforms (:gh:`363` by `Andrew Wang`_)
- Add SimpleFastMRISliceDataset, simplify FastMRISliceDataset, add FastMRI tests (:gh:`363` by `Andrew Wang`_)
- FastMRI now compatible with MRI and MultiCoilMRI physics (:gh:`363` by `Andrew Wang`_)
- Add VarNet/E2E-VarNet model and generalise ArtifactRemoval (:gh:`363` by `Andrew Wang`_)
- :class:`deepinv.Trainer` now can log train progress per batch or per epoch (:gh:`388` by `Andrew Wang`_)
- CMRxRecon dataset and generalised dataset metadata caching (:gh:`385` by `Andrew Wang`_)
- Online training with noisy physics now can repeat the same noise each epoch (:gh:`414` by `Andrew Wang`_)
- :class:`deepinv.Trainer` test can return unaggregated metrics (:gh:`420` by `Andrew Wang`_)
- MoDL model (:gh:`435` by `Andrew Wang`_)
- Add conversion to Hounsfield Units (HUs) for LIDC IDRI (:gh:`459` by `Jérémy Scanvic`_)
- Add ComposedLinearPhysics (via __mul__ method) (:gh:`462` by `Minh Hai Nguyen`_ and `Julian Tachella`_ )
- Register physics-dependent parameters to module buffers (:gh:`462` by `Minh Hai Nguyen`_)
- Add example on optimizing physics parameters (:gh:`462` by `Minh Hai Nguyen`_)
- Add `device` property to :class:`deepinv.utils.TensorList` (:gh:`462` by `Minh Hai Nguyen`_)
- Add test physics device transfer and differentiablity (:gh:`462` by `Minh Hai Nguyen`_)

Fixed
^^^^^
- Fixed MRI noise bug in kernel of mask (:gh:`384` by `Matthieu Terris`_)
- Support for multi-physics / multi-dataset during training fixed (:gh:`384` by `Matthieu Terris`_)
- Fixed device bug (:gh:`415` by Dongdong Chen)
- Fixed hyperlinks throughout docs (:gh:`379` by `Julian Tachella`_)
- Missing sigma normalization in L2Denoiser (:gh:`371` by `Julian Tachella`_ and `Andrew Wang`_)
- :class:`deepinv.Trainer` discards checkpoint after loading (:gh:`385` by `Andrew Wang`_)
- Fix offline training with noise generator not updating noise params (:gh:`414` by `Andrew Wang`_)
- Fix wrong reference link in auto examples (:gh:`432` by `Minh Hai Nguyen`_)
- Fix paths in LidcIdriSliceDataset (:gh:`446` by `Jérémy Scanvic`_)
- Fix device inconsistency in test_physics, physics classes and noise models (:gh:`462` by `Minh Hai Nguyen`_)
- Fix Ptychography can not handle multi-channels input (:gh:`494` by `Minh Hai Nguyen`_)
- Fix argument name (img_size, in_shape, ...) inconsistency  (:gh:`494` by `Minh Hai Nguyen`_)

Changed
^^^^^^^
- Add bibtex references (:gh:`575` by `Samuel Hurault`_)
- Set sphinx warnings as errors (:gh:`379` by `Julian Tachella`_)
- Added single backquotes default to code mode in docs (:gh:`379` by `Julian Tachella`_)
- Changed the __add__ method for stack method for stacking physics (:gh:`371` by `Julian Tachella`_ and `Andrew Wang`_)
- Changed the R2R loss to handle multiple noise distributions (:gh:`380` by `Brayan Monroy`_)
- :func:`deepinv.Trainer.get_samples_online` using physics generator now updates physics params via both :meth:`deepinv.physics.Physics.update_parameters` and forward pass (:gh:`386` by `Andrew Wang`_)
- Deprecate :class:`deepinv.Trainer` `freq_plot` in favour of plot_interval (:gh:`388` by `Andrew Wang`_)

v0.2.2
----------------

New Features
^^^^^^^^^^^^
- Added NCNSpp, ADMUNet model and pretrained weights (by `Minh Hai Nguyen`_)
- Added SDE class (DiffusionSDE (OU Process), VESDE) for image generation (by `Minh Hai Nguyen`_ and `Samuel Hurault`_)
- Added SDE solvers (Euler, Heun) (by `Minh Hai Nguyen`_ and `Samuel Hurault`_)
- Added example on image generation, working for :class:`deepinv.models.NCSNpp`, :class:`deepinv.models.ADMUNet`, :class:`deepinv.models.DRUNet` and :class:`deepinv.models.DiffUNet` (by `Minh Hai Nguyen`_ and `Matthieu Terris`_)
- Added VP-SDE for image generation and posterior sampling (:gh:`434` by `Minh Hai Nguyen`_)

- global path for datasets `deepinv.utils.get_data_home` (:gh:`347` by `Julian Tachella`_ and `Thomas Moreau`_)
- New docs user guide (:gh:`347` by `Julian Tachella`_ and `Thomas Moreau`_)
- Added UNSURE loss (:gh:`313` by `Julian Tachella`_)
- Add transform symmetrisation, further transform arithmetic, and new equivariant denoiser (:gh:`259` by `Andrew Wang`_)
- New transforms: multi-axis reflect, time-shift and diffeomorphism (:gh:`259` by `Andrew Wang`_)


- Add wrapper classes for adapting models to take time-sequence 2D+t input (:gh:`296` by `Andrew Wang`_)
- Add sequential MRI operator (:gh:`296` by `Andrew Wang`_)
- Add multi-operator equivariant imaging loss (:gh:`296` by `Andrew Wang`_)
- Add loss schedulers (:gh:`296` by `Andrew Wang`_)
- Add transform symmetrisation, further transform arithmetic, and new equivariant denoiser (:gh:`259` by `Andrew Wang`_)
- New transforms: multi-axis reflect, time-shift and diffeomorphism (:gh:`259` by `Andrew Wang`_)
- Multi-coil MRI, 3D MRI, MRI Mixin (:gh:`287` by `Andrew Wang`_, Brett Levac)
- Add Metric baseclass, unified params (for complex, norm, reduce), typing, tests, L1L2 metric, QNR metric, metrics docs section, Metric functional wrapper (:gh:`309`, :gh:`343` by `Andrew Wang`_)
- generate_dataset features: complex numbers, save/load physics_generator params, overwrite bool (:gh:`324`, :gh:`352` by `Andrew Wang`_)
- Add the Köhler dataset (:gh:`271` by `Jérémy Scanvic`_)

Fixed
^^^^^
- Fixed sphinx warnings (:gh:`347` by `Julian Tachella`_ and `Thomas Moreau`_)
- Fix cache file initialization in FastMRI Dataloader (:gh:`300` by `Pierre-Antoine Comby`_)
- Fixed prox_l2 no learning option in :class:`deepinv.Trainer` (:gh:`304` by `Julian Tachella`_)

- Fixed SSIM to use lightweight torchmetrics function + add MSE and NMSE as metrics + allow PSNR & SSIM to set max pixel on the fly (:gh:`296` by `Andrew Wang`_)
- Fix generate_dataset error with physics_generator and batch_size != 1. (:gh:`315` by apolychronou)
- Fix generate_dataset error not using random physics generator (:gh:`324` by `Andrew Wang`_)
- Fix Scale transform rng device error (:gh:`324` by `Andrew Wang`_)
- Fix bug when using cuda device in dinv.datasets.generate_dataset  (:gh:`334` by `Tobias Liaudat`_)
- Update outdated links in the readme (:gh:`366` by `Jérémy Scanvic`_)

Changed
^^^^^^^
- Added direct option to ArtifactRemoval (:gh:`347` by `Julian Tachella`_ and `Thomas Moreau`_)
- Sphinx template to pydata (:gh:`347` by `Julian Tachella`_ and `Thomas Moreau`_)
- Remove metrics from utils and consolidate complex and normalisation options (:gh:`309` by `Andrew Wang`_)
- get_freer_gpu falls back to torch.cuda when nvidia-smi fails (:gh:`352` by `Andrew Wang`_)
- libcpab now is a PyPi package for diffeomorphisms, add rngs and devices to transforms (:gh:`370` by `Andrew Wang`_)

v0.2.1
----------------

New Features
^^^^^^^^^^^^
- Mirror Descent algorithm with Bregman potentials (:gh:`282` by `Samuel Hurault`_)
- Added Gaussian-weighted splitting mask (from Yaman et al.), Artifact2Artifact (Liu et al.) and Phase2Phase (Eldeniz et al.) (:gh:`279` by `Andrew Wang`_)
- Added time-agnostic network wrapper (:gh:`279` by `Andrew Wang`_)
- Add sinc filter (:gh:`280` by `Julian Tachella`_)
- Add Noise2Score method (:gh:`280` by `Julian Tachella`_)
- Add Gamma Noise (:gh:`280` by `Julian Tachella`_)
- Add 3D Blur physics operator, with 3D diffraction microscope blur generators (:gh:`277` by `Florian Sarron`_, `Pierre Weiss`_, `Paul Escande`, `Minh Hai Nguyen`_) - 12/07/2024
- Add ICNN model (:gh:`281` by `Samuel Hurault`_)
- Dynamic MRI physics operator (:gh:`242` by `Andrew Wang`_)
- Add support for adversarial losses and models (GANs) (:gh:`183` by `Andrew Wang`_)
- Base transform class for transform arithmetic (:gh:`240` by `Andrew Wang`_) - 26/06/2024.
- Plot video/animation functionality (:gh:`245` by `Andrew Wang`_)
- Added update_parameters for parameter-dependent physics (:gh:`241` by Julian Tachella) - 11/06/2024
- Added evaluation functions for R2R and Splitting losses (:gh:`241` by Julian Tachella) - 11/06/2024
- Added a new `Physics` class for the Radio Interferometry problem (:gh:`230` by `Chao Tang`_, `Tobias Liaudat`_) - 07/06/2024
- Add projective and affine transformations for EI or data augmentation (:gh:`173` by `Andrew Wang`_)
- Add k-t MRI mask generators using Gaussian, random uniform and equispaced sampling stratgies (:gh:`206` by `Andrew Wang`_)
- Added Lidc-Idri buit-in datasets (:gh:`270` by Maxime SONG) - 12/07/2024
- Added Flickr2k / LSDIR / Fluorescent Microscopy Denoising  buit-in datasets (:gh:`276` by Maxime SONG) - 15/07/2024
- Added `rng` a random number generator to each :class:`deepinv.physics.generator.PhysicsGenerator` and a `seed` number argument to :func:`deepinv.physics.generator.PhysicsGenerator.step` (by `Minh Hai Nguyen`_)
- Added an equivalent of :func:`deepinv.physics.functional.random_choice` in torch, available as :func:`deepinv.physics.functional.random_choice` (by `Minh Hai Nguyen`_)

Fixed
^^^^^
- Disable unecessary gradient computation to prevent memory explosion (:gh:`301` by `Dylan Sechet`, `Samuel Hurault`)
- Wandb logging (:gh:`280` by `Julian Tachella`_)
- SURE improvements (:gh:`280` by `Julian Tachella`_)
- Fixed padding in conv_transpose2d and made conv_2d a true convolution (by `Florian Sarron`_, `Pierre Weiss`_, Paul Escande, `Minh Hai Nguyen`_) - 12/07/2024
- Fixed the gradient stopping in EILoss (:gh:`263` by `Jérémy Scanvic`_) - 27/06/2024
- Fixed averaging loss over epochs :class:`deepinv.Trainer` (:gh:`241` by Julian Tachella) - 11/06/2024
- Fixed :class:`deepinv.Trainer` save_path timestamp problem on Windows (:gh:`245` by `Andrew Wang`_)
- Fixed inpainting/SplittingLoss mask generation + more flexible tensor size handling + pixelwise masking (:gh:`267` by `Andrew Wang`_)
- Fixed the :class:`deepinv.physics.generator.ProductConvolutionBlurGenerator`, allowing for batch generation (previously does not work) by (`Minh Hai Nguyen`_)

Changed
^^^^^^^
- Redefine Prior, DataFidelity and Bregman with a common parent class Potential (:gh:`282` by `Samuel Hurault`_)
- Changed to Python 3.9+ (:gh:`280` by `Julian Tachella`_)
- Improved support for parameter-dependent operators (:gh:`227` by `Jérémy Scanvic`_) - 28/05/2024
- Added a divergence check in the conjugate gradient implementation (:gh:`225` by `Jérémy Scanvic`_) - 22/05/2024



v0.2.0
----------------
Many of the features in this version were developed by `Minh Hai Nguyen`_,
`Pierre Weiss`_, `Florian Sarron`_, `Julian Tachella`_ and `Matthieu Terris`_ during the IDRIS hackathon.

New Features
^^^^^^^^^^^^
- Added a parameterization of the operators and noiselevels for the physics class
- Added a physics.functional submodule
- Modified the Blur class to handle color, grayscale, single and multi-batch images
- Added a PhysicsGenerator class to synthetize parameters for the forward operators
- Added the possibility to sum generators
- Added a MotionBlur generator
- Added a DiffractionBlur generator
- Added a MaskGenerator for MRI
- Added a SigmaGenerator for the Gaussian noise
- Added a tour of blur operators
- Added ProductConvolution expansions
- Added a ThinPlateSpline interpolation function
- Added d-dimensional histograms
- Added GeneratorMixture to mix physics generators
- Added the SpaceVarying blur class
- Added the SpaceVarying blur generators
- Added pytests and examples for all the new features
- A few speed ups by carefully profiling the training codes
- made sigma in drunet trainable
- Added :class:`deepinv.Trainer`, :class:`deepinv.loss.Loss` class and eval metric (LPIPS, NIQE, SSIM) (:gh:`181` by `Julian Tachella`_) - 02/04/2024
- PhaseRetrieval class (:gh:`176` by `Zhiyuan Hu`_) - 20/03/2024
- Added 3D wavelets (:gh:`164` by `Matthieu Terris`_) - 07/03/2024
- Added patch priors loss (:gh:`164` by `Johannes Hertrich`_) - 07/03/2024
- Added Restormer model (:gh:`185` by Antoine Regnier and Maxime SONG) - 18/04/2024
- Added DIV2K built-in dataset (:gh:`203` by Maxime SONG) - 03/05/2024
- Added Urban100 built-in dataset (:gh:`237` by Maxime SONG) - 07/06/2024
- Added Set14 / CBSD68 / fastMRI buit-in datasets (:gh:`248` :gh:`249` :gh:`229` by Maxime SONG) - 25/06/2024

Fixed
^^^^^
- Fixed the None prior (:gh:`233` by `Samuel Hurault`_) - 04/06/2024
- Fixed the conjugate gradient torch.nograd for teh demos, accelerated)
- Fixed torch.nograd in demos for faster generation of the doc
- Corrected the padding for the convolution
- Solved pan-sharpening issues
- Many docstring fixes
- Fixed slow drunet sigma and batched conjugate gradient  (:gh:`181` by `Minh Hai Nguyen`_) - 02/04/2024
- Fixed g dependence on sigma in optim docs (:gh:`165` by `Julian Tachella`_) - 28/02/2024



Changed
^^^^^^^
- Refactored the documentation completely for the physics
- Refactor unfolded docs (:gh:`181` by `Julian Tachella`_) - 02/04/2024
- Refactor model docs (:gh:`172` by `Julian Tachella`_) - 12/03/2024
- Changed WaveletPrior to WaveletDenoiser (:gh:`165` by `Julian Tachella`_) - 28/02/2024
- Move from torchwavelets to ptwt (:gh:`162` by `Matthieu Terris`_) - 22/02/2024

v0.1.1
----------------

New Features
^^^^^^^^^^^^
- Added r2r loss (:gh:`148` by `Brayan Monroy`_) - 30/01/2024
- Added scale transform (:gh:`135` by `Jérémy Scanvic`_) - 19/12/2023
- Added priors for total variation and l12 mixed norm (:gh:`156` by `Nils Laurent`_) - 09/02/2023


Fixed
^^^^^
- Fixed issue in noise forward of Decomposable class (:gh:`154` by `Matthieu Terris`_) - 08/02/2024
- Fixed new black version 24.1.1 style changes (:gh:`151` by `Julian Tachella`_) - 31/01/2024
- Fixed test for sigma as torch tensor with gpu enable (:gh:`145` by `Brayan Monroy`_) - 23/12/2023
- Fixed :gh:`139` BM3D tensor format grayscale (:gh:`140` by `Matthieu Terris`_) - 23/12/2023
- Fixed :gh:`136` noise additive model for DecomposablePhysics (:gh:`138` by `Matthieu Terris`_) - 22/12/2023
- Importing `deepinv` does not modify matplotlib config anymore (:gh`1501` by `Thomas Moreau`_) - 30/01/2024


Changed
^^^^^^^
- Rephrased the README (:gh:`142` by `Jérémy Scanvic`_) - 09/01/2024


v0.1.0
----------------

New Features
^^^^^^^^^^^^
- Added autoadjoint capabilities (:gh:`151` by `Julian Tachella`_) - 31/01/2024
- Added equivariant transforms (:gh:`125` by `Matthieu Terris`_) - 07/12/2023
- Moved datasets and weights to HuggingFace (:gh:`121` by `Samuel Hurault`_) - 01/12/2023
- Added L1 prior, change distance in DataFidelity (:gh:`108` by `Samuel Hurault`_) - 03/11/2023
- Added Kaiming init (:gh:`102` by `Matthieu Terris`_) - 29/10/2023
- Added Anderson Acceleration (:gh:`86` by `Samuel Hurault`_) - 23/10/2023
- Added :func:`deepinv.sampling.DPS` diffusion method (:gh:`92` by `Julian Tachella`_ and `Hyungjin Chung`_) - 20/10/2023
- Added on-the-fly physics computations in training (:gh:`88` by `Matthieu Terris`_) - 10/10/2023
- Added `no_grad` parameter (:gh:`80` by `Jérémy Scanvic`_) - 20/08/2023
- Added prox of TV (:gh:`79` by `Matthieu Terris`_) - 16/08/2023
- Added diffpir demo + model (:gh:`77` by `Matthieu Terris`_) - 08/08/2023
- Added SwinIR model (:gh:`76` by `Jérémy Scanvic`_) - 02/08/2023
- Added hard-threshold (:gh:`71` by `Matthieu Terris`_) - 18/07/2023
- Added discord server (:gh:`64` by `Julian Tachella`_) - 10/07/2023
- Added changelog file (:gh:`64` by `Julian Tachella`_) - 10/07/2023

Fixed
^^^^^
- doc fixes + training fixes (:gh:`124` by `Julian Tachella`_) - 06/12/2023
- Add doc weights (:gh:`97` by `Matthieu Terris`_) - 24/10/2023
- Fix BlurFFT adjoint (:gh:`89` by `Matthieu Terris`_) - 15/10/2023
- Doc typos (:gh:`88` by `Matthieu Terris`_) - 10/10/2023
- Minor fixes DiffPIR + other typos (:gh:`81` by `Matthieu Terris`_) - 10/09/2023
- Call `wandb.init` only when needed (:gh:`78` by `Jérémy Scanvic`_) - 09/08/2023
- Log epoch loss instead of batch loss (:gh:`73` by `Jérémy Scanvic`_) - 21/07/2023
- Automatically disable backtracking is no explicit cost (:gh:`68` by `Samuel Hurault`_) - 12/07/2023
- Added missing indent (:gh:`63` by `Jérémy Scanvic`_) - 12/07/2023
- Fixed get_freer_gpu grep statement to work for different versions of nvidia-smi (:gh:`82` by `Alexander Mehta`_) - 20/09/2023
- Fixed get_freer_gpu to work on different operating systems (:gh:`87` by `Andrea Sebastiani`_) - 10/10/2023
- Fixed Discord server and contributiong links  (:gh:`87` by `Andrea Sebastiani`_) - 10/10/2023


Changed
^^^^^^^
- Update CI (:gh:`95` :gh:`99` by `Thomas Moreau`_) - 24/10/2023
- Changed normalization CS and SPC to 1/m (:gh:`72` by `Julian Tachella`_) - 21/07/2023
- Update docstring (:gh:`68` by `Samuel Hurault`_) - 12/07/2023



.. _Julian Tachella: https://github.com/tachella
.. _Jérémy Scanvic: https://github.com/jscanvic
.. _Samuel Hurault: https://github.com/samuro95
.. _Matthieu Terris: https://github.com/matthieutrs
.. _Alexander Mehta: https://github.com/alexmehta
.. _Andrea Sebastiani: https://github.com/sedaboni
.. _Thomas Moreau: https://github.com/tomMoral
.. _Hyungjin Chung: https://www.hj-chung.com/
.. _Eliott Bourrigan: https://github.com/eliottbourrigan
.. _Riyad Chamekh: https://github.com/riyadchk
.. _Jules Dumouchel: https://github.com/Ruli0
.. _Brayan Monroy: https://github.com/bemc22
.. _Nils Laurent: https://nils-laurent.github.io/
.. _Johannes Hertrich: https://johertrich.github.io/
.. _Minh Hai Nguyen: https://mh-nguyen712.github.io/
.. _Florian Sarron: https://fsarron.github.io/
.. _Pierre Weiss: https://www.math.univ-toulouse.fr/~weiss/
.. _Zhiyuan Hu: https://github.com/zhiyhu1605
.. _Chao Tang: https://github.com/ChaoTang0330
.. _Tobias Liaudat: https://github.com/tobias-liaudat
.. _Andrew Wang: https://andrewwango.github.io/about/
.. _Pierre-Antoine Comby: https://github.com/paquiteau
.. _Victor Sechaud: https://github.com/vsechaud
.. _Keying Guo: https://github.com/g-keying
.. _Sebastian Neumayer: https://www.tu-chemnitz.de/mathematik/invimg/index.en.php
.. _Maurice Steinberg: https://github.com/msteinberg02
.. _Romain Vo: https://github.com/romainvo
.. _Quentin Barthélemy: https://github.com/qbarthelemy
.. _Louise Friot Giroux: https://github.com/Louisefg
.. _Vicky De Ridder: https://github.com/nucli-vicky
.. _Chaithya G R: https://github.com/chaithyagr
.. _Alexander Skorikov: https://github.com/askorikov
.. _Thibaut Modrzyk: https://github.com/Tmodrzyk
.. _Maxime Toussaint: https://github.com/MaxTousss
.. _Avithal Lautman: https://github.com/avithal
.. _Thomas Boulanger: https://github.com/LeRatonLaveurSolitaire
.. _Tiberiu Sabau: https://github.com/tibisabau
.. _Benoît Malézieux: https://github.com/bmalezieux
.. _Paul Escande: https://pescande.perso.math.cnrs.fr/
.. _Hossein Alimohammadi: https://github.com/Holimmo7
.. _Laura C. Diaz-Delgado: https://github.com/LauraCD2
.. _Paul Bernard: https://github.com/PAUL-BERNARD
.. _Baptiste Legouix: https://github.com/blegouix
.. _Kaibo Tang: https://github.com/kvttt
.. _Irène Waldspurger: https://github.com/IWalds
.. _Kushagra Shukla: https://github.com/Kushagra481
.. _Sarra Amiri: https://github.com/amirisarra18-jpg
.. _Ashish Verma: https://github.com/ashishv-git
.. _Raphael Achddou: https://github.com/rachddou
.. _Margaret Duff: https://github.com/MargaretDuff
.. _Delphine Doutsas: https://github.com/dldou
.. _Rusheel Sharma: https://github.com/Rusheel86
.. _Adrien Besson: https://github.com/AdriBesson
.. _Tristan Stevens: https://github.com/tristan-deep
.. _Shantanu Kodgirwar: https://github.com/ShantanuKodgirwar
.. _Jonathan Varela: https://github.com/J-Varela
.. _Smriti Pradhan: https://github.com/pradhansmriti
.. _Sebastian Eberle: https://github.com/sebaseb98
.. _digvijaysing: https://github.com/itsDigvijaysing
.. _Alex Chudasama: https://github.com/AlexStillAlex
