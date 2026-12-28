```rst
```

# DeepInverse: a Python library for imaging with deep learning

DeepInverse is an open-source PyTorch library for solving imaging inverse problems.
The library is part of the official [PyTorch Ecosystem](https://pytorch.landscape2.io/?item=modeling--computer-vision--deepinverse). DeepInverse accelerates deep learning research across imaging domains, enhances research reproducibility via a common modular framework of problems and algorithms, and lowers the entrance bar to new practitioners.

[![Star DeepInverse on GitHub](https://img.shields.io/github/stars/deepinv/deepinv?style=flat&label=%E2%AD%90%20Star%20us%20on%20GitHub)](https://github.com/deepinv/deepinv) [![Monthly PyPI downloads of DeepInverse](https://img.shields.io/pypi/dm/deepinv.svg?logo=pypi&label=pip%20install&color=fedcba)](https://pypistats.org/packages/deepinv) [![Join our Discord server](https://dcbadge.limes.pink/api/server/qBqY5jKw3p?style=flat)](https://discord.gg/qBqY5jKw3p) [![Open the quickstart in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/deepinv/deepinv/blob/gh-pages/auto_examples/_notebooks/basics/demo_quickstart.ipynb) [![Watch DeepInverse on YouTube](https://img.shields.io/badge/YouTube-deepinv-red?logo=youtube)](https://www.youtube.com/@deepinv) [![JOSS paper DOI: 10.21105/joss.08923](https://joss.theoj.org/papers/10.21105/joss.08923/status.svg)](https://doi.org/10.21105/joss.08923)

![DeepInverse workflow from acquisition and simulation to reconstruction and evaluation.](figures/deepinv_schematic.png)

## Explore the library

```rst
Imaging operators
```

[Model acquisition and noise](https://deepinv.org/user_guide/physics/intro.html.md#physics-intro)

```rst
Neural networks
```

[Reconstructors](https://deepinv.org/user_guide/reconstruction/introduction.html.md#reconstructors) · [Denoisers](https://deepinv.org/user_guide/reconstruction/denoisers.html.md#denoisers) · [Pretrained models](https://deepinv.org/user_guide/reconstruction/pretrained-models.html.md#pretrained-models)

```rst
Reconstruction algorithms
```

[Plug-and-play](https://deepinv.org/user_guide/reconstruction/iterative.html.md#iterative) · [Optimization](https://deepinv.org/user_guide/reconstruction/optimization.html.md#optim) · [Unfolding](https://deepinv.org/user_guide/reconstruction/unfolded.html.md#unfolded)

```rst
Training
```

[Trainer](https://deepinv.org/user_guide/training/trainer.html.md#trainer) · [Supervised and self-supervised losses](https://deepinv.org/user_guide/training/loss.html.md#loss)

```rst
Sampling
```

[MCMC and diffusion methods](https://deepinv.org/user_guide/reconstruction/sampling.html.md#sampling)

```rst
Datasets
```

[Build, generate or use predefined datasets](https://deepinv.org/user_guide/training/datasets.html.md#datasets)

## Get started

Install the latest **stable release** of `deepinv` with Python 3.11 or
higher:

### pip

```bash
pip install deepinv
```

### conda

```bash
conda install -c conda-forge deepinv
```

### uv

```bash
uv pip install deepinv
```

### pixi

```bash
pixi init && pixi add python
pixi add --pypi deepinv
```

### Advanced install

**Optional dependencies**

### pip

```bash
pip install deepinv[dataset,denoisers,physics]
```

### conda

```bash
conda install -c conda-forge deepinv
# fallback to pip for optional dependencies
pip install deepinv[dataset,denoisers,physics]
```

### uv

```bash
uv pip install deepinv[dataset,denoisers,physics]
```

### pixi

```bash
pixi add --pypi "deepinv[dataset,denoisers,physics]"
```

**Latest nightly version**

### pip

```bash
pip install git+https://github.com/deepinv/deepinv.git#egg=deepinv
```

### conda

```bash
# requires pre-installing torch and torchvision with conda
pip install git+https://github.com/deepinv/deepinv.git#egg=deepinv
```

### uv

```bash
uv pip install git+https://github.com/deepinv/deepinv.git#egg=deepinv
```

### pixi

```bash
pixi add --pypi "deepinv @ git+https://github.com/deepinv/deepinv.git"
```

**Update an existing installation**

### pip

```bash
pip install --upgrade --force-reinstall --no-deps git+https://github.com/deepinv/deepinv.git#egg=deepinv
```

### conda

```bash
pip install --upgrade --force-reinstall --no-deps git+https://github.com/deepinv/deepinv.git#egg=deepinv
```

### uv

```bash
uv pip install --upgrade --force-reinstall --no-deps git+https://github.com/deepinv/deepinv.git#egg=deepinv
```

### pixi

```bash
pixi add --pypi "deepinv @ git+https://github.com/deepinv/deepinv.git"
```

Check out our [5 minute quickstart tutorial](https://deepinv.org/auto_examples/basics/demo_quickstart.html.md),
our [comprehensive examples](https://deepinv.org/auto_examples/index.html.md), or our
[User Guide](https://deepinv.org/user_guide.html.md#user-guide).

## Join the community

```rst
Looking for help ?
```

Search or open a report in the
[GitHub issue tracker](https://github.com/deepinv/deepinv/issues), or
get in touch with the
[maintainers](https://github.com/deepinv/deepinv/blob/main/MAINTAINERS.md).

```rst
Connect & contribute
```

Join the conversation on [Discord](https://discord.gg/qBqY5jKw3p) or
[contribute to DeepInverse](https://deepinv.org/contributing.html.md#contributing).

Meet the [community](https://deepinv.org/community.html.md#community).

```rst
Stay in the loop
```

Release and feature updates.

## Research works using DeepInverse

<!-- The PyData Sphinx theme provides Bootstrap's carousel behavior.
Slide content uses Sphinx Design grids. -->![Weak-lensing mass maps reconstructed with MMGAN, DeepMass, PnPMass, and resolved PnPMass](_static/showcase/pnpmass.png)

### [A plug-and-play approach with fast uncertainty quantification for weak-lensing mass mapping](https://doi.org/10.1051/0004-6361/202557652)

Hubert Leterme et al.

*Astronomy & Astrophysics*, 2026

 [Code on GitHub](https://github.com/hubert-leterme/weaklensing_uq)

![Sentinel references, synthetic Landsat observations, and Landsat reconstructions produced with bicubic interpolation, SwinIR, and plug-and-play reconstruction](_static/showcase/landsat.png)

### [Plug-and-play forward backward algorithm to restore Landsat images: A preliminary step to uncover the history of surface waters](https://arxiv.org/abs/2603.01868)

Pierre Audisio et al.

*ICASSP*, 2026

![Passive cavitation maps reconstructed with DAS, CMF-spTV, and CMF-DEQ](_static/showcase/ultrasound.png)

### [Introduction of a Learned Prior to Passive Cavitation Imaging](https://doi.org/10.1109/ISBI61048.2026.11515999)

Célestine Lachambre et al.

*ISBI*, 2026

![Image restoration results comparing PnP-Flow with PnP-Diff, PnP-GS, OT-ODE, D-Flow, and Flow-Priors](_static/showcase/pnpflow.png)

### [PnP-Flow: Plug-and-Play Image Restoration with Flow Matching](https://openreview.net/forum?id=5AtHrq3B5R)

Ségolène Martin et al.

*ICLR*, 2025

 [Code on GitHub](https://github.com/annegnx/PnP-Flow)

[See more papers using DeepInverse](https://scholar.google.com/scholar?hl=en&as_sdt=2005&sciodt=0,5&cites=2339544645882267464,1679399233449144578&scipsc=&q=&scisbd=1)

If you used DeepInverse in your research, we would love to showcase your work and share it with the community:

[Submit your paper](https://github.com/deepinv/deepinv/issues/new?template=paper-showcase.yml)

## Contributing

DeepInverse is a [community-driven project](https://deepinv.org/community.html.md#community) and we encourage contributions of all forms.
We are building a comprehensive library of inverse problems and deep learning,
and we need your help to get there!

Interested? [Check out how you can contribute](https://deepinv.org/contributing.html.md#contributing)!

## Citation

If you use DeepInverse in your research, please cite [our paper on JOSS](https://joss.theoj.org/papers/10.21105/joss.08923):

```bash
@article{tachella2025deepinverse,
    title = {DeepInverse: A Python package for solving imaging inverse problems with deep learning},
    journal = {Journal of Open Source Software},
    doi = {10.21105/joss.08923},
    url = {https://doi.org/10.21105/joss.08923},
    year = {2025},
    publisher = {The Open Journal},
    volume = {10},
    number = {115},
    pages = {8923},
    author = {Tachella, Julián and Terris, Matthieu and Hurault, Samuel and Wang, Andrew and Davy, Leo and Scanvic, Jérémy and Sechaud, Victor and Vo, Romain and Moreau, Thomas and Davies, Thomas and Chen, Dongdong and Laurent, Nils and Monroy, Brayan and Dong, Jonathan and Hu, Zhiyuan and Nguyen, Minh-Hai and Sarron, Florian and Weiss, Pierre and Escande, Paul and Massias, Mathurin and Modrzyk, Thibaut and Levac, Brett and Liaudat, Tobías I. and Song, Maxime and Hertrich, Johannes and Neumayer, Sebastian and Schramm, Georg},
}
```
