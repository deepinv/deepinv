:html_theme.sidebar_secondary.remove:

DeepInverse: a Python library for imaging with deep learning
============================================================

.. meta::
   :keywords: image processing, image reconstruction, imaging, computational imaging, inverse problems, deep learning, mri, superresolution, computed tomography, plug-and-play, deblurring, diffusion models, unfolded, deep equilibrium models

.. toctree::
   :maxdepth: 3
   :hidden:

   quickstart
   auto_examples/index
   user_guide
   API
   auto_benchmarks/benchmarks
   finding_help
   contributing
   community
   changelog
   roadmap

.. container:: landing-intro

    DeepInverse is an open-source PyTorch library for solving imaging inverse problems.
    The library is part of the official `PyTorch Ecosystem <https://pytorch.landscape2.io/?item=modeling--computer-vision--deepinverse>`_. DeepInverse accelerates deep learning research across imaging domains, enhances research reproducibility via a common modular framework of problems and algorithms, and lowers the entrance bar to new practitioners.

|stars| |pip install| |discord| |colab| |youtube| |paper|

.. image:: figures/deepinv_schematic.png
    :alt: DeepInverse workflow from acquisition and simulation to reconstruction and evaluation.
    :class: landing-abstract
    :align: center

Explore the library
-------------------

.. grid:: 1 2 3 3
    :gutter: 3
    :class-container: landing-features

    .. grid-item-card:: Imaging operators

        :ref:`Model acquisition and noise <physics_intro>`

    .. grid-item-card:: Neural networks

        :ref:`Reconstructors <reconstructors>` · :ref:`Denoisers <denoisers>` · :ref:`Pretrained models <pretrained-models>`

    .. grid-item-card:: Reconstruction algorithms

        :ref:`Plug-and-play <iterative>` · :ref:`Optimization <optim>` · :ref:`Unfolding <unfolded>`

    .. grid-item-card:: Training

        :ref:`Trainer <trainer>` · :ref:`Supervised and self-supervised losses <loss>`

    .. grid-item-card:: Sampling

        :ref:`MCMC and diffusion methods <sampling>`

    .. grid-item-card:: Datasets

        :ref:`Build, generate or use predefined datasets <datasets>`

Get started
-----------

Install the latest **stable release** of ``deepinv`` with Python 3.11 or
higher:

.. tab-set::
    :sync-group: install

    .. tab-item:: pip
        :sync: pip

        .. code-block:: bash

           pip install deepinv

    .. tab-item:: conda
        :sync: conda

        .. code-block:: bash

           conda install -c conda-forge deepinv

    .. tab-item:: uv
        :sync: uv

        .. code-block:: bash

           uv pip install deepinv

    .. tab-item:: pixi
        :sync: pixi

        .. code-block:: bash

           pixi init && pixi add python
           pixi add --pypi deepinv

.. dropdown:: Advanced install

    **Optional dependencies**

    .. tab-set::
        :sync-group: install

        .. tab-item:: pip
            :sync: pip

            .. code-block:: bash

               pip install deepinv[dataset,denoisers,physics]

        .. tab-item:: conda
            :sync: conda

            .. code-block:: bash

               conda install -c conda-forge deepinv
               # fallback to pip for optional dependencies
               pip install deepinv[dataset,denoisers,physics]

        .. tab-item:: uv
            :sync: uv

            .. code-block:: bash

               uv pip install deepinv[dataset,denoisers,physics]

        .. tab-item:: pixi
            :sync: pixi

            .. code-block:: bash

               pixi add --pypi "deepinv[dataset,denoisers,physics]"

    **Latest nightly version**

    .. tab-set::
        :sync-group: install

        .. tab-item:: pip
            :sync: pip

            .. code-block:: bash

               pip install git+https://github.com/deepinv/deepinv.git#egg=deepinv

        .. tab-item:: conda
            :sync: conda

            .. code-block:: bash

               # requires pre-installing torch and torchvision with conda
               pip install git+https://github.com/deepinv/deepinv.git#egg=deepinv

        .. tab-item:: uv
            :sync: uv

            .. code-block:: bash

               uv pip install git+https://github.com/deepinv/deepinv.git#egg=deepinv

        .. tab-item:: pixi
            :sync: pixi

            .. code-block:: bash

               pixi add --pypi "deepinv @ git+https://github.com/deepinv/deepinv.git"

    **Update an existing installation**

    .. tab-set::
        :sync-group: install

        .. tab-item:: pip
            :sync: pip

            .. code-block:: bash

               pip install --upgrade --force-reinstall --no-deps git+https://github.com/deepinv/deepinv.git#egg=deepinv

        .. tab-item:: conda
            :sync: conda

            .. code-block:: bash

               pip install --upgrade --force-reinstall --no-deps git+https://github.com/deepinv/deepinv.git#egg=deepinv

        .. tab-item:: uv
            :sync: uv

            .. code-block:: bash

               uv pip install --upgrade --force-reinstall --no-deps git+https://github.com/deepinv/deepinv.git#egg=deepinv

        .. tab-item:: pixi
            :sync: pixi

            .. code-block:: bash

               pixi add --pypi "deepinv @ git+https://github.com/deepinv/deepinv.git"

Check out our :doc:`5 minute quickstart tutorial <auto_examples/basics/demo_quickstart>`,
our :doc:`comprehensive examples <auto_examples/index>`, or our
:ref:`User Guide <user_guide>`.

Join the community
------------------

.. grid:: 1 1 3 3
    :gutter: 2
    :margin: 0
    :class-container: landing-community

    .. grid-item-card:: Looking for help ?

        Search or open a report in the
        `GitHub issue tracker <https://github.com/deepinv/deepinv/issues>`_, or
        get in touch with the
        `maintainers <https://github.com/deepinv/deepinv/blob/main/MAINTAINERS.md>`_.

    .. grid-item-card:: Connect & contribute

        Join the conversation on `Discord <https://discord.gg/qBqY5jKw3p>`_ or
        :ref:`contribute to DeepInverse <contributing>`.

        Meet the :ref:`community <community>`.

    .. grid-item-card:: Stay in the loop

        Release and feature updates.

        .. raw:: html

           <link rel="stylesheet" href="_static/subscribe/subscribe.css">
           <div id="subscribe-container"><div class="substack-clone-box"><div class="substack-clone-row">
           <input id="emailInput" type="email" placeholder="Type your email…" class="substack-clone-input" oninput="validateEmail()"/>
           <button id="subscribeBtn" class="substack-clone-button" disabled onclick="submitAndRedirect()">Subscribe to the newsletter</button>
           </div></div></div>
           <script src="_static/subscribe/subscribe.js"></script>

Research works using DeepInverse
--------------------------------

.. The PyData Sphinx theme provides Bootstrap's carousel behavior.
   Slide content uses Sphinx Design grids.

.. raw:: html

    <div id="research-showcase" class="carousel slide landing-showcase"
         data-bs-interval="false"
         role="region" aria-roledescription="carousel" aria-label="Works using DeepInverse">
    <div class="carousel-indicators">
    <button type="button" data-bs-target="#research-showcase" data-bs-slide-to="0" class="active" aria-current="true" aria-label="Show PnPMass"></button>
    <button type="button" data-bs-target="#research-showcase" data-bs-slide-to="1" aria-label="Show Landsat restoration"></button>
    <button type="button" data-bs-target="#research-showcase" data-bs-slide-to="2" aria-label="Show passive cavitation imaging"></button>
    <button type="button" data-bs-target="#research-showcase" data-bs-slide-to="3" aria-label="Show PnP-Flow"></button>
    </div>

.. container:: carousel-inner

    .. container:: carousel-item active

        .. grid:: 1 1 2 2
            :gutter: 3
            :margin: 0

            .. grid-item::

                .. image:: _static/showcase/pnpmass.png
                    :alt: Weak-lensing mass maps reconstructed with MMGAN, DeepMass, PnPMass, and resolved PnPMass
                    :class: landing-showcase-image

            .. grid-item::

                .. rubric:: `A plug-and-play approach with fast uncertainty quantification for weak-lensing mass mapping <https://doi.org/10.1051/0004-6361/202557652>`__

                Hubert Leterme et al.

                *Astronomy & Astrophysics*, 2026

                .. button-link:: https://github.com/hubert-leterme/weaklensing_uq
                    :color: secondary
                    :outline:

                    :octicon:`mark-github` Code on GitHub

    .. container:: carousel-item

        .. grid:: 1 1 2 2
            :gutter: 3
            :margin: 0

            .. grid-item::

                .. image:: _static/showcase/landsat.png
                    :alt: Sentinel references, synthetic Landsat observations, and Landsat reconstructions produced with bicubic interpolation, SwinIR, and plug-and-play reconstruction
                    :class: landing-showcase-image

            .. grid-item::

                .. rubric:: `Plug-and-play forward backward algorithm to restore Landsat images: A preliminary step to uncover the history of surface waters <https://arxiv.org/abs/2603.01868>`__

                Pierre Audisio et al.

                *ICASSP*, 2026

    .. container:: carousel-item

        .. grid:: 1 1 2 2
            :gutter: 3
            :margin: 0

            .. grid-item::

                .. image:: _static/showcase/ultrasound.png
                    :alt: Passive cavitation maps reconstructed with DAS, CMF-spTV, and CMF-DEQ
                    :class: landing-showcase-image

            .. grid-item::

                .. rubric:: `Introduction of a Learned Prior to Passive Cavitation Imaging <https://doi.org/10.1109/ISBI61048.2026.11515999>`__

                Célestine Lachambre et al.

                *ISBI*, 2026

    .. container:: carousel-item

        .. grid:: 1 1 2 2
            :gutter: 3
            :margin: 0

            .. grid-item::

                .. image:: _static/showcase/pnpflow.png
                    :alt: Image restoration results comparing PnP-Flow with PnP-Diff, PnP-GS, OT-ODE, D-Flow, and Flow-Priors
                    :class: landing-showcase-image

            .. grid-item::

                .. rubric:: `PnP-Flow: Plug-and-Play Image Restoration with Flow Matching <https://openreview.net/forum?id=5AtHrq3B5R>`__

                Ségolène Martin et al.

                *ICLR*, 2025

                .. button-link:: https://github.com/annegnx/PnP-Flow
                    :color: secondary
                    :outline:

                    :octicon:`mark-github` Code on GitHub

.. raw:: html

    <button class="carousel-control-prev" type="button" data-bs-target="#research-showcase" data-bs-slide="prev">
    <span class="carousel-control-prev-icon" aria-hidden="true"></span>
    <span class="visually-hidden">Previous work</span>
    </button>
    <button class="carousel-control-next" type="button" data-bs-target="#research-showcase" data-bs-slide="next">
    <span class="carousel-control-next-icon" aria-hidden="true"></span>
    <span class="visually-hidden">Next work</span>
    </button>
    </div>
    <script>
    document.addEventListener("DOMContentLoaded", function () {
        new bootstrap.Carousel("#research-showcase", {interval: false});
    });
    </script>

.. container:: sd-mt-3

    .. button-link:: https://scholar.google.com/scholar?hl=en&as_sdt=2005&sciodt=0,5&cites=2339544645882267464,1679399233449144578&scipsc=&q=&scisbd=1
        :color: secondary
        :outline:
        :align: center

        See more papers using DeepInverse

.. rst-class:: sd-mt-4

If you used DeepInverse in your research, we would love to showcase your work and share it with the community:

.. button-link:: https://github.com/deepinv/deepinv/issues/new?template=paper-showcase.yml
    :color: primary
    :align: center

    Submit your paper

Contributing
------------

DeepInverse is a :ref:`community-driven project <community>` and we encourage contributions of all forms.
We are building a comprehensive library of inverse problems and deep learning,
and we need your help to get there!

Interested? :ref:`Check out how you can contribute <contributing>`!

Citation
--------
If you use DeepInverse in your research, please cite `our paper on JOSS <https://joss.theoj.org/papers/10.21105/joss.08923>`_:


.. code-block:: bash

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

.. |discord| image:: https://dcbadge.limes.pink/api/server/qBqY5jKw3p?style=flat
   :target: https://discord.gg/qBqY5jKw3p
   :alt: Join our Discord server
.. |colab| image:: https://colab.research.google.com/assets/colab-badge.svg
   :target: https://colab.research.google.com/github/deepinv/deepinv/blob/gh-pages/auto_examples/_notebooks/basics/demo_quickstart.ipynb
   :alt: Open the quickstart in Colab
.. |youtube| image:: https://img.shields.io/badge/YouTube-deepinv-red?logo=youtube
   :target: https://www.youtube.com/@deepinv
   :alt: Watch DeepInverse on YouTube
.. |pip install| image:: https://img.shields.io/pypi/dm/deepinv.svg?logo=pypi&label=pip%20install&color=fedcba
   :target: https://pypistats.org/packages/deepinv
   :alt: Monthly PyPI downloads of DeepInverse
.. |paper| image:: https://joss.theoj.org/papers/10.21105/joss.08923/status.svg
   :target: https://doi.org/10.21105/joss.08923
   :alt: JOSS paper DOI: 10.21105/joss.08923
.. |stars| image:: https://img.shields.io/github/stars/deepinv/deepinv?style=flat&label=%E2%AD%90%20Star%20us%20on%20GitHub
   :target: https://github.com/deepinv/deepinv
   :alt: Star DeepInverse on GitHub
