deepinv.optim_v2
================

.. warning:: **Under active development:** this module is experimental and its API and behavior may change as the refactor progresses.

.. warning:: **Limited feature support:** only proximal gradient descent and ADMM are available; this module does not yet support all features or algorithms in :doc:`deepinv.optim`.

Algorithms
----------

.. autosummary::
   :toctree: stubs
   :template: myclass_template.rst
   :nosignatures:

   deepinv.optim_v2.BaseOptim
   deepinv.optim_v2.PGD
   deepinv.optim_v2.ADMM


Backtracking
------------

.. autosummary::
   :toctree: stubs
   :template: myclass_template.rst
   :nosignatures:

   deepinv.optim_v2.Backtracking
   deepinv.optim_v2.Armijo