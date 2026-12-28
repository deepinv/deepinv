# LogPoissonLikelihood

### *class* deepinv.optim.LogPoissonLikelihood(N0=1024.0, mu=1 / 50.0)

Bases: [`DataFidelity`](https://deepinv.org/api/stubs/deepinv.optim.DataFidelity.html.md#deepinv.optim.DataFidelity)

Log-Poisson negative log-likelihood.

$$
\datafid{z}{y} =  N_0 (1^{\top} \exp(-\mu z)+ \mu \exp(-\mu y)^{\top}x)
$$

Corresponds to [`deepinv.physics.LogPoissonNoise`](https://deepinv.org/api/stubs/deepinv.physics.LogPoissonNoise.html.md#deepinv.physics.LogPoissonNoise) with the same arguments $N_0$ and $\mu$.
There is no closed-form of the proximal operator known.

* **Parameters:**
  * **N0** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – average number of photons
  * **mu** ([*float*](https://docs.python.org/3.12/library/functions.html#float)) – normalization constant

<a id="sphx-glr-backref-deepinv-optim-logpoissonlikelihood"></a>

## Examples using `LogPoissonLikelihood`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
