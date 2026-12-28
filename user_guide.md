<a id="user-guide"></a>

# User Guide

Imaging inverse problems are described by the equation $y = \noise{\forw{x}}$ where
$x$ is an unknown signal (image, volume, etc.) we want to recover,
$y$ are the observed measurements, $A$ is a
deterministic (linear or non-linear) operator capturing the physics of the acquisition and
$N$ characterizes the noise affecting the measurements.

## Operators

The library provides a large variety of imaging operators `physics` modelling $\noise{\forw{\cdot}}$,
which can simulate the observation process:

```default
x = load_image()
y = physics(x) # simulate observation
```

 **Introduction**

Introduction to the physics module.

```rst
physics_intro

Introduction
```

 **Operators**

Forward operators and noise distributions.

```rst
physics

Operators & Noise
```

 **Functional**

Various utilities for forward
operators.

```rst
physics_functional

Functional
```

## Reconstruction

In order to recover an image from its measurements, the library provides many
reconstruction methods $\hat{x}=R(y, A)$, which often leverage knowledge of the acquisition `physics`.
Given a restoration model `model`, the reconstruction is therefore provided as

```default
x_hat = model(y, physics) # reconstruct signal
```

 **Introduction**

Introduction and summary of reconstruction algorithms.

```rst
reconstructors

Introduction
```

 **Pseudoinverse**

Simplest reconstruction without priors or training.

```rst
least_squares

Pseudoinverse
```

 **Pretrained Models**

Ready-to-use pretrained models and denoisers.

```rst
pretrained-models

Pretrained Models
```

 **Denoisers**

Classical and deep denoisers with
pretrained weights.

```rst
denoisers

Denoisers
```

 **Deep Reconstruction Methods**

Deep model architectures for reconstruction.

```rst
deep-reconstructors

Deep Reconstruction Models
```

 **Optimization**

Priors and data-fidelity functions,
and optimization algorithms.

```rst
optim

Optimization
```

 **Unfolded Algorithms**

Unfolded architectures.

```rst
unfolded

Unfolded Algorithms
```

 **Iterative Reconstruction**

Plug-and-play, RED, variational methods.

```rst
iterative

Iterative Reconstruction (PnP, RED, etc.)
```

 **Sampling**

Diffusion and MCMC algorithms.

```rst
sampling

Diffusion and MCMC Algorithms
```

 **Adversarial Reconstruction**

Conditional, unconditional GANs and deep image prior.

```rst
adversarial

Adversarial Networks
```

 **Blind Inverse Problems**

Reconstruction with misspecified physics and/or noise level.

```rst
blind

Blind Inverse Problems
```

## Training, Testing and Utilities

All the tools from the library, from measurement operator to restoration methods,
are implemented as [`torch.nn.Module`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module) and therefore natively support backpropagation.
Reconstruction networks `model` can be trained on datasets to improve their performance:

```default
trainer = Trainer(model, loss, optimizer, metric, train_dataset, ...)
trainer.train()
trainer.test(test_dataset)
```

 **Training**

Training and testing reconstruction
models.

```rst
trainer

Trainer
```

 **Datasets**

Utilities to generate and load datasets
for training and testing.

```rst
datasets

Datasets
```

 **Loss**

Supervised and self-supervised losses to train the models.

```rst
loss

Training Losses
```

 **Metrics**

Distortion and perceptual metrics to evaluate reconstructions.

```rst
metric

Metrics
```

 **Transforms**

Transforms for data augmentation
and self-supervised learning.

```rst
transform

Transforms
```

 **Utils**

Plotting and other utilities.

```rst
utils

Utils
```

## Distributed Computing

In large-scale image reconstruction problems, one GPU might not be enough to handle large images/volumes or large forward operators.
We provide multi-GPU tools specific to image reconstruction with `deepinv.distributed`:

```default
physics = deepinv.distributed.distribute(physics) # distribute physics
denoiser = deepinv.distributed.distribute(denoiser) # distribute denoiser
```

 **Distributed Reconstruction**

Distributed reconstruction for large-scale images and volumes.

```rst
distributed-reconstruction

Distributed Reconstruction
```

 **Distributed Training**

Distributed training for large-scale images and volumes.

```rst
distributed-training

Distributed Training
```
