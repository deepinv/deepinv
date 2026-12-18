# ArtifactRemoval

### *class* deepinv.models.ArtifactRemoval(backbone_net, mode='adjoint', ckpt_path=None, device=None)

Bases: [`Reconstructor`](https://deepinv.org/api/stubs/deepinv.models.Reconstructor.html.md#deepinv.models.Reconstructor)

Artifact removal architecture.

Transforms a denoiser $\phi$ into a reconstruction network $R$ by doing

- Adjoint: $\inversef{y}{A}=\phi(A^{\top}y)$ with `mode='adjoint'`.
- Pseudoinverse: $\inversef{y}{A}=\phi(A^{\dagger}y)$ with `mode='pinv'`.
- Direct: $\inversef{y}{A}=\phi(y)$ with `mode='direct'`.

#### NOTE
In the case of `mode='pinv'`, the architecture is inspired by the FBPConvNet
approach Jin *et al.*<sup>[1](#footcite-jin2017deep)</sup> where a deep network $\phi$
is used to improve the filtered back projection $A^{\dagger}y$.

* **Parameters:**
  * **backbone_net** ([*deepinv.models.Denoiser*](https://deepinv.org/api/stubs/deepinv.models.Denoiser.html.md#deepinv.models.Denoiser) *,* [*torch.nn.Module*](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html#torch.nn.Module)) – Base denoiser network $\phi$
    (see [Denoisers](https://deepinv.org/user_guide/reconstruction/denoisers.html.md#denoisers) for available architectures).
  * **mode** ([*str*](https://docs.python.org/3.12/library/stdtypes.html#str)) – Reconstruction mode. Options are ‘direct’, ‘adjoint’ or ‘pinv’.
  * **device** ([*torch.device*](https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch.device)) – cpu or gpu.

* **References:**

* <a id='footcite-jin2017deep'>**[1]**</a> Kyong Hwan Jin, Michael T McCann, Emmanuel Froustey, and Michael Unser. Deep convolutional neural network for inverse problems in imaging. *IEEE transactions on image processing*, 26(9):4509–4522, 2017.

#### backbone_inference(tensor_in, physics, y, \*\*kwargs)

Perform inference on the backbone network.

By default, treats backbone network as a denoiser.
Override for different inference e.g. for an unrolled network.

* **Parameters:**
  * **tensor_in** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input tensor as dictated by ArtifactRemoval mode
  * **physics** ([*Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – forward physics
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – input measurements y
* **Returns:**
  reconstructed image
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

#### forward(y, physics, \*\*kwargs)

Reconstructs a signal estimate from measurements y

* **Parameters:**
  * **y** ([*torch.Tensor*](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)) – measurements
  * **physics** ([*deepinv.physics.Physics*](https://deepinv.org/api/stubs/deepinv.physics.Physics.html.md#deepinv.physics.Physics)) – forward operator
  * **kwargs** ([*dict*](https://docs.python.org/3.12/library/stdtypes.html#dict)) – additional keyword arguments for the backbone network.
* **Returns:**
  reconstructed image
* **Return type:**
  [torch.Tensor](https://docs.pytorch.org/docs/stable/tensors.html#torch.Tensor)

<a id="sphx-glr-backref-deepinv-models-artifactremoval"></a>

## Examples using `ArtifactRemoval`:

<!-- thumbnail-parent-div-open -->
<!-- thumbnail-parent-div-close -->
