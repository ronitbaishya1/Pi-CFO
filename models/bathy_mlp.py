"""Plain dense, bathymetry-conditioned baseline for fixed-grid CFO."""

import jax.numpy as jnp
from flax import linen as nn

from models.mlp import SimpleMLP


class BathyMLP2d(nn.Module):
    """Map the full state, scalar time, and raw bed to a state derivative."""

    num_blocks: int = 4
    hidden_width: int = 128

    @nn.compact
    def __call__(self, x, t=None, c=None):
        if c is None:
            raise ValueError("BathyMLP2d requires the raw bathymetry field.")
        if c.ndim == 3:
            c = c[..., None]
        if c.shape != (*x.shape[:3], 1):
            raise ValueError("Bathymetry must have one scalar value per state cell.")

        batch = x.shape[0]
        if t is not None:
            t = jnp.broadcast_to(jnp.asarray(t).reshape(-1), (batch,))

        state = x.reshape(batch, -1)
        vector_field = SimpleMLP(
            hidden_dims=(self.hidden_width,) * self.num_blocks,
            time_embed_L=0,
            residual=False,
            use_condition=True,
            output_dim=state.shape[-1],
        )(state, t, c.reshape(batch, -1))
        return vector_field.reshape(x.shape)
