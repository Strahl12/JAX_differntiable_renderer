import jax.numpy as jnp

def normalise(v, eps=1e-8):
    norm = jnp.linalg.norm(v)
    return v / jnp.maximum(norm, eps)

