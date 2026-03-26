from jax import random 
import jax.numpy as jnp

def normalise(v, eps=1e-8):
    norm = jnp.linalg.norm(v)
    return v / jnp.maximum(norm, eps)

def random_unit_vector_jax(key):
    """Generate a random unit 3-vector"""
    norm_vec = random.normal(key, (3,))
    return normalise(norm_vec)
