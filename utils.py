import jax
from jax import random
import jax.numpy as jnp

def normalise(v, eps=1e-8):
    norm = jnp.linalg.norm(v)
    return v / jnp.maximum(norm, eps)

def random_unit_vector_jax(key):
    """Generate a random unit 3-vector"""
    norm_vec = random.normal(key, (3,))
    return normalise(norm_vec)

def random_in_unit_disk_jax(key):
    """
        Fixed random point sampled from the unit disk in R3. Returned
        in Cartesian form. 
    """
    key, subkey = jax.random.split(key, 2)
    angle = jax.random.uniform(key, minval=0.0, maxval=2.0 * jnp.pi)
    r = jnp.sqrt(jax.random.uniform(subkey, minval=0.0, maxval=1.0))

    x = r * jnp.cos(angle)
    y = r * jnp.sin(angle)

    return jnp.array([x, y, 0.0])

