import jax.numpy as jnp
from geometry import ray_sphere_intersection
from utils import normalise

def ray_colour(ray_origin, ray_direction, sphere_centre, radius):
    hit, t, p, normal = ray_sphere_intersection(ray_origin, ray_direction, sphere_centre, radius) 
    
    # hit colour
    sphere_colour = 0.5 * (normal + jnp.ones(3))

    # sky colour
    unit_direction = normalise(ray_direction)
    a = 0.5 * (unit_direction[1] + 1.0)

    sphere_colour = jnp.clip(sphere_colour, 0.0, 1.0)

    sky_colour = (1.0 - a) * jnp.ones(3) + a * jnp.array([0.3, 0.7, 1.0])

    return jnp.where(hit, sphere_colour, sky_colour)
