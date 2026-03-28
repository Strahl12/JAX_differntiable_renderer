from jax import random
import jax.numpy as jnp
from geometry import ray_sphere_intersection, scene_intersection
from utils import normalise, random_unit_vector_jax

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

def ray_colour_diffuse(ray_origin, ray_direction, centres, radii, material_ids, material_albedos, rng_key, depth=0, max_depth=8):
    """
        Recusrively trace rays with diffuse (Lambertian) material scattering
    """
    if depth >= max_depth: 
        return jnp.array([0.0, 0.0, 0.0])
   
    hit, t, p, normal, material_id = scene_intersection(ray_origin, ray_direction, centres, radii, material_ids)
    albedo = material_albedos[material_id]

    # Diffuse scattering 
    key, subkey = random.split(rng_key)
    scatter_direction = normalise(normal + random_unit_vector_jax(subkey))

    # Recursive bounce 
    bounced_colour = ray_colour_diffuse(
            p + 0.001 * normal, 
            scatter_direction, centres, radii, material_ids, material_albedos, key, 
            depth + 1, 
            max_depth
           )

    # Sky colour 
    unit_direction = normalise(ray_direction)
    a = 0.5 * (unit_direction[1] + 1.0)
    sky_colour = (1.0 - a) * jnp.ones(3) + a * jnp.array([0.5, 0.7, 1.0])

    sphere_colour = albedo * bounced_colour

    return jnp.where(hit, sphere_colour, sky_colour)
