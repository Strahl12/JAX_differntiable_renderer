import jax 
import jax.numpy as jnp 
import numpy as np 
import matplotlib.pyplot as plt 
from jax import jit, vmap, grad 
import time 
from jaxtyping import Float, Array, Scalar
from utils import random_in_unit_disk_jax

VecN = Float[Array, "N"]

def ray(origin: VecN, direction: VecN, t: Scalar) -> VecN:
    """Returns the point at parameter t along the ray"""
    return origin + t * direction

def ray_sphere_intersection(ray_origin: VecN, ray_direction: VecN, sphere_centre: VecN, radius: Scalar):
    """ If and where a ray intersects a sphere"""

    oc = sphere_centre - ray_origin

    a = jnp.dot(ray_direction, ray_direction)
    h = jnp.dot(ray_direction, oc) 
    c = jnp.dot(oc, oc) - radius**2

    delta = h**2 - a * c

    hit = delta >= 0 

    sqrt_d = jnp.sqrt(jnp.maximum(delta, 1e-7))
    root_near = (h - sqrt_d) / a
    root_far = (h + sqrt_d) / a

    # Choose the closest positive root 
    t = jnp.where(
            root_near > 0, 
            root_near, 
            jnp.where(root_far >0, root_far, jnp.inf)
        )
    t = jnp.where(hit, t, jnp.inf)
    safe_t = jnp.where(hit, t, 0.0)  # avoid inf * 0 = NaN in backprop
    p = ray(ray_origin, ray_direction, safe_t)
    outward_unit_n = (p - sphere_centre) / radius
    
    return hit, t, p, outward_unit_n 

def scene_intersection(ray_origin, ray_direction, centres, radii, material_ids): 
    """Test ray intersection against all spheres, simulatenously.
        centres and radii define N spheres - these define the geometry for the scene. A single ray is shot into the scene. We get back all intersection results for the N spheres, and take the 'closest' to the ray origin
    """
    intersect_all = vmap(ray_sphere_intersection, in_axes=(None, None, 0, 0))
    hits, ts, hit_points, normals = intersect_all(
            ray_origin, ray_direction, centres, radii
            )

    # Find closest valid hit (smallest positive t value)
    valid_ts = jnp.where(hits, ts, jnp.inf)
    closest_idx = jnp.argmin(valid_ts)

    t = valid_ts[closest_idx]
    p = hit_points[closest_idx]
    normal = normals[closest_idx]
    material_id = material_ids[closest_idx]
    hit = jnp.isfinite(t)

    return hit, t, p, normal, material_id

def main():
    ray_origin = jnp.array([0.0, 0.0, 0.0])
    ray_direction = jnp.array([0.0, 0.0, -1.0])
    sphere_centre = jnp.array([0.0, 0.0, 0.0])
    sphere_radius = 1.0
    print(ray_sphere_intersection(ray_origin, ray_direction, sphere_centre, sphere_radius))


if __name__ == "__main__":
    main()


