from jax import jit, vmap
import numpy as np
import jax.numpy as jnp
from camera import camera_get_ray
from shaders import ray_colour


def trace_pixel(i, j, image_width, image_height, sphere_centre, sphere_radius):
    """Cast a ray through pixel (i,j) and returns its colour"""
    ray_origin, ray_direction = camera_get_ray(i, j, image_width, image_height)
    return ray_colour(ray_origin, ray_direction, sphere_centre, sphere_radius)

trace_pixel_jit = jit(trace_pixel, static_argnums=(2, 3))

def render_image(width, height, sphere_centre, sphere_radius):
    """Render all pixels at once"""
    x_coords, y_coords = jnp.meshgrid(jnp.arange(width), jnp.arange(height))

    trace_all_pixels = vmap(trace_pixel_jit, in_axes=(0, 0, None, None, None, None))
    colours_flat = trace_all_pixels(x_coords.flatten(), y_coords.flatten(), width, height, sphere_centre, sphere_radius)

    return colours_flat.reshape(height, width, 3)

render_image_jit = jit(render_image, static_argnums=(0, 1))

def render_image_slow(width, height, sphere_centre, sphere_radius):
    """Slow non-mapped version with python loops"""
    image = np.zeros((height, width, 3))

    for y in range(height):
        for x in range(width):
            colour = trace_pixel(x, y, width, height, sphere_centre, sphere_radius)
            image[y, x] = colour

    return image
