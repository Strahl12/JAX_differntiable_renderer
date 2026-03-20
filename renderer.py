from jax import jit, vmap
import numpy as np 
import jax.numpy as jnp 
from camera import camera_get_ray
from shaders import ray_colour
from vis import show_render
import time 
import matplotlib.pyplot as plt

def trace_pixel(i, j, image_width, image_height, sphere_centre, sphere_radius):
    """Cast a ray through pixel (i,j) and returns its colour"""
    ray_origin, ray_direction = camera_get_ray(i, j, image_width, image_height)
    return ray_colour(ray_origin, ray_direction, sphere_centre, sphere_radius)

trace_pixel_jit = jit(trace_pixel, static_argnums=(2, 3)) # height / width are both static 

def render_image(width, height, sphere_centre, sphere_radius):
    """Render all pixels at once"""
    # Create coordinate lattice describing all pixels 
    x_coords, y_coords = jnp.meshgrid(jnp.arange(width), jnp.arange(height))

    # Vectorise over all pixels at once 
    trace_all_pixels = vmap(trace_pixel_jit, in_axes=(0, 0, None, None, None, None))
    colours_flat = trace_all_pixels(x_coords.flatten(), y_coords.flatten(), width, height, sphere_centre, sphere_radius)

    return colours_flat.reshape(height, width, 3)

# JIT the entire pipeline 
render_image_jit = jit(render_image, static_argnums=(0, 1))

def render_image_slow(width, height, sphere_centre, sphere_radius):
    """Slow non-mapped version with python loops"""
    image = np.zeros((height, width, 3))

    for y in range(height):
        for x in range(width):
            colour = trace_pixel(x, y, width, height, sphere_centre, sphere_radius)
            image[y, x] = colour

    return image

def main() -> None:
    """Render a single sphere scene and display it.

    Assumes:
        render_image_jit(width, height, sphere_center, sphere_radius)
        is defined elsewhere and returns an array of shape (height, width, 3).

    Args:
        None

    Returns:
        None
    """
    width = 800
    height = 450

    sphere_center = jnp.array([0.0, 0.0, -1.0], dtype=jnp.float32)
    sphere_radius = 0.5

    t0 = time.perf_counter()
    image = render_image_jit(width, height, sphere_center, sphere_radius)
    image_np = np.array(image)
    t1 = time.perf_counter()

    print(f"Rendered image shape: {image_np.shape}")
    print(f"Render time (includes first JIT compile): {t1 - t0:.3f}s")

    show_render(image_np)


if __name__ == "__main__":
    main()

