from jax import jit, vmap, random
import numpy as np
import jax.numpy as jnp
from camera import camera_get_ray, camera_get_ray_antialiased
from shaders import ray_colour, ray_colour_diffuse


def trace_pixel(i, j, image_width, image_height, sphere_centre, sphere_radius):
    """Cast a ray through pixel (i,j) and returns its colour"""
    ray_origin, ray_direction = camera_get_ray(i, j, image_width, image_height)
    return ray_colour(ray_origin, ray_direction, sphere_centre, sphere_radius)

trace_pixel_jit = jit(trace_pixel, static_argnums=(2, 3))

def trace_pixel_antialiased(i, j, image_width, image_height, vfov, lookfrom, lookat, orientation, defocus_angle, focus_dist, centres, radii, material_ids, material_albedos, rng_key, samples_per_pixel):
    """
        Trace a pixel with multiple samples for anti-aliasing
    """

    # Generate keys for each sample
    sample_keys = random.split(rng_key, samples_per_pixel * 2)
    camera_keys = sample_keys[:samples_per_pixel]
    ray_keys = sample_keys[samples_per_pixel:]

    def trace_single_sample(camera_key, ray_key):
        ray_origin, ray_direction = camera_get_ray_antialiased(i, j, image_width, image_height, vfov, lookfrom, lookat, orientation, defocus_angle, focus_dist, camera_key)
        return ray_colour_diffuse(ray_origin, ray_direction, centres, radii, material_ids, material_albedos, ray_key)

    # Vectorise over all samples
    trace_samples = vmap(trace_single_sample)
    sample_colours = trace_samples(camera_keys, ray_keys)

    return jnp.mean(sample_colours, axis=0)

def render_image(width, height, sphere_centre, sphere_radius):
    """Render all pixels at once"""
    x_coords, y_coords = jnp.meshgrid(jnp.arange(width), jnp.arange(height))

    trace_all_pixels = vmap(trace_pixel_jit, in_axes=(0, 0, None, None, None, None))
    colours_flat = trace_all_pixels(x_coords.flatten(), y_coords.flatten(), width, height, sphere_centre, sphere_radius)

    return colours_flat.reshape(height, width, 3)

render_image_jit = jit(render_image, static_argnums=(0, 1))

def trace_pixel_scene(i, j, image_width, image_height, centres, radii, material_ids, material_albedos, rng_key):
    """
        Cast a ray through pixel (i, j) and returns its colour using diffuse materials 
    """
    ray_origin, ray_direction = camera_get_ray(i, j, image_width, image_height) 
    return ray_colour_diffuse(ray_origin, ray_direction, centres, radii, material_ids, material_albedos, rng_key)

trace_pixel_scene_jit = jit(trace_pixel_scene, static_argnums=(2, 3))


def render_scene(width, height, centres, radii, material_ids, material_albedos, samples_per_pixel=1):
    """
        Render a complete scene formed by multiple spheres
    """
    x_coords, y_coords = jnp.meshgrid(jnp.arange(width), jnp.arange(height))
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()

    # Pixel-wise random keys 
    key = random.key(42)
    pixel_keys = random.split(key, len(x_flat))
 
    # Vectorise over all pixels 
    trace_all_pixels = vmap(trace_pixel_scene_jit, in_axes=(0, 0, None, None, None, None, None, None, 0))
 
    colours_flat = trace_all_pixels(x_flat, y_flat, width, height, centres, radii, material_ids, material_albedos, pixel_keys)
 
    return colours_flat.reshape(height, width, 3)

render_scene_jit = jit(render_scene, static_argnums=[0, 1])

def render_scene_antialiased(width, height, vfov, lookfrom, lookat, orientation, defocus_angle, focus_dist, centres, radii, material_ids, material_albedos, samples_per_pixel=1):
    """Render a scene with anti-aliasing and optional defocus blur"""
    x_coords, y_coords = jnp.meshgrid(jnp.arange(width), jnp.arange(height))
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()

    key = random.key(42)
    pixel_keys = random.split(key, len(x_flat))

    trace_all_pixels = vmap(
        lambda i, j, k: trace_pixel_antialiased(
            i, j, width, height, vfov, lookfrom, lookat, orientation,
            defocus_angle, focus_dist, centres, radii, material_ids, material_albedos,
            k, samples_per_pixel
        ),
        in_axes=(0, 0, 0)
    )

    colours_flat = trace_all_pixels(x_flat, y_flat, pixel_keys)
    return colours_flat.reshape(height, width, 3)

render_scene_antialiased_jit = jit(render_scene_antialiased, static_argnums=[0, 1, 12])

def create_diffuse_scene():
    """Scene with diffuse materials"""
    centers = jnp.array([
        [0.0, 0.0, -1.0],      # Center sphere
        [0.0, -100.5, -1.0]    # Ground sphere
    ])
    radii = jnp.array([0.5, 100.0])
    material_ids = jnp.array([0, 1])

    material_albedos = jnp.array([
        [0.7, 0.3, 0.3],  # Material 0: red diffuse
        [0.5, 0.8, 0.3]   # Material 1: green diffuse
    ])

    return centers, radii, material_ids, material_albedos


