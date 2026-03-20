import jax.numpy as jnp 

def create_camera(image_width, image_height):
    """Set up a simple camera"""
    aspect_ratio = image_width / image_height 

    # viewport dimensions 
    focal_length = 1.0
    viewport_height = 2.0
    viewport_width = viewport_height * (aspect_ratio)
    cam_centre = jnp.zeros(3)

    # viewport vectors
    viewport_u = jnp.array([viewport_width, 0, 0]) # right edge 
    viewport_v = jnp.array([0, -viewport_height, 0]) # down edge 

    # delta vectors from pixel to pixel 
    pixel_delta_u = viewport_u / image_width
    pixel_delta_v = viewport_v / image_height

    # upper left and centre pixels 
    viewport_upper_left = (
            cam_centre - jnp.array([0, 0, focal_length]) - viewport_u/2 - viewport_v/2
            )
    pixel_00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v)

    return image_width, image_height, aspect_ratio, cam_centre, pixel_00_loc, pixel_delta_u, pixel_delta_v
