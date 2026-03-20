import jax.numpy as jnp
from utils import normalise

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

def camera_get_ray(i, j, image_width, image_height):
    """Generate a ray from camera through pixel (i, j)"""
    _, _, _, cam_centre, pixel_00_loc, pixel_delta_u, pixel_delta_v = create_camera(image_width, image_height)

    pixel_centre = pixel_00_loc + (i * pixel_delta_u) + (j * pixel_delta_v)
    ray_direction = normalise(pixel_centre - cam_centre)
    return cam_centre, ray_direction

def main():
    print(camera_get_ray(1, 1, 128, 128))

if __name__ == "__main__":
    main()
