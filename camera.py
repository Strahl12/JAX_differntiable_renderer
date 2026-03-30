import jax.numpy as jnp
from jax import random
from utils import normalise, random_in_unit_disk_jax
from jaxtyping import Float, Array

CameraParams = tuple[int, int, float, Float[Array, "3"], Float[Array, "3"],Float[Array, "3"],Float[Array, "3"],Float[Array, "3"],Float[Array, "3"]]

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

def create_positionable_camera(image_width: int, image_height: int, vfov: float, lookfrom: Float[Array, "3"], lookat: Float[Array, "3"], oritentation: Float[Array, "3"], defocus_angle: float, focus_dist: float) -> CameraParams:
    """
        Create a variable camera. 

        Args:
            vfov: float - vertical field of view (degrees)
            lookfrom: Float[Array, "3"] - the camera's position in the scene. 
            lookat: Float[Array, "3"] - the point at which the camera is looking. `lookat - lookfrom` becomes the cameras forward diection 
            orientation: Float[Array, "3"] - sets the orientation for the camera 
            defocus_angle: float - angular size of aperture. 0 = perfect pinhole model 
            focus_dist: float - distance along forward axis to the focal plane

        Returns:
            CameraParams
    """

    aspect_ratio = image_width / image_height

    forward_direction = lookfrom - lookat
    focal_length = jnp.linalg.norm(forward_direction)
    theta = jnp.deg2rad(vfov)
    h = jnp.tan(theta/2)
    viewport_height = 2.0 * h * focus_dist 
    viewport_width = viewport_height * aspect_ratio

    camera_centre = lookfrom 

    w = normalise(forward_direction)
    u = normalise(jnp.cross(oritentation, w))
    v = jnp.cross(w, u)

    viewport_u = viewport_width * u 
    viewport_v = viewport_height * -v 

    pixel_delta_u = viewport_u / image_width 
    pixel_delta_v = viewport_v / image_height

    viewport_upper_left = (
            camera_centre - focus_dist * w - viewport_u/2.0 - viewport_v/2.0
            )
    pixel00_loc = viewport_upper_left + 0.5 * (pixel_delta_u + pixel_delta_v)

    # Calculate camera defocus disk basis vectors 
    defocus_radius = focus_dist * jnp.tan(jnp.deg2rad(defocus_angle / 2))
    defocus_disk_u = u * defocus_radius 
    defocus_disk_v = v * defocus_radius

    return image_width, image_height, aspect_ratio, camera_centre, pixel00_loc, pixel_delta_u, pixel_delta_v, defocus_disk_u, defocus_disk_v


def defocus_disk_sample(key, camera_centre, defocus_disk_u, defocus_disk_v):
    """
        Randomly sample a point in the camera defocus disk
    """
    p = random_in_unit_disk_jax(key)
    return camera_centre + p[0] * defocus_disk_u + p[1] * defocus_disk_v


def camera_get_ray_antialiased(i: int, j:int, image_width: int, image_height: int, vfov: float, lookfrom: Float[Array, "3"], lookat: Float[Array, "3"], oritentation: Float[Array, "3"], defocus_angle: float, focus_dist: float, rng_key):

    _, _, _, camera_centre, pixel00_loc, pixel_delta_u, pixel_delta_v, defocus_disk_u, defocus_disk_v = create_positionable_camera(image_width, image_height, vfov, lookfrom, lookat, oritentation, defocus_angle, focus_dist)

    key, subkey1, subkey2 = random.split(rng_key, 3)

    offset_u, offset_v = random.uniform(subkey1, (2,), minval=-0.5, maxval=0.5)
    pixel_centre = pixel00_loc + ((i + offset_u) * pixel_delta_u) + ((j + offset_v) * pixel_delta_v)

    ray_origin = jnp.where(defocus_angle <= 0, camera_centre, defocus_disk_sample(subkey2, camera_centre, defocus_disk_u, defocus_disk_v))
    ray_direction = normalise(pixel_centre - ray_origin)

    return ray_origin, ray_direction


