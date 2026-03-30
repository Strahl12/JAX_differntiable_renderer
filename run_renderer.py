import jax.numpy as jnp
from renderer import render_image_jit, create_diffuse_scene, render_scene_jit, render_scene_antialiased_jit
from opt import optimisation_loop
from vis import show_render


def main() -> None:

    params = {
        "centre": jnp.array([0.2, -0.1, -1.5], dtype=jnp.float32),
        "radius": jnp.array(0.25, dtype=jnp.float32),
    }

    target_centre = jnp.array([0.0, 0.0, -1.2], dtype=jnp.float32)
    target_radius = jnp.array(0.45, dtype=jnp.float32)
    target_image = render_image_jit(width, height, target_centre, target_radius)

    def render_from_params(params):
        return render_image_jit(width, height, params["centre"], params["radius"])

    optimisation_loop(target_image, params, render_from_params, 500, True)


def main():
    width = 400
    height = 225

    centers, radii, material_ids, material_albedos = create_diffuse_scene()

    lookfrom = jnp.array([-2.0, 2.0, 1.0])
    lookat   = jnp.array([0.0, 0.0, -1.0])
    orientation = jnp.array([0.0, 1.0, 0.0])
    vfov = 60.0
    defocus_angle = 0.0
    focus_dist = 1.0

    scene = render_scene_antialiased_jit(
        width, height, vfov, lookfrom, lookat, orientation,
        defocus_angle, focus_dist,
        centers, radii, material_ids, material_albedos,
        samples_per_pixel=100
    )
    show_render(scene)

if __name__ == "__main__":
    main()
