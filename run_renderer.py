import jax.numpy as jnp
from renderer import render_image_jit
from opt import optimisation_loop


def main() -> None:
    width = 800
    height = 450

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


if __name__ == "__main__":
    main()
