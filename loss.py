import jax.numpy as jnp

def lossl2(params, target_image):
    pred_image = render_from_params(params)
    return jnp.mean((pred_image - target_image)**2)

