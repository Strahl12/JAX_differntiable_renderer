import jax.numpy as jnp

def l2(target_image, image):
    """Calculate the l2 loss between target image and input image and return a scalar"""
    diff = target_image - image 
    l2 = jnp.linalg.norm(diff)
    l2_sq = jnp.sum(diff**2)
    mse = jnp.mean(diff**2)
    return mse


def lossl2(params, target_image):
    pred_image = render_from_params(params)
    return jnp.mean((pred_image - target_image)**2)

