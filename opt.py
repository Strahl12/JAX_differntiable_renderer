import numpy as np
from jax import value_and_grad
from loss import lossl2
from vis import show_render, save_optimisation_video


def update(params, render_fn, target_image, lr=0.1):
    def loss_fn(params):
        return l2(target_image, render_fn(params))

    loss, grads = value_and_grad(loss_fn)(params)
    updated_params = {
        "centre": params["centre"] - lr * grads["centre"],
        "radius": params["radius"] - lr * grads["radius"],
    }
    print(updated_params)
    return updated_params, loss


def optimisation_loop(target_image, params, render_fn, iterations, vis=False):
    prev_loss = float('inf')
    losses = []
    image_frames = [np.array(render_fn(params))] if vis else []

    i = 0
    while i < iterations:
        new_params, new_loss = update(params, render_fn, target_image)
        new_loss = float(new_loss)

        if new_loss > prev_loss:
            print(f"Loss increased ({prev_loss:.6f} -> {new_loss:.6f}), stopping early at step {i}")
            break

        params = new_params
        prev_loss = new_loss
        losses.append(new_loss)
        if vis:
            image_frames.append(np.array(render_fn(params)))
        i += 1

    if vis:
        show_render(np.array(render_fn(params)))
        save_optimisation_video(image_frames, losses, target_image)
