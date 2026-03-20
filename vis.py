import time

import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt


def to_displayable(image: np.ndarray) -> np.ndarray:
    """Prepare a rendered image for display.

    Args:
        image: Array of shape (height, width, 3), usually float.

    Returns:
        Float array of shape (height, width, 3) clipped to [0, 1].
    """
    image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(image, 0.0, 1.0)


def show_render(image: np.ndarray) -> None:
    """Display an RGB image in a matplotlib window.

    Args:
        image: Float RGB image of shape (height, width, 3).

    Returns:
        None
    """
    plt.figure()
    plt.imshow(to_displayable(image))
    plt.axis("off")
    plt.tight_layout()
    plt.show()
