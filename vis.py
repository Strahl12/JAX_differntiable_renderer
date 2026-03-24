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


def save_optimisation_video(
    image_frames: list,
    losses: list,
    target_image: np.ndarray,
    output_path: str = "optimisation.mp4",
    fps: int = 5,
) -> None:
    """Save optimisation frames as an MP4 video.

    Each video frame shows three panels:
        left  — current rendered image
        centre — target image
        right  — L2 loss curve up to that step

    Requires ffmpeg on PATH (e.g. ``brew install ffmpeg`` on macOS).

    Args:
        image_frames: list of np.ndarray of shape (H, W, 3), one per step
            (including the initial frame before any gradient steps).
        losses: list of float loss values, one per gradient step
            (length = len(image_frames) - 1).
        target_image: np.ndarray of shape (H, W, 3).
        output_path: file path for the output MP4.
        fps: frames per second.
    """
    import matplotlib.animation as animation

    n_frames = len(image_frames)

    fig, (ax_cur, ax_tgt, ax_loss) = plt.subplots(1, 3, figsize=(15, 4))

    ax_tgt.imshow(to_displayable(np.array(target_image)))
    ax_tgt.set_title("Target")
    ax_tgt.axis("off")

    im = ax_cur.imshow(to_displayable(image_frames[0]))
    cur_title = ax_cur.set_title("Step 0 (init)")
    ax_cur.axis("off")

    max_loss = max(losses) if losses else 1.0
    ax_loss.set_xlim(0, max(len(losses), 1))
    ax_loss.set_ylim(0, max_loss * 1.1)
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("L2 Loss")
    ax_loss.set_title("Loss")
    (loss_line,) = ax_loss.plot([], [], "b-", linewidth=2)

    plt.tight_layout()

    def _update(frame_idx):
        im.set_data(to_displayable(image_frames[frame_idx]))
        if frame_idx == 0:
            cur_title.set_text("Step 0 (init)")
        else:
            cur_title.set_text(f"Step {frame_idx}  |  loss = {losses[frame_idx - 1]:.5f}")
            loss_line.set_data(range(1, frame_idx + 1), losses[:frame_idx])
        return [im, cur_title, loss_line]

    anim = animation.FuncAnimation(fig, _update, frames=n_frames, blit=False)
    writer = animation.FFMpegWriter(fps=fps)
    anim.save(output_path, writer=writer)
    plt.close(fig)
    print(f"Saved optimisation video to {output_path}")
