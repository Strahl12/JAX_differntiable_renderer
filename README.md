# JAX Ray Tracer

A physically-based ray tracer implemented in JAX, following the [Ray Tracing in One Weekend](https://raytracing.github.io/) series. Built with JAX's `vmap` and `jit` for GPU-accelerated parallel rendering, and `grad` for differentiable rendering.

## Features

### Ray Tracing
- Ray-sphere intersection with numerically stable quadratic solver
- Multi-sphere scene intersection — all spheres tested in parallel via `vmap`, closest hit selected
- Lambertian (diffuse) material scattering with recursive ray bouncing (configurable max depth)
- Sky colour background with gradient fallback on missed rays

### Camera
- Fixed pinhole camera
- Positionable camera with arbitrary `lookfrom`, `lookat`, and orientation, vertical field of view (`vfov`), and depth-of-field via defocus blur (`defocus_angle`, `focus_dist`)

### Rendering
- Per-pixel random keys for independent noise across the image
- Full scene rendered in a single `vmap` pass over all pixels
- JIT-compiled render pipeline

### Differentiable Rendering
- Gradient-based optimisation of scene parameters (sphere position, radius) via JAX `grad`
- L2 loss between rendered and target image
- Optimisation loop with visualisation output saved as MP4

## Structure

```
camera.py       — camera setup and ray generation
geometry.py     — ray-sphere intersection, scene intersection
shaders.py      — surface shading, Lambertian diffuse
renderer.py     — pixel tracing, scene rendering, scene definition
run_renderer.py — entry point
utils.py        — vector utilities, random sampling
vis.py          — image display, optimisation video export
opt.py          — gradient-based optimisation loop
loss.py         — loss functions
```

## Installation

```bash
pip install -r requirments.txt
```

## Usage

```bash
python run_renderer.py
```

## References

- [Ray Tracing in One Weekend](https://raytracing.github.io/books/RayTracingInOneWeekend.html)
- [JAX Ray Tracer — Kaylee George](https://kayleegeorge.github.io/blog/jax-ray-tracer/)
