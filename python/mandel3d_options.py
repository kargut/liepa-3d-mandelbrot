"""3D Mandelbrot experiment: the "nearly length-squaring" options.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - t*y,  yz = 0
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

t = 0 squares lengths exactly (classic set spun around the c1 axis).
Larger t bends the shape and breaks the length rule more and more.

For each t the script prints a length check and an angle check,
then draws three slices through the 3D set.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 400        # pixels per side of each slice
MAX_ITER = 80     # iterations before a point counts as "inside"
ESCAPE = 8.0      # escape radius

T_VALUES = [0.0, 0.1, 0.3, 1.0]   # one row per value of t

# Slices through the 3D space of c = (c1, c2, c3).
# Each entry: title, which two axes vary (0=c1, 1=c2, 2=c3), fixed axis value.
SLICES = [
    ("c1-c3 plane, c2 = 0",    (0, 2), 0.0),
    ("c2-c3 plane, c1 = -0.5", (1, 2), -0.5),
    ("c2-c3 plane, c1 = -1.0", (1, 2), -1.0),
]
RANGES = [(-2.2, 1.2), (-1.3, 1.3), (-1.3, 1.3)]   # view range for c1, c2, c3


def square(a, b, c, t):
    """The square of (a, b, c) under the multiplication table."""
    return a * a - b * b - c * c, 2 * a * b - t * c * c, 2 * a * c


def checks(t, samples=200_000):
    """Length and angle behavior of squaring, measured on random unit vectors."""
    rng = np.random.default_rng(0)
    p = rng.normal(size=(samples, 3))
    p /= np.linalg.norm(p, axis=1)[:, None]
    a, b, c = p.T

    # Length check: exact rule would give 1 for every unit vector.
    lengths = np.sqrt(sum(part ** 2 for part in square(a, b, c, t)))

    # Angle check: how unevenly squaring stretches the neighborhood of p.
    # 1 means angles are preserved (as in 2D); larger means more distortion.
    zero = np.zeros_like(a)
    jacobian = 2 * np.stack([
        np.stack([a, -b, -c], axis=1),
        np.stack([b, a, -t * c], axis=1),
        np.stack([c, zero, a], axis=1),
    ], axis=1)
    stretch = np.linalg.svd(jacobian, compute_uv=False)
    distortion = stretch[:, 0] / np.maximum(stretch[:, 2], 1e-12)
    return lengths.min(), lengths.max(), np.median(distortion)


def escape_time(c1, c2, c3, t):
    """Number of steps until each point escapes (MAX_ITER = never escaped)."""
    a = np.zeros_like(c1)
    b = np.zeros_like(c1)
    c = np.zeros_like(c1)
    steps = np.full(c1.shape, MAX_ITER)
    alive = np.ones(c1.shape, dtype=bool)
    for i in range(MAX_ITER):
        sa, sb, sc = square(a, b, c, t)
        a, b, c = sa + c1, sb + c2, sc + c3
        escaped = alive & (a * a + b * b + c * c > ESCAPE ** 2)
        steps[escaped] = i
        alive &= ~escaped
        a[~alive] = b[~alive] = c[~alive] = 0.0   # stop escaped points overflowing
    return steps


def render_slice(axes, fixed_value, t):
    u_axis, v_axis = axes
    u = np.linspace(*RANGES[u_axis], SIZE)
    v = np.linspace(*RANGES[v_axis], SIZE)
    grid_u, grid_v = np.meshgrid(u, v)
    coords = [np.full_like(grid_u, fixed_value) for _ in range(3)]
    coords[u_axis], coords[v_axis] = grid_u, grid_v
    return escape_time(*coords, t)


print("   t   shortest  longest  ratio   angle distortion (median, 1 = none)")
for t in T_VALUES:
    low, high, distortion = checks(t)
    print(f"{t:4.1f}   {low:7.3f}  {high:7.3f}  {high / low:5.2f}   {distortion:5.2f}")

fig, plots = plt.subplots(len(T_VALUES), len(SLICES),
                          figsize=(4 * len(SLICES), 4 * len(T_VALUES)),
                          squeeze=False)
for row, t in enumerate(T_VALUES):
    for col, (title, axes, fixed) in enumerate(SLICES):
        image = render_slice(axes, fixed, t)
        extent = [*RANGES[axes[0]], *RANGES[axes[1]]]
        plot = plots[row][col]
        plot.imshow(np.sqrt(image / MAX_ITER), origin="lower", extent=extent,
                    cmap="magma", aspect="auto", vmin=0, vmax=1)
        plot.set_title(f"t = {t}\n{title}", fontsize=9)
        plot.set_xlabel(f"c{axes[0] + 1}")
        plot.set_ylabel(f"c{axes[1] + 1}")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_options.png", dpi=110)
print("Saved", OUTPUT / "mandel3d_options.png")
plt.show()
