"""3D Mandelbrot experiment, sphere view.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -y,  yz = alpha*y + beta*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Two ways of squaring are compared:
  plain     - the multiplication table as it is
  rescaled  - direction from the table, length forced to |p|^2

Each picture is a sphere of points c at a fixed distance from the origin,
colored by how fast the iteration escapes (brightest = never escapes).
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 400        # pixels per side of each sphere
MAX_ITER = 60     # iterations before a point counts as "inside"
ESCAPE = 8.0      # escape radius (2 would be enough for the rescaled rule)

# One row per variant: (alpha, beta, rescale)
VARIANTS = [
    (0.0, 0.0, False),
    (0.0, 0.0, True),
    (0.707, 0.707, False),
    (0.707, 0.707, True),
]
RADII = [0.4, 0.6, 0.8, 1.0]   # sphere radii, one column each

# Camera direction in degrees. YAW turns around the c3 axis, PITCH tilts up.
# YAW = -90, PITCH = 0 looks along the c2 axis: c1 to the right, c3 up.
YAW = -70
PITCH = 25


def escape_time(c1, c2, c3, alpha, beta, rescale):
    """Number of steps until each point escapes (MAX_ITER = never escaped)."""
    a = np.zeros_like(c1)
    b = np.zeros_like(c1)
    c = np.zeros_like(c1)
    steps = np.full(c1.shape, MAX_ITER)
    alive = np.ones(c1.shape, dtype=bool)
    for i in range(MAX_ITER):
        # the square of (a, b, c) according to the multiplication table
        sa = a * a - b * b
        sb = 2 * a * b - c * c + 2 * b * c * alpha
        sc = 2 * a * c + 2 * b * c * beta
        if rescale:
            # keep the direction, force the length to be |p|^2
            wanted = a * a + b * b + c * c
            actual = np.sqrt(sa * sa + sb * sb + sc * sc)
            scale = np.divide(wanted, actual, out=np.zeros_like(actual), where=actual > 0)
            sa, sb, sc = sa * scale, sb * scale, sc * scale
        a, b, c = sa + c1, sb + c2, sc + c3

        escaped = alive & (a * a + b * b + c * c > ESCAPE ** 2)
        steps[escaped] = i
        alive &= ~escaped
        a[~alive] = b[~alive] = c[~alive] = 0.0   # stop escaped points overflowing
    return steps


def render_sphere(radius, alpha, beta, rescale):
    """RGBA image of the visible half of the sphere, with simple shading."""
    u, v = np.meshgrid(np.linspace(-1, 1, SIZE), np.linspace(-1, 1, SIZE))
    on_disc = u * u + v * v <= 1
    w = np.sqrt(np.where(on_disc, 1 - u * u - v * v, 0))   # height towards the camera

    yaw, pitch = np.radians(YAW), np.radians(PITCH)
    toward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    up = np.cross(toward, right)

    c1, c2, c3 = (radius * (u * right[k] + v * up[k] + w * toward[k]) for k in range(3))
    steps = escape_time(c1, c2, c3, alpha, beta, rescale)

    image = plt.cm.magma(np.sqrt(steps / MAX_ITER))   # sqrt brightens the slow-escape bands
    image[..., :3] *= (0.45 + 0.55 * w)[..., None]   # darker towards the edge
    image[..., 3] = on_disc                           # transparent outside the sphere
    return image


fig, plots = plt.subplots(len(VARIANTS), len(RADII),
                          figsize=(3.5 * len(RADII), 3.7 * len(VARIANTS)),
                          squeeze=False)
for row, (alpha, beta, rescale) in enumerate(VARIANTS):
    kind = "rescaled" if rescale else "plain"
    for col, radius in enumerate(RADII):
        plot = plots[row][col]
        plot.imshow(render_sphere(radius, alpha, beta, rescale), origin="lower")
        plot.set_title(f"{kind}, alpha={alpha}, beta={beta}\nradius = {radius}", fontsize=9)
        plot.axis("off")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_spheres.png", dpi=110)
print("Saved", OUTPUT / "mandel3d_spheres.png")
plt.show()
