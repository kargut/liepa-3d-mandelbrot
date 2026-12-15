"""3D Mandelbrot experiment: the set as a solid body, with a quarter cut out.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - t*y,  yz = (t/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

The camera looks at the 3D set from the front and from above. The quarter
nearest to the camera (c2 < 0 and c3 > 0) is cut out. The two flat faces
are slices through the c1 axis: the lower one is half of the slice c3 = 0,
which is the classic Mandelbrot set for every t. The shaded surface is the
outside of the body. One picture per value of t.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

WIDTH, HEIGHT = 520, 430   # pixels of each picture
PIXEL = 0.0058             # size of one pixel in units of c
DEPTH_STEPS = 340          # samples along each line of sight
MAX_ITER = 16              # iterations before a point counts as "inside"; low = smoother body
ESCAPE = 4.0               # escape radius
T_VALUES = [0.0, 0.3]      # one picture per value of t

CENTER = np.array([-0.62, 0.0, -0.12])  # the point of c-space in the middle of the picture
YAW = 25                   # camera turn around the c3 axis, in degrees
PITCH = 35                 # camera height, in degrees above the c1-c2 plane
LIGHT = np.array([-0.45, 0.55, 0.70])  # direction to the light: right, up, towards camera

BACKGROUND = "#02122b"
FACE_COLORS = ["#f7fcfa", "#cfe9e6"]   # the flat cut faces: lower (c3 = 0), upright (c2 = 0)
BODY = LinearSegmentedColormap.from_list("body", ["#052a57", "#0f8a8c", "#3cc49a", "#d5f7ec"])


def inside(c1, c2, c3, t):
    """True for every point whose sequence stays bounded for MAX_ITER steps."""
    result = np.ones(c1.size, dtype=bool)
    index = np.arange(c1.size)          # the points still being iterated
    a = np.zeros(c1.size)
    b = np.zeros(c1.size)
    c = np.zeros(c1.size)
    for _ in range(MAX_ITER):
        a, b, c = (a * a - b * b - c * c + c1,
                   2 * a * b - t * c * c + c2,
                   2 * a * c + t * b * c + c3)
        gone = a * a + b * b + c * c > ESCAPE ** 2
        if gone.any():
            result[index[gone]] = False
            keep = ~gone
            index, a, b, c, c1, c2, c3 = (v[keep] for v in (index, a, b, c, c1, c2, c3))
        if index.size == 0:
            break
    return result


def solid(points, t):
    """Inside the set AND outside the quarter that is cut out (c2 < 0 and c3 > 0)."""
    c1, c2, c3 = points.T
    worth_testing = ~((c2 < 0) & (c3 > 0)) & (c1 > -2.05) & (c1 < 0.55) & (c2 * c2 + c3 * c3 < 1.4)
    result = np.zeros(len(points), dtype=bool)
    result[worth_testing] = inside(c1[worth_testing], c2[worth_testing], c3[worth_testing], t)
    return result


def render(t):
    """RGB picture of the cut solid for one value of t."""
    yaw, pitch = np.radians(YAW), np.radians(PITCH)
    right = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    toward = np.array([np.cos(pitch) * np.sin(yaw),          # from the scene to the camera
                       -np.cos(pitch) * np.cos(yaw),
                       np.sin(pitch)])
    up = np.cross(toward, right)

    u, v = np.meshgrid((np.arange(WIDTH) - WIDTH / 2) * PIXEL,
                       (np.arange(HEIGHT) - HEIGHT / 2) * PIXEL)
    start = CENTER + u.reshape(-1, 1) * right + v.reshape(-1, 1) * up   # one line of sight per pixel

    # Walk every line of sight from the camera into the scene until it meets the solid.
    depths = np.linspace(1.7, -1.7, DEPTH_STEPS)
    near = np.full(len(start), np.nan)    # last depth in front of the surface
    far = np.full(len(start), np.nan)     # first depth inside the solid
    active = np.arange(len(start))
    for k in range(1, DEPTH_STEPS):
        found = solid(start[active] + depths[k] * toward, t)
        near[active[found]] = depths[k - 1]
        far[active[found]] = depths[k]
        active = active[~found]

    # Sharpen each meeting point by halving the gap a few times.
    hit = np.flatnonzero(~np.isnan(far))
    for _ in range(8):
        middle = (near[hit] + far[hit]) / 2
        is_solid = solid(start[hit] + middle[:, None] * toward, t)
        far[hit[is_solid]] = middle[is_solid]
        near[hit[~is_solid]] = middle[~is_solid]

    depth = far.reshape(HEIGHT, WIDTH)
    surface = start + far[:, None] * toward
    lower_face = ((np.abs(surface[:, 2]) < 0.003) & (surface[:, 1] < 0)).reshape(HEIGHT, WIDTH)
    upright_face = ((np.abs(surface[:, 1]) < 0.003) & (surface[:, 2] > 0)).reshape(HEIGHT, WIDTH)

    # Brightness from the slope of the surface, seen from the camera.
    slope_v, slope_u = np.gradient(depth, PIXEL)
    normal = np.stack([-slope_u, -slope_v, np.ones_like(depth)], axis=2)
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    light = LIGHT / np.linalg.norm(LIGHT)
    brightness = np.nan_to_num(np.clip(normal @ light, 0, 1), nan=0.15)

    picture = np.empty((HEIGHT, WIDTH, 3))
    picture[:] = to_rgb(BACKGROUND)
    body = ~np.isnan(depth) & ~lower_face & ~upright_face
    picture[body] = BODY(0.08 + 0.92 * brightness[body])[:, :3]
    picture[lower_face] = to_rgb(FACE_COLORS[0])
    picture[upright_face] = to_rgb(FACE_COLORS[1])
    return picture


fig, plots = plt.subplots(1, len(T_VALUES), figsize=(6.2 * len(T_VALUES), 5.3), squeeze=False)
fig.patch.set_facecolor(BACKGROUND)
for plot, t in zip(plots[0], T_VALUES):
    plot.imshow(render(t), origin="lower")
    label = "the classic set spun around its axis" if t == 0 else f"yz = {t / 2:g}z"
    plot.set_title(f"t = {t:g}: {label}", color="white", fontsize=11)
    plot.axis("off")

plt.tight_layout(rect=(0, 0, 1, 0.96))
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_solid.png", dpi=110, facecolor=BACKGROUND)
print("Saved", OUTPUT / "mandel3d_solid.png")
plt.show()
