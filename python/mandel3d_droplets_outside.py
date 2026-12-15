"""3D Mandelbrot experiment: droplets of points outside the set.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

A point outside the set has a sequence that flies off. This script shows what
its droplets do before that, for points further and further outside the rim.

Top row:    one c per picture. A line joins the droplets in step order, so the
            way out can be followed. The cross marks c itself (it is step 1).
Bottom row: the droplets of SPRAY_POINTS random points within SPRAY of c.
The script also prints the life of the droplets: how many steps stay in the
picture, and how many steps the way out takes.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

STEPS = 40        # droplets per point c, at most
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z
C1 = -0.125       # the cross-section where the disc is largest
ANGLE = 0.6       # direction from the center of the disc to the rim, in radians
DEPTHS = [1.004, 1.02, 1.05, 1.1, 1.2, 1.5]   # 1 = the rim, more than 1 = outside
SPRAY = 0.12      # how far the points of the bottom row are from c, at most
SPRAY_POINTS = 150
INSIDE_ITER = 300 # iterations before a point counts as "inside"
VIEW = 1.6        # each picture shows -VIEW to +VIEW
FAR = 10.0        # a droplet further than this from the middle has flown off

# Water palette: (position 0..1, color). Edit freely.
PALETTE = [
    (0.00, "#07407a"),   # blue
    (0.35, "#0f8a8c"),   # blue-green
    (0.60, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
BACKGROUND = "#02122b"   # deep water


def orbit(c):
    """The points of the sequence for c, up to STEPS of them. Stops when one has flown off."""
    a = b = z = 0.0
    points = []
    for _ in range(STEPS):
        a, b, z = (a * a - b * b - z * z + c[0],
                   2 * a * b - T * z * z + c[1],
                   2 * a * z + T * b * z + c[2])
        points.append((a, b, z))
        if a * a + b * b + z * z > FAR ** 2:
            break
    return np.array(points)


def is_inside(c):
    a = b = z = 0.0
    for _ in range(INSIDE_ITER):
        a, b, z = (a * a - b * b - z * z + c[0],
                   2 * a * b - T * z * z + c[1],
                   2 * a * z + T * b * z + c[2])
        if a * a + b * b + z * z > 900:
            return False
    return True


def life(points):
    """Steps that stay in the picture, and steps from leaving the picture to FAR."""
    length = np.linalg.norm(points, axis=1)
    out = length > VIEW
    stay = int(np.argmax(out)) if out.any() else len(points)
    flown = length[-1] > FAR
    return stay, (len(points) - stay if flown else None)


water = LinearSegmentedColormap.from_list("water", PALETTE)
direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
center = np.array([C1, 0.0, 0.0])

# Find the rim: the last point along the direction that is still inside.
low, high = 0.0, 2.0
for _ in range(40):
    middle = (low + high) / 2
    low, high = (middle, high) if is_inside(center + middle * direction) else (low, middle)
rim = low
print(f"Rim of the set along this direction: {rim:.4f} from the center")
print(f"{'depth':>6} {'outside by':>11} {'steps in picture':>17} {'steps of the way out':>21}"
      f" {'cloud: shortest':>16} {'middle':>7} {'longest life':>13}")

rng = np.random.default_rng(1)
cloud = rng.normal(size=(SPRAY_POINTS, 3))
cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
cloud *= SPRAY * rng.random((SPRAY_POINTS, 1)) ** (1 / 3)

fig, plots = plt.subplots(2, len(DEPTHS), figsize=(3.2 * len(DEPTHS), 6.8), facecolor=BACKGROUND)
for column, depth in enumerate(DEPTHS):
    c = center + depth * rim * direction
    main = orbit(c)
    spray = [orbit(c + shift) for shift in cloud]

    stay, way_out = life(main)
    lives = np.array([life(points)[0] for points in spray])
    more = "+" if stay == STEPS else ""
    print(f"{depth:>6} {(depth - 1) * rim:>11.3f} {str(stay) + more:>17}"
          f" {('-' if way_out is None else str(way_out)):>21}"
          f" {lives.min():>16} {int(np.median(lives)):>7} {lives.max():>13}")

    top, bottom = plots[0, column], plots[1, column]
    step = np.arange(len(main))
    top.plot(main[:, 2], main[:, 0], color="#b9f0e2", linewidth=0.6, alpha=0.5)
    top.scatter(main[:, 2], main[:, 0], s=80 * (1.0 - 0.75 * step / STEPS), c=step, cmap=water,
                vmin=0, vmax=STEPS - 1, linewidths=0, zorder=3)
    top.scatter([c[2]], [c[0]], marker="x", s=60, color="white", linewidths=1, zorder=4)
    for points in spray:
        step = np.arange(len(points))
        bottom.scatter(points[:, 2], points[:, 0], s=20 * (1.0 - 0.75 * step / STEPS), c=step,
                       cmap=water, vmin=0, vmax=STEPS - 1, alpha=0.55, linewidths=0)
    top.set_title(f"depth {depth:g}: {stay}{more} steps in the picture", color="white", fontsize=10)
    bottom.set_title(f"{SPRAY_POINTS} points within {SPRAY}", color="white", fontsize=10)
    for plot in (top, bottom):
        plot.set_facecolor(BACKGROUND)
        plot.set_xlim(-VIEW, VIEW)
        plot.set_ylim(-VIEW, VIEW)
        plot.set_aspect("equal")
        plot.set_xticks([])
        plot.set_yticks([])
        for edge in plot.spines.values():
            edge.set_color("#07407a")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_droplets_outside.png", dpi=110, facecolor=BACKGROUND)
print("Saved", OUTPUT / "mandel3d_droplets_outside.png")
plt.show()
