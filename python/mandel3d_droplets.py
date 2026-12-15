"""3D Mandelbrot experiment: droplets from the first steps of an orbit.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Idea under test: take one point c inside the set and draw the first STEPS
points of its sequence as droplets. Then do the same for points near c.

Top row:    one c per picture, moving from the middle of the set to the rim
            and just past it. Rings mark the droplets of four points that are
            NEAR away from c.
Bottom row: the droplets of SPRAY_POINTS random points within SPRAY of the
            same c, all together.
The script also prints how far a droplet moves when c moves by NEAR.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

STEPS = 20        # droplets per point c
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z
C1 = -0.125       # the cross-section where the disc is largest
ANGLE = 0.6       # direction from the center of the disc to the rim, in radians
DEPTHS = [0.5, 0.9, 0.99, 0.999, 1.004]   # 0 = center of the disc, 1 = the rim
NEAR = 0.01       # how far a "near" point is from c (rings, top row)
SPRAY = 0.12      # how far the points of the bottom row are from c, at most
SPRAY_POINTS = 150
INSIDE_ITER = 300 # iterations before a point counts as "inside"
VIEW = 1.3        # each picture shows -VIEW to +VIEW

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
    """The first STEPS points of the sequence for c. Stops early if it flies off."""
    a = b = z = 0.0
    points = []
    for _ in range(STEPS):
        a, b, z = (a * a - b * b - z * z + c[0],
                   2 * a * b - T * z * z + c[1],
                   2 * a * z + T * b * z + c[2])
        if a * a + b * b + z * z > 100:
            break
        points.append((a, b, z))
    return np.array(points).reshape(-1, 3)


def is_inside(c):
    a = b = z = 0.0
    for _ in range(INSIDE_ITER):
        a, b, z = (a * a - b * b - z * z + c[0],
                   2 * a * b - T * z * z + c[1],
                   2 * a * z + T * b * z + c[2])
        if a * a + b * b + z * z > 900:
            return False
    return True


def draw(plot, points, size, alpha, rings=False):
    """Droplets seen from the side: c-part across, a-part up. Early steps are big and blue."""
    step = np.arange(len(points))
    sizes = size * (1.0 - 0.75 * step / STEPS)
    if rings:
        plot.scatter(points[:, 2], points[:, 0], s=sizes * 2.2, facecolors="none",
                     edgecolors="#b9f0e2", linewidths=0.6, alpha=alpha)
    else:
        plot.scatter(points[:, 2], points[:, 0], s=sizes, c=step, cmap=water,
                     vmin=0, vmax=STEPS - 1, alpha=alpha, linewidths=0)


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
print(f"{'depth':>6} {'droplets':>9} {'places':>7} {'spread':>7}   move of a droplet when c moves by {NEAR}")

rng = np.random.default_rng(1)
fig, plots = plt.subplots(2, len(DEPTHS), figsize=(3.4 * len(DEPTHS), 7.2), facecolor=BACKGROUND)
for column, depth in enumerate(DEPTHS):
    c = center + depth * rim * direction
    main = orbit(c)

    shifts = rng.normal(size=(SPRAY_POINTS, 3))
    shifts /= np.linalg.norm(shifts, axis=1, keepdims=True)
    near = [orbit(c + NEAR * s) for s in shifts[:40]]
    spray = [orbit(c + SPRAY * s * u ** (1 / 3)) for s, u in zip(shifts, rng.random(SPRAY_POINTS))]

    # numbers: how many separate places, how wide, and how far neighbors move
    places = len(np.unique(np.round(main, 1), axis=0))
    spread = np.ptp(main, axis=0).max() if len(main) else 0.0
    moves = np.array([[np.linalg.norm(main[k] - n[k]) if k < len(main) and k < len(n) else np.nan
                       for k in (0, 4, 9, 19)] for n in near])
    with np.errstate(all="ignore"):
        mean = np.nanmean(moves, axis=0)
    text = "  ".join(f"step {k}: {m:.3f}" for k, m in zip((1, 5, 10, 20), mean) if not np.isnan(m))
    print(f"{depth:>6} {len(main):>9} {places:>7} {spread:>7.2f}   {text}")

    top, bottom = plots[0, column], plots[1, column]
    for n in near[:4]:
        draw(top, n, 90, 0.8, rings=True)
    draw(top, main, 90, 1.0)
    for n in spray:
        draw(bottom, n, 22, 0.55)
    where = "outside" if depth > 1 else "inside"
    top.set_title(f"depth {depth:g} ({where}), {len(main)} droplets", color="white", fontsize=10)
    bottom.set_title(f"{SPRAY_POINTS} points within {SPRAY}", color="white", fontsize=10)
    for plot in (top, bottom):
        plot.set_facecolor(BACKGROUND)
        plot.set_xlim(-VIEW, VIEW)
        plot.set_ylim(-VIEW, VIEW)
        plot.set_aspect("equal")
        plot.set_xticks([])
        plot.set_yticks([])
        for side in plot.spines.values():
            side.set_color("#07407a")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_droplets.png", dpi=110, facecolor=BACKGROUND)
print("Saved", OUTPUT / "mandel3d_droplets.png")
plt.show()
