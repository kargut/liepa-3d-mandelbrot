"""3D Mandelbrot experiment: wave trees on the ribbon. Do the river's trees pick up water colors?

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

The waves here are the wave trees of the liepa-river notes: a leaning tree
whose forward branch stays long and whose back branch stays short, so the
crown curls over like a breaking crest. The trees stand in a row on the
ribbon of mandel3d_surface_follow.py, the patch that follows the rim:
  - along the river          ->  the angle around the c1 axis
  - height above the water   ->  distance from the rim
Each piece of a branch takes the color of the fractal at its own place.
Nothing in the coloring knows about levels.

Rows of the picture:
  1. colored by the fractal, tree tops dip 0.04 into the set
  2. colored by the fractal, tree tops stay 0.05 outside the set
  3. colored by level, the first idea in the river notes, for comparison
  4. one tree with 4, 6, 8 and 10 levels, colored by the fractal
The script also prints the color of each level, what explains the colors, and
how much the same tree changes from place to place around the loop.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

MAX_ITER = 300    # iterations before a point counts as "inside"
ESCAPE = 30.0     # a large escape radius makes the color gradient smoother
T = 0.3           # z^2 = -x - T*y, with yz = (T/2)*z

# The ribbon: the patch that follows the rim around the smooth part of the set.
C1_FROM, C1_TO = 0.02, 0.20   # the ribbon covers these c1 values
TYPICAL = 0.60    # typical distance of the rim from the axis there
RIM_STEP = 0.02   # the rim is measured on a grid with this spacing, in fractal units
ROW_C1 = 0.11     # the row of trees stands at this c1, in the middle of the ribbon

# The trees, from docs/project-description.md of liepa-river.
TRUNK_ANGLE = 77.0    # degrees above the horizontal, leaning forward
FORWARD_TURN = 36.0   # the forward branch turns this far forward ...
FORWARD_RATIO = 0.74  # ... and is this much shorter
BACK_TURN = 22.0      # the back branch turns this far back ...
BACK_RATIO = 0.60     # ... and is this much shorter
WIDTH_RATIO = 0.72    # line width per level
# Not in the river notes, chosen here:
ANGLE_JITTER = 5.0    # each branch turns up to this many degrees more or less, by chance
LENGTH_JITTER = 0.06  # each branch is up to this share longer or shorter, by chance
SPACING = 2.6         # distance between two trees, in trunk lengths
TRUNK = 0.03          # length of a trunk along the ribbon, in fractal units
TOP = 2.7             # height of a tree top, in trunk lengths

# How the height of a point on a tree becomes a distance from the rim.
TROUGH = 0.30     # the foot of a tree is this far from the rim
LEVELS = 10       # branch levels of a near tree
TREES = 6         # trees in a row
CRESTS = [("tree tops dip 0.04 into the set", -0.04),
          ("tree tops stay 0.05 outside the set", 0.05)]

# Water palette: (position 0..1, color). Edit freely.
PALETTE = [
    (0.00, "#02122b"),   # deep water
    (0.30, "#07407a"),   # blue
    (0.52, "#0f8a8c"),   # blue-green
    (0.68, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
BACKGROUND = "#02122b"


def escape_value(c1, c2, c3):
    """Smooth escape value for each point; NaN means the point never escaped."""
    shape = c1.shape
    c1, c2, c3 = c1.ravel(), c2.ravel(), c3.ravel()
    value = np.full(c1.size, np.nan)
    index = np.arange(c1.size)          # the points still being iterated
    a = np.zeros(c1.size)
    b = np.zeros(c1.size)
    c = np.zeros(c1.size)
    for i in range(MAX_ITER):
        a, b, c = (a * a - b * b - c * c + c1,
                   2 * a * b - T * c * c + c2,
                   2 * a * c + T * b * c + c3)
        length2 = a * a + b * b + c * c
        gone = length2 > ESCAPE ** 2
        if gone.any():
            # step count, corrected by how far past the escape radius the point landed
            overshoot = np.log2(0.5 * np.log(length2[gone]) / np.log(ESCAPE))
            value[index[gone]] = i + 1 - overshoot
            keep = ~gone
            index, a, b, c, c1, c2, c3 = (v[keep] for v in (index, a, b, c, c1, c2, c3))
        if index.size == 0:
            break
    return value.reshape(shape)


def at(c1, angle, radius):
    """Escape value at the points given by c1, the angle around the axis and the distance from it."""
    return escape_value(c1, radius * np.cos(angle), radius * np.sin(angle))


def measure_rim(c1_from, c1_to, typical, step):
    """Distance of the rim from the axis on a grid: rows are c1 values, columns are angles.

    For each grid point the search walks towards the axis from far outside until
    it meets the set, then narrows that down. A 3 x 3 median removes single
    grid points where a thin thread of the set was hit.
    """
    columns = max(int(round(2 * np.pi * typical / step)), 8)
    rows = max(int(round((c1_to - c1_from) / step)) + 1, 2)
    angle, c1 = np.meshgrid(np.linspace(0, 2 * np.pi, columns, endpoint=False),
                            np.linspace(c1_from, c1_to, rows))
    angle, c1 = angle.ravel(), c1.ravel()
    rim = np.zeros(angle.size)
    todo = np.arange(angle.size)
    radius = 1.3
    while radius > 0 and todo.size:
        inside = np.isnan(at(c1[todo], angle[todo], np.full(todo.size, radius)))
        rim[todo[inside]] = radius
        todo = todo[~inside]
        radius -= 0.01
    low, high = rim.copy(), rim + 0.01
    for _ in range(8):
        middle = (low + high) / 2
        inside = np.isnan(at(c1, angle, middle))
        low, high = np.where(inside, middle, low), np.where(inside, high, middle)
    rim = low.reshape(rows, columns)
    padded = np.pad(rim, ((1, 1), (0, 0)), mode="edge")
    near = [np.roll(padded, shift, axis=1)[1 + down: 1 + down + rows]
            for shift in (-1, 0, 1) for down in (-1, 0, 1)]
    return np.median(near, axis=0)


def rim_at(rim, c1_from, c1_to, angle, c1):
    """The measured rim, blended between the four nearest grid points. The angle wraps around."""
    rows, columns = rim.shape
    fa = angle / (2 * np.pi) * columns
    fc = np.clip((c1 - c1_from) / (c1_to - c1_from) * (rows - 1), 0, rows - 1.001)
    ia, ic = np.floor(fa).astype(int), np.floor(fc).astype(int)
    da, dc = fa - ia, fc - ic
    ia, ib = ia % columns, (ia + 1) % columns
    return ((rim[ic, ia] * (1 - da) + rim[ic, ib] * da) * (1 - dc)
            + (rim[ic + 1, ia] * (1 - da) + rim[ic + 1, ib] * da) * dc)


def tree(seed, levels, curl=0.0):
    """The branches of one tree. One row per branch: start x, start z, end x, end z, level.

    The trunk has length 1 and starts at (0, 0). x points along the river, z up.
    A branch takes its chance values from the seed and its path from the trunk,
    so a tree with one more level contains the smaller tree unchanged.
    `curl` is added to the forward turn, in degrees.
    """
    branches = []

    def grow(x, z, angle, length, level, path):
        chance = np.random.default_rng((seed, path))
        if level > 0:
            angle += np.radians(chance.uniform(-ANGLE_JITTER, ANGLE_JITTER))
        length *= 1 + chance.uniform(-LENGTH_JITTER, LENGTH_JITTER)
        end_x, end_z = x + length * np.cos(angle), z + length * np.sin(angle)
        branches.append((x, z, end_x, end_z, level))
        if level + 1 < levels:
            grow(end_x, end_z, angle - np.radians(FORWARD_TURN + curl), length * FORWARD_RATIO, level + 1, 2 * path)
            grow(end_x, end_z, angle + np.radians(BACK_TURN), length * BACK_RATIO, level + 1, 2 * path + 1)

    grow(0.0, 0.0, np.radians(TRUNK_ANGLE), 1.0, 0, 1)
    return np.array(branches)


def pieces_of(branches, offset):
    """Cut the branches into short pieces, so a long branch can change color along its length.

    Returns the two ends of each piece (x, z), its middle, and the level of its branch.
    `offset` moves the tree along the river, in trunk lengths.
    """
    starts, ends, levels = [], [], []
    for count in (6, 3, 1):                       # trunk and big branches get more pieces
        if count == 6:
            part = branches[branches[:, 4] < 2]
        elif count == 3:
            part = branches[(branches[:, 4] >= 2) & (branches[:, 4] < 5)]
        else:
            part = branches[branches[:, 4] >= 5]
        for k in range(count):
            starts.append(part[:, 0:2] + (part[:, 2:4] - part[:, 0:2]) * k / count)
            ends.append(part[:, 0:2] + (part[:, 2:4] - part[:, 0:2]) * (k + 1) / count)
            levels.append(part[:, 4])
    starts, ends, levels = np.concatenate(starts), np.concatenate(ends), np.concatenate(levels)
    starts[:, 0] += offset
    ends[:, 0] += offset
    return starts, ends, (starts + ends) / 2, levels


def fractal_shade(middle, crest):
    """Position in the palette, 0..1, for points of a tree: x along the ribbon, z as distance from the rim."""
    angle = middle[:, 0] * TRUNK / TYPICAL
    c1 = np.full(len(middle), ROW_C1)
    distance = TROUGH + (crest - TROUGH) * np.clip(middle[:, 1] / TOP, 0, 1.15)
    value = at(c1, angle, rim_at(rim, C1_FROM, C1_TO, angle, c1) + distance)
    shade = np.log1p(np.maximum(value, 0)) / np.log1p(300)
    shade = (shade - 0.1) / (0.8 - 0.1)                 # same color range as the water pictures
    return np.clip(np.nan_to_num(shade, nan=1.0), 0, 1)


def draw(plot, starts, ends, shade, levels, thick=5.0):
    """Draw the pieces as lines. The trunk is `thick` points wide; each level is thinner."""
    lines = np.stack([starts, ends], axis=1)
    widths = np.maximum(thick * WIDTH_RATIO ** levels, 0.4)
    order = np.argsort(levels)                    # trunks first, twigs on top
    plot.add_collection(LineCollection(lines[order], colors=water(shade[order]), linewidths=widths[order],
                                       capstyle="round"))


def explained(shade, by):
    """Share of the color differences that `by` alone accounts for, in percent. `by` is put in groups."""
    edges = np.unique(np.quantile(by, np.linspace(0, 1, 21)[1:-1]))
    group = np.digitize(by, edges)
    left_over = sum(((shade[group == k] - shade[group == k].mean()) ** 2).sum() for k in np.unique(group))
    return 100 * (1 - left_over / ((shade - shade.mean()) ** 2).sum())


water = LinearSegmentedColormap.from_list("water", PALETTE)
rim = measure_rim(C1_FROM, C1_TO, TYPICAL, RIM_STEP)

# The row of trees: every tree has its own seed and its own place.
row = [pieces_of(tree(seed, LEVELS), SPACING * k) for k, seed in enumerate(range(1, TREES + 1))]
starts, ends, middle, levels = (np.concatenate(part) for part in zip(*row))
print(f"{TREES} trees with {LEVELS} levels: {2 ** LEVELS - 1} branches each. Highest point: {ends[:, 1].max():.2f} trunk lengths.")

fig, plots = plt.subplots(4, 1, figsize=(15, 13), facecolor=BACKGROUND)
for plot, (title, crest) in zip(plots, CRESTS):
    shade = fractal_shade(middle, crest)
    draw(plot, starts, ends, shade, levels)
    plot.set_title(f"colored by the fractal, {title}", color="white", fontsize=10)

    print(f"Colored by the fractal, {title}:")
    print(f"  {'level':>5} {'branches':>9} {'height':>7} {'color':>6}")
    for level in range(LEVELS):
        own = levels == level
        print(f"  {level:>5} {TREES * 2 ** level:>9} {middle[own, 1].mean():>7.2f} {shade[own].mean():>6.2f}")
    print(f"  the colors are explained {explained(shade, middle[:, 1]):.0f}% by height, {explained(shade, levels):.0f}% by level")

    # the same tree at 12 places around the loop: how much does its color change?
    one = pieces_of(tree(1, LEVELS), 0.0)
    loop = 2 * np.pi * TYPICAL / TRUNK                      # length of the loop in trunk lengths
    copies = np.array([fractal_shade(one[2] + [loop * k / 12, 0], crest) for k in range(12)])
    print(f"  one tree at 12 places around the loop: its pieces differ by {np.abs(copies - copies.mean(axis=0)).mean():.3f}"
          f" on average, {np.ptp(copies, axis=0).max():.2f} at most (the whole palette is 1)")

# colored by level: trunk blue, finest twigs white
plot = plots[2]
draw(plot, starts, ends, 0.30 + 0.70 * levels / (LEVELS - 1), levels)
plot.set_title("colored by level: trunk blue, finest twigs white", color="white", fontsize=10)

# one tree at four levels of detail
plot = plots[3]
for k, count in enumerate((4, 6, 8, 10)):
    part = pieces_of(tree(1, count), 1.5 * SPACING * k + 1.0)
    draw(plot, part[0], part[1], fractal_shade(part[2] - [1.5 * SPACING * k + 1.0, 0], CRESTS[0][1]), part[3])
    plot.text(1.5 * SPACING * k + 1.0, -0.35, f"{count} levels", color="white", fontsize=9)
plot.set_title("one tree with 4, 6, 8 and 10 levels, colored by the fractal: a branch keeps its color when finer ones are added",
               color="white", fontsize=10)

for plot in plots:
    plot.set_facecolor(BACKGROUND)
    plot.set_xlim(-1.0, SPACING * TREES + 0.2)
    plot.set_ylim(-0.45, TOP + 0.25)
    plot.set_aspect("equal")
    plot.axis("off")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_trees.png", dpi=110, facecolor=BACKGROUND)
print("Saved", OUTPUT / "mandel3d_trees.png")
plt.show()
