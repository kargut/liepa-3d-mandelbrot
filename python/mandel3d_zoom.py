"""3D Mandelbrot experiment: zoom test for new fractal detail.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - t*y,  yz = 0
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Zooms step by step into the cross-section c1 = C1 (the c2-c3 plane),
once for each value of t, so the rows can be compared.
The white box in each picture marks the area shown in the next one.

Colors: cream = inside the set (never escapes); orange = escapes slowly;
purple = escapes quickly. The scale is the same in every picture.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 400        # pixels per side of each picture
ESCAPE = 8.0      # escape radius
C1 = -0.5         # position of the cross-section along the c1 axis

T_VALUES = [0.3, 0.0]   # one row per value of t (0 = exact length rule, for comparison)

# Zoom steps: (center c2, center c3, half-width, iterations).
# Deeper zooms need more iterations to stay sharp.
ZOOMS = [
    (0.45, 0.0, 0.45, 200),
    (0.60, 0.10, 0.06, 300),
    (0.605, 0.10, 0.008, 600),
    (0.5995, 0.099, 0.002, 1200),
    (0.5992, 0.1003, 0.0003, 2500),
]


def escape_time(c1, c2, c3, t, max_iter):
    """Number of steps until each point escapes (max_iter = never escaped)."""
    shape = c1.shape
    c1, c2, c3 = c1.ravel(), c2.ravel(), c3.ravel()
    steps = np.full(c1.size, max_iter)
    index = np.arange(c1.size)          # the points still being iterated
    a = np.zeros(c1.size)
    b = np.zeros(c1.size)
    c = np.zeros(c1.size)
    for i in range(max_iter):
        a, b, c = (a * a - b * b - c * c + c1,
                   2 * a * b - t * c * c + c2,
                   2 * a * c + c3)
        gone = a * a + b * b + c * c > ESCAPE ** 2
        if gone.any():
            steps[index[gone]] = i
            keep = ~gone                # drop escaped points to save time
            index, a, b, c, c1, c2, c3 = (v[keep] for v in (index, a, b, c, c1, c2, c3))
        if index.size == 0:
            break
    return steps.reshape(shape)


fig, plots = plt.subplots(len(T_VALUES), len(ZOOMS),
                          figsize=(3.8 * len(ZOOMS), 4.1 * len(T_VALUES)),
                          squeeze=False)
for row, t in enumerate(T_VALUES):
    for col, (center2, center3, half, max_iter) in enumerate(ZOOMS):
        c2, c3 = np.meshgrid(np.linspace(center2 - half, center2 + half, SIZE),
                             np.linspace(center3 - half, center3 + half, SIZE))
        steps = escape_time(np.full_like(c2, C1), c2, c3, t, max_iter)
        inside = steps >= max_iter
        color = np.where(inside, 1.0, 0.85 * np.log1p(steps) / np.log1p(max_iter))

        plot = plots[row][col]
        plot.imshow(color, origin="lower", cmap="magma", vmin=0, vmax=1,
                    extent=[center2 - half, center2 + half, center3 - half, center3 + half])
        plot.set_title(f"t = {t}, zoom x{ZOOMS[0][2] / half:.0f}\n"
                       f"inside: {100 * inside.mean():.1f}% of the picture", fontsize=9)
        plot.set_xticks([])
        plot.set_yticks([])
        plot.set_xlabel(f"c2 = {center2:g} +- {half:g}", fontsize=8)
        plot.set_ylabel(f"c3 = {center3:g} +- {half:g}", fontsize=8)

        if col + 1 < len(ZOOMS):   # mark where the next picture zooms in
            n2, n3, nhalf, _ = ZOOMS[col + 1]
            plot.add_patch(plt.Rectangle((n2 - nhalf, n3 - nhalf), 2 * nhalf, 2 * nhalf,
                                         fill=False, edgecolor="white", linewidth=1))

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_zoom.png", dpi=110)
print("Saved", OUTPUT / "mandel3d_zoom.png")
plt.show()
