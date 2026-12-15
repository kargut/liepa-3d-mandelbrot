"""3D Mandelbrot experiment: how the choice of yz changes the picture.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = BETA*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Draws the cross-section c1 = C1 (the c2-c3 plane) once for each value of
BETA, as a full view and two close-ups of the right-hand rim.
BETA = T/2 squares lengths best; BETA = 0 keeps more broken structure.

Colors: cream = inside the set (never escapes); orange = escapes slowly;
purple = escapes quickly. The scale is the same in every picture.
Needs:  pip install numpy matplotlib
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 450        # pixels per side of each picture
ESCAPE = 8.0      # escape radius
C1 = -0.5         # position of the cross-section along the c1 axis
T = 0.3           # z^2 = -x - T*y

BETAS = [0.0, T / 2]   # one row per value of BETA in yz = BETA*z

# Views: (center c2, center c3, half-width, iterations).
VIEWS = [
    (0.0, 0.0, 0.9, 200),
    (0.45, 0.0, 0.45, 200),
    (0.60, 0.10, 0.06, 300),
]


def escape_time(c1, c2, c3, beta, max_iter):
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
                   2 * a * b - T * c * c + c2,
                   2 * a * c + 2 * beta * b * c + c3)
        gone = a * a + b * b + c * c > ESCAPE ** 2
        if gone.any():
            steps[index[gone]] = i
            keep = ~gone                # drop escaped points to save time
            index, a, b, c, c1, c2, c3 = (v[keep] for v in (index, a, b, c, c1, c2, c3))
        if index.size == 0:
            break
    return steps.reshape(shape)


fig, plots = plt.subplots(len(BETAS), len(VIEWS),
                          figsize=(5 * len(VIEWS), 5.2 * len(BETAS)),
                          squeeze=False)
for row, beta in enumerate(BETAS):
    for col, (center2, center3, half, max_iter) in enumerate(VIEWS):
        c2, c3 = np.meshgrid(np.linspace(center2 - half, center2 + half, SIZE),
                             np.linspace(center3 - half, center3 + half, SIZE))
        steps = escape_time(np.full_like(c2, C1), c2, c3, beta, max_iter)
        inside = steps >= max_iter
        color = np.where(inside, 1.0, 0.85 * np.log1p(steps) / np.log1p(max_iter))

        plot = plots[row][col]
        plot.imshow(color, origin="lower", cmap="magma", vmin=0, vmax=1,
                    extent=[center2 - half, center2 + half, center3 - half, center3 + half])
        yz_label = "0" if beta == 0 else f"{beta:g}z"
        plot.set_title(f"t = {T:g}, yz = {yz_label}\ninside: {100 * inside.mean():.1f}% of the picture",
                       fontsize=10)
        plot.set_xlabel("c2")
        plot.set_ylabel("c3")

plt.tight_layout()
OUTPUT.mkdir(exist_ok=True)
plt.savefig(OUTPUT / "mandel3d_yz_compare.png", dpi=90)
print("Saved", OUTPUT / "mandel3d_yz_compare.png")
plt.show()
