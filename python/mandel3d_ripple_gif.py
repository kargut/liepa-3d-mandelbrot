"""3D Mandelbrot experiment: the ripple ring as an animation.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  starting from p = (0, 0, 0)

Each frame is the cross-section (c2-c3 plane) at one value of c1.
c1 slides from C1_START down to C1_END: thin rings appear around an open
center, merge into a band, and the hole closes.
Needs:  pip install numpy matplotlib pillow
"""
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

OUTPUT = Path(__file__).resolve().parent / "output"   # pictures are saved here

SIZE = 300          # pixels per side of the animation
MAX_ITER = 200      # iterations before a point counts as "inside"
ESCAPE = 30.0       # a large escape radius makes the color gradient smoother
T = 0.3             # z^2 = -x - T*y, with yz = (T/2)*z
HALF_WIDTH = 0.8    # the view shows c2 and c3 from -HALF_WIDTH to +HALF_WIDTH
C1_START, C1_END = 0.46, 0.24
FRAMES = 45
FRAME_MS = 90       # time per frame, in milliseconds

# Water palette: (position 0..1, color). Edit freely.
PALETTE = [
    (0.00, "#02122b"),   # deep water
    (0.30, "#07407a"),   # blue
    (0.52, "#0f8a8c"),   # blue-green
    (0.68, "#3cc49a"),   # green
    (0.82, "#b9f0e2"),   # pale spray
    (1.00, "#ffffff"),   # white foam
]
INSIDE_COLOR = "#ffffff"   # points that never escape (solid foam)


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


water = LinearSegmentedColormap.from_list("water", PALETTE)
water.set_bad(INSIDE_COLOR)

axis = np.linspace(-HALF_WIDTH, HALF_WIDTH, SIZE)
c2, c3 = np.meshgrid(axis, axis)

frames = []
for c1 in np.linspace(C1_START, C1_END, FRAMES):
    value = escape_value(np.full_like(c2, c1), c2, c3)
    shade = np.log1p(np.maximum(value, 0)) / np.log1p(MAX_ITER)
    shade = np.ma.masked_invalid((shade - 0.1) / (0.8 - 0.1))      # same color range as the stills
    rgb = (water(shade)[::-1, :, :3] * 255).astype(np.uint8)       # flip so that c3 points up
    frames.append(Image.fromarray(rgb))

OUTPUT.mkdir(exist_ok=True)
frames[0].save(OUTPUT / "mandel3d_ripple.gif", save_all=True, append_images=frames[1:],
               duration=FRAME_MS, loop=0)
print("Saved", OUTPUT / "mandel3d_ripple.gif")
