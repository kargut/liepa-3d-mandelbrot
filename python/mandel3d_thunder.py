"""3D Mandelbrot experiment: six drawings of a thunder strike.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  with c fixed. The start is the ring from
                mandel3d_julia_02, and the only step used is the one the
                missile test stopped on: the longest thin arc.

That arc, laid along the shot, read as a strike rather than a trail. These
pictures stay on that one step. A point is not moved to a later step, so the
jump that put the arc on the path is not in the picture. Each GIF ends inside
half a second, the gap before the next tap.

The knot is the crowd of points at the drone end. The arm is the line from
there to the truck. Six drawings:

1. The whole bow, held.
2. The arm alone, so the knot is gone.
3. The arm, every point white.
4. A fork: the return half of the arm, peeled up off the strike.
5. The arm turned down onto the truck roof.
6. The white arm fading to ash where it stands.

Needs:  pip install numpy matplotlib pillow
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

OUTPUT = Path(__file__).resolve().parent / "output"

T = 0.3
C1 = 0.0
ANGLE = 0.6
DEPTH = 0.99
RING_RADIUS = 0.45
POINTS = 180
FAR = 8.0
STEPS = 12
INSIDE_ITER = 300
THIN = 0.20

SHOT = 40.0
ARC_FIT = 36.0              # the bow, end to end, inside the shot
ARC_START = 1.0
ARM_FROM = 9.0              # metres along the shot. Points past this are the arm
BRANCH_METRES = 16.0        # the fork uses this much of the arm, measured from the strike
BRANCH_ANGLE = 52.0         # degrees the fork is peeled up off the bolt
GROUND_CLEAR = 0.5
GAP = 0.5                   # a strike this close to the truck box has met it

TRUCK = (6.0, 2.0, 2.5)
DRONE_RADIUS = 0.6
FOV = 60.0
ELEVATION = 14.0
DISTANCE = 40.0
WIDTH, HEIGHT = 640, 360
FRAME_MS = 70
HOLD_FRAMES = 6             # 0.42 s, the still drawings
FADE_FRAMES = 7             # 0.49 s, white down to nothing
DROP = 1.0

PALETTE = [
    (0.00, "#fff6ea"),
    (0.30, "#f0d2a4"),
    (0.55, "#d4924a"),
    (0.78, "#8a6a48"),
    (1.00, "#4a4038"),
]
SKY = "#3e4e64"
GROUND_LINE = "#8b9984"
ROAD = "#2a3228"
PATH_COLOR = "#9bb0c4"
TRUCK_EDGE = "#d9c7a4"
DRONE_EDGE = "#f4efe6"
TEXT = "#f4efe6"

VARIANTS = [
    ("the bow, held", "bow"),
    ("the arm alone", "arm"),
    ("the arm, all white", "white"),
    ("a fork off the strike", "fork"),
    ("down onto the truck", "down"),
    ("the white arm fades", "fade"),
]


def find_rim(center, direction):
    def is_inside(c):
        a = b = z = 0.0
        for _ in range(INSIDE_ITER):
            a, b, z = (a * a - b * b - z * z + c[0],
                       2 * a * b - T * z * z + c[1],
                       2 * a * z + T * b * z + c[2])
            if a * a + b * b + z * z > 900:
                return False
        return True

    low, high = 0.0, 2.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if is_inside(center + middle * direction) else (low, middle)
    return low


def ring_points(direction):
    helper = np.array([1.0, 0.0, 0.0])
    across = np.cross(direction, helper)
    across /= np.linalg.norm(across)
    around = np.cross(direction, across)
    angle = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)
    return RING_RADIUS * (np.cos(angle)[:, None] * across + np.sin(angle)[:, None] * around)


def orbits(starts, c):
    count = len(starts)
    a, b, z = starts[:, 0].copy(), starts[:, 1].copy(), starts[:, 2].copy()
    place = np.empty((STEPS, count, 3))
    place[0] = starts
    for step in range(1, STEPS):
        a, b, z = (a * a - b * b - z * z + c[0],
                   2 * a * b - T * z * z + c[1],
                   2 * a * z + T * b * z + c[2])
        flown = ~(np.isfinite(a) & (a * a + b * b + z * z < FAR * FAR))
        a[flown] = b[flown] = z[flown] = np.nan
        place[step] = np.stack([a, b, z], axis=1)
    return place


def frame_of(points):
    """Axis 0 runs out to the far end of the arc, the strike end."""
    cen = np.median(points, axis=0)
    sample = points - cen
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]].copy()
    along = sample @ axes[:, 0]
    far = np.argmax(np.linalg.norm(sample, axis=1))
    if along[far] < 0:
        axes[:, 0] *= -1
    side = sample @ axes[:, 1]
    along = sample @ axes[:, 0]
    middle = (along > np.percentile(along, 30)) & (along < np.percentile(along, 70))
    if len(side[middle]) and np.mean(side[middle]) < 0:
        axes[:, 1] *= -1
    axes[:, 2] = np.cross(axes[:, 0], axes[:, 1])
    return cen, axes


def thin_arc_step(place):
    found = []
    for step in range(STEPS):
        points = place[step]
        alive = np.isfinite(points[:, 0])
        if alive.sum() < POINTS * 0.95:
            continue
        cen, axes = frame_of(points[alive])
        coords = (points[alive] - cen) @ axes
        spans = np.percentile(coords, 95, axis=0) - np.percentile(coords, 5, axis=0)
        if spans[0] > 0 and spans[1] < THIN * spans[0]:
            found.append((float(spans[0]), step))
    if not found:
        raise RuntimeError("the ring never opened into a thin arc")
    return max(found)[1]


def layout_bow(place, step, cen, axes):
    """The bow along the shot, the same fit as the missile test."""
    local = (place[step] - cen) @ axes
    along = local[:, 0]
    full = float(np.nanmax(along) - np.nanmin(along))
    scale = ARC_FIT / full
    shift = ARC_START - float(np.nanmin(along)) * scale
    height = GROUND_CLEAR - float(np.nanmin(local[:, 1])) * scale
    world = np.full((len(place[step]), 3), np.nan)
    alive = np.isfinite(local[:, 0])
    world[alive, 0] = local[alive, 0] * scale + shift
    world[alive, 1] = height + local[alive, 1] * scale
    world[alive, 2] = local[alive, 2] * scale
    return world, height


def one_copy(world):
    """Squaring sends a point and its opposite to the same place. Keep one."""
    alive = np.isfinite(world[:, 0])
    index = np.where(alive)[0]
    if len(index) == 0:
        return index
    key = np.round(world[index], 4)
    _, unique = np.unique(key, axis=0, return_index=True)
    return index[np.sort(unique)]


def arc_size(points):
    if len(points) < 5:
        return 0.0, 0.0
    cen = np.median(points, axis=0)
    sample = points - cen
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]]
    coords = sample @ axes
    spans = np.percentile(coords, 95, axis=0) - np.percentile(coords, 5, axis=0)
    return float(spans[0]), float(spans[1])


def truck_gap(points, truck_center):
    """Metres from the nearest point to the truck box. Zero means it meets the truck."""
    half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    outside = np.maximum(np.abs(points - truck_center) - half, 0.0)
    return float(np.linalg.norm(outside, axis=1).min())


def peel_up(points, tip, angle):
    """Rotate a copy of these points about the strike, up off the bolt.

    The sign of the angle is chosen so the branch rises.
    """
    rel = points - tip
    turned = []
    for sign in (1.0, -1.0):
        theta = np.radians(sign * angle)
        c, s = np.cos(theta), np.sin(theta)
        rot = np.column_stack([
            c * rel[:, 0] - s * rel[:, 1],
            s * rel[:, 0] + c * rel[:, 1],
            rel[:, 2],
        ])
        turned.append(tip + rot)
    branch = turned[0] if np.median(turned[0][:, 1]) >= np.median(turned[1][:, 1]) else turned[1]
    return branch


def stand_on_roof(arm, truck_center):
    """The strike end stays on the roof. The rest of the arm goes up."""
    tip = arm[np.argmax(arm[:, 0])]
    rel = arm - tip
    foot = np.array([truck_center[0], truck_center[1] + TRUCK[2] / 2, truck_center[2]])
    stood = np.column_stack([
        foot[0] + rel[:, 1],
        foot[1] - rel[:, 0],
        foot[2] + rel[:, 2],
    ])
    return stood


def camera(look):
    elev = np.radians(ELEVATION)
    eye = look + DISTANCE * np.array([0.0, np.sin(elev), np.cos(elev)])
    forward = look - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return eye, right, up, forward


def project(points, eye, right, up, forward):
    rel = points - eye
    depth = rel @ forward
    x = (rel @ right) / depth * (1 / np.tan(np.radians(FOV) / 2) / (WIDTH / HEIGHT))
    y = (rel @ up) / depth * (1 / np.tan(np.radians(FOV) / 2))
    px = (x * 0.5 + 0.5) * WIDTH
    py = (y * 0.5 + 0.5) * HEIGHT
    return px, py, depth


def jump_share(before, after, eye, right, up, forward):
    both_n = min(len(before), len(after))
    if both_n == 0:
        return 0.0
    before = before[:both_n]
    after = after[:both_n]
    both = np.isfinite(before[:, 0]) & np.isfinite(after[:, 0])
    if both.sum() == 0:
        return 0.0
    pxa, pya, za = project(before[both], eye, right, up, forward)
    pxb, pyb, zb = project(after[both], eye, right, up, forward)
    front = (za > 0.4) & (zb > 0.4)
    if front.sum() == 0:
        return 0.0
    return float(np.hypot(pxb[front] - pxa[front], pyb[front] - pya[front]).max() / WIDTH)


def in_picture(points, eye, right, up, forward):
    if len(points) == 0:
        return 0
    px, py, depth = project(points, eye, right, up, forward)
    kept = (depth > 0.4) & (px >= 0) & (px <= WIDTH) & (py >= 0) & (py <= HEIGHT)
    return int(kept.sum())


def draw_segment(plot, p, q, eye, right, up, forward, color, width=1.0, zorder=2):
    near = 0.4
    zp = (p - eye) @ forward
    zq = (q - eye) @ forward
    if zp < near and zq < near:
        return
    if zp < near or zq < near:
        if zp < near:
            share = (near - zp) / (zq - zp)
            p = p + share * (q - p)
        else:
            share = (near - zq) / (zp - zq)
            q = q + share * (p - q)
    px, py, _ = project(np.stack([p, q]), eye, right, up, forward)
    if max(abs(px[0]), abs(px[1])) > WIDTH * 1.4 or max(abs(py[0]), abs(py[1])) > HEIGHT * 1.4:
        return
    plot.plot([px[0], px[1]], [py[0], py[1]], color=color, linewidth=width,
              solid_capstyle="round", zorder=zorder)


def box_wire(plot, center, size, eye, right, up, forward, color):
    hx, hy, hz = size[0] / 2, size[2] / 2, size[1] / 2
    cx, cy, cz = center
    corners = []
    for x in (-hx, hx):
        for y in (-hy, hy):
            for z in (-hz, hz):
                corners.append(np.array([cx + x, cy + y, cz + z]))

    def index(ix, iy, iz):
        return ix * 4 + iy * 2 + iz

    for ix, iy, iz, axis in (
        (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 1, 0),
        (0, 0, 0, 1), (1, 0, 0, 1), (0, 0, 1, 1), (1, 0, 1, 1),
        (0, 0, 0, 2), (1, 0, 0, 2), (0, 1, 0, 2), (1, 1, 0, 2),
    ):
        bit = (4, 2, 1)[axis]
        draw_segment(plot, corners[index(ix, iy, iz)], corners[index(ix, iy, iz) ^ bit],
                     eye, right, up, forward, color, 1.1)


def octahedron(plot, center, radius, eye, right, up, forward, color):
    arm = radius * np.eye(3)
    verts = [center + arm[i] for i in range(3)] + [center - arm[i] for i in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            draw_segment(plot, verts[i], verts[j], eye, right, up, forward, color, 1.0)
            draw_segment(plot, verts[i], verts[j + 3], eye, right, up, forward, color, 1.0)
            draw_segment(plot, verts[i + 3], verts[j], eye, right, up, forward, color, 1.0)
            draw_segment(plot, verts[i + 3], verts[j + 3], eye, right, up, forward, color, 1.0)


def draw_ground(plot, eye, right, up, forward):
    for x in range(-20, 81, 10):
        draw_segment(plot, np.array([x, 0.0, -30.0]), np.array([x, 0.0, 25.0]),
                     eye, right, up, forward, GROUND_LINE, 0.4, zorder=0)
    for z in range(-30, 26, 10):
        draw_segment(plot, np.array([-20.0, 0.0, z]), np.array([80.0, 0.0, z]),
                     eye, right, up, forward, GROUND_LINE, 0.4, zorder=0)
    road = np.array([[-5.0, 0.04, -2.6], [55.0, 0.04, -2.6], [55.0, 0.04, 2.6], [-5.0, 0.04, 2.6]])
    if np.all((road - eye) @ forward > 0.4):
        px, py, _ = project(road, eye, right, up, forward)
        plot.fill(px, py, color=ROAD, zorder=0)


def draw_scene(plot, eye, right, up, forward, shot_height, truck_center):
    draw_ground(plot, eye, right, up, forward)
    nose = truck_center[0] - TRUCK[0] / 2
    draw_segment(plot, np.array([0.0, shot_height, 0.0]), np.array([nose, shot_height, 0.0]),
                 eye, right, up, forward, PATH_COLOR, 0.8, zorder=1)
    octahedron(plot, np.array([0.0, shot_height, 0.0]), DRONE_RADIUS,
               eye, right, up, forward, DRONE_EDGE)
    box_wire(plot, truck_center, TRUCK, eye, right, up, forward, TRUCK_EDGE)


def paint(points, mode, age):
    """Hot white at the strike, unless the whole bolt is the flash."""
    if len(points) == 0:
        return np.zeros((0, 4))
    if mode == "white" or mode == "fade":
        shade = np.full(len(points), age if mode == "fade" else 0.0)
    else:
        reach = np.linalg.norm(points - points[np.argmax(points[:, 0])], axis=1)
        # Downward bolt: the foot is the lowest point, and it is the strike.
        if mode == "down":
            reach = points[:, 1] - points[:, 1].min()
        shade = np.clip(reach / max(np.percentile(reach, 95), 1e-6), 0, 1)
    colors = heat(shade)
    if mode == "fade":
        colors[:, 3] = 0.95 * (1.0 - age)
    else:
        colors[:, 3] = 0.92
    return colors


def draw_bolt(plot, points, mode, age, eye, right, up, forward):
    if len(points) == 0:
        return
    colors = paint(points, mode, age)
    px, py, depth = project(points, eye, right, up, forward)
    keep = (depth > 0.4) & (colors[:, 3] > 0.04)
    if keep.sum() == 0:
        return
    length = float(np.ptp(points[:, 0])) if mode != "down" else float(np.ptp(points[:, 1]))
    drop = min(DROP, max(0.45, length / 8))
    shade = 1.0 - colors[keep, 3]
    diameter = (drop * (1.2 - 0.25 * shade)) / depth[keep] * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
    area = (diameter * 72 / 100) ** 2
    order = np.argsort(depth[keep])[::-1]
    plot.scatter(px[keep][order], py[keep][order], s=area[order],
                 c=colors[keep][order], linewidths=0, zorder=3)


def frames_of(kind, clouds):
    """A list of (points, mode, age) for each frame. Identical frames are a hold."""
    if kind == "fade":
        ages = np.linspace(0.0, 1.0, FADE_FRAMES)
        return [(clouds["arm"], "fade", float(age)) for age in ages]
    count = HOLD_FRAMES
    if kind == "bow":
        return [(clouds["bow"], "bow", 0.0)] * count
    if kind == "arm":
        return [(clouds["arm"], "arm", 0.0)] * count
    if kind == "white":
        return [(clouds["arm"], "white", 0.0)] * count
    if kind == "fork":
        both = np.vstack([clouds["arm"], clouds["branch"]])
        return [(both, "fork", 0.0)] * count
    stood = clouds["down"]
    return [(stood, "down", 0.0)] * count


def caption(number, title, length, width, seconds, share, detail):
    return (f"{number:02d}  {title}\n"
            f"{length:.1f} m by {width:.1f} m    {detail}\n"
            f"{seconds:.2f} s    jump {share:.2f} of the picture width")


heat = LinearSegmentedColormap.from_list("dry", PALETTE)


def render(number, title, kind, clouds, eye, right, up, forward, shot_height, truck_center):
    frames = frames_of(kind, clouds)
    share = 0.0
    for earlier, later in zip(frames, frames[1:]):
        share = max(share, jump_share(earlier[0], later[0], eye, right, up, forward))
    drawn = frames[0][0]
    # The fade's last frame is empty. Measure the bolt on the first frame.
    if kind == "fade":
        drawn = frames[0][0]
    length, width = arc_size(drawn)
    gap = truck_gap(drawn, truck_center)
    met = "meets the truck" if gap <= GAP else f"ends {gap:.1f} m short"
    if kind == "fork":
        branch = clouds["branch"]
        tip = clouds["arm"][np.argmax(clouds["arm"][:, 0])]
        branch_length = float(np.linalg.norm(branch - tip, axis=1).max())
        met = f"fork {branch_length:.0f} m, {met}"
    if kind == "down":
        top = float(drawn[:, 1].max())
        shown = in_picture(drawn, eye, right, up, forward)
        met = f"top at {top:.0f} m, {shown} of {len(drawn)} in frame"
    if kind == "arm":
        drone = np.array([0.0, shot_height, 0.0])
        hole = float(np.linalg.norm(drawn - drone, axis=1).min())
        met = f"{hole:.0f} m from the drone, {met}"
    seconds = len(frames) * FRAME_MS / 1000
    text = caption(number, title, length, width, seconds, share, met)

    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=SKY)
    plot = fig.add_axes([0, 0, 1, 1])
    images = []
    for points, mode, age in frames:
        plot.clear()
        plot.set_facecolor(SKY)
        plot.set_xlim(0, WIDTH)
        plot.set_ylim(0, HEIGHT)
        plot.axis("off")
        draw_scene(plot, eye, right, up, forward, shot_height, truck_center)
        draw_bolt(plot, points, mode, age, eye, right, up, forward)
        plot.text(0.02, 0.04, text, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    images = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in images]
    name = OUTPUT / f"mandel3d_thunder_{number:02d}.gif"
    images[0].save(name, save_all=True, append_images=images[1:], duration=FRAME_MS, loop=0)
    print(f"thunder {number:02d}  {title:<22} {seconds:4.2f} s   {name.name}")
    print(f"    {length:.1f} m by {width:.1f} m    {met}")
    print(f"    jump {share:.2f} of the picture width    {len(drawn)} points")
    return name


direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
rim = find_rim(np.array([C1, 0.0, 0.0]), direction)
c = np.array([C1, 0.0, 0.0]) + DEPTH * rim * direction
place = orbits(ring_points(direction), c)
stop = thin_arc_step(place)
cen, axes = frame_of(place[stop])
bow, shot_height = layout_bow(place, stop, cen, axes)
kept = one_copy(bow)
bow_points = bow[kept]

arm_index = kept[bow[kept, 0] >= ARM_FROM]
arm = bow[arm_index]
# The return half leaves the strike and walks back. That is the piece peeled up.
tip = arm[np.argmax(arm[:, 0])]
# Indices in the original ring, so "return" is past the strike along the ring.
ring_index = arm_index
strike_at = ring_index[np.argmax(bow[ring_index, 0])]
returning = ring_index[ring_index > strike_at]
returning = returning[np.linalg.norm(bow[returning] - tip, axis=1) <= BRANCH_METRES]
branch = peel_up(bow[returning], tip, BRANCH_ANGLE)
down = stand_on_roof(arm, np.array([SHOT, TRUCK[2] / 2, 0.0]))

truck_center = np.array([SHOT, TRUCK[2] / 2, 0.0])
look = np.array([SHOT / 2, shot_height, 0.0])
eye, right, up, forward = camera(look)
clouds = {"bow": bow_points, "arm": arm, "branch": branch, "down": down}

OUTPUT.mkdir(exist_ok=True)
knot = len(kept) - len(arm_index)
print(f"c = ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}). The bolt is step {stop}, and no later step.")
print(f"Shot line at {shot_height:.1f} m. The knot is {knot} points before {ARM_FROM:.0f} m. "
      f"The arm is {len(arm_index)} points.")
print(f"Each picture ends inside 0.5 s. A jump is a share of the {WIDTH} px width.")
for number, (title, kind) in enumerate(VARIANTS, start=1):
    render(number, title, kind, clouds, eye, right, up, forward, shot_height, truck_center)
print("Saved in", OUTPUT)
