"""The bow and the fork together, from the drone.

The bow is mandel3d_thunder_01: the whole step-7 arc, knot at the drone
and arm to the truck. The fork is mandel3d_thunder_04: the return half of
the arm, peeled up off the strike. Both are the same step. Nothing moves.

The camera is the chase camera, 6.5 m behind the drone and 1.9 m above it,
looking along the shot. The field is the chase field, 60° vertical.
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
ARC_FIT = 36.0
ARC_START = 1.0
ARM_FROM = 9.0
BRANCH_METRES = 16.0
BRANCH_ANGLE = 52.0
GROUND_CLEAR = 0.5
GAP = 0.5

TRUCK = (6.0, 2.0, 2.5)
DRONE_RADIUS = 0.6
CHASE_BEHIND = 6.5          # metres behind the drone, the game chase camera
CHASE_ABOVE = 1.9           # metres above the drone
FOV = 60.0
WIDTH, HEIGHT = 640, 360
FRAME_MS = 70
HOLD_FRAMES = 6             # 0.42 s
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
TRUCK_EDGE = "#d9c7a4"
DRONE_EDGE = "#f4efe6"
TEXT = "#f4efe6"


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
    cen = np.median(points, axis=0)
    sample = points - cen
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]].copy()
    along = sample @ axes[:, 0]
    far = np.argmax(np.linalg.norm(sample, axis=1))
    if along[far] < 0:
        axes[:, 0] *= -1
        along = -along
    side = sample @ axes[:, 1]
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
    return max(found)[1]


def layout_bow(place, step, cen, axes):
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
    alive = np.where(np.isfinite(world[:, 0]))[0]
    key = np.round(world[alive], 4)
    _, unique = np.unique(key, axis=0, return_index=True)
    return alive[np.sort(unique)]


def peel_up(points, tip, angle):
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


def arc_size(points):
    cen = np.median(points, axis=0)
    sample = points - cen
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]]
    coords = sample @ axes
    spans = np.percentile(coords, 95, axis=0) - np.percentile(coords, 5, axis=0)
    return float(spans[0]), float(spans[1])


def truck_gap(points, truck_center):
    half = np.array([TRUCK[0] / 2, TRUCK[2] / 2, TRUCK[1] / 2])
    outside = np.maximum(np.abs(points - truck_center) - half, 0.0)
    return float(np.linalg.norm(outside, axis=1).min())


def chase_camera(drone, truck_center):
    """Eye behind and above the drone, looking at the truck. Forward is the shot."""
    eye = drone + np.array([-CHASE_BEHIND, CHASE_ABOVE, 0.0])
    forward = truck_center - eye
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


def box_wire(plot, center, size, eye, right, up, forward, color, zorder=2):
    hx, hy, hz = size[0] / 2, size[2] / 2, size[1] / 2
    corners = []
    for x in (-hx, hx):
        for y in (-hy, hy):
            for z in (-hz, hz):
                corners.append(center + np.array([x, y, z]))

    def index(ix, iy, iz):
        return ix * 4 + iy * 2 + iz

    for ix, iy, iz, axis in (
        (0, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 1, 0),
        (0, 0, 0, 1), (1, 0, 0, 1), (0, 0, 1, 1), (1, 0, 1, 1),
        (0, 0, 0, 2), (1, 0, 0, 2), (0, 1, 0, 2), (1, 1, 0, 2),
    ):
        bit = (4, 2, 1)[axis]
        draw_segment(plot, corners[index(ix, iy, iz)], corners[index(ix, iy, iz) ^ bit],
                     eye, right, up, forward, color, 1.4, zorder)


def octahedron(plot, center, radius, eye, right, up, forward, color):
    arm = radius * np.eye(3)
    verts = [center + arm[i] for i in range(3)] + [center - arm[i] for i in range(3)]
    for i in range(3):
        for j in range(i + 1, 3):
            draw_segment(plot, verts[i], verts[j], eye, right, up, forward, color, 1.2)
            draw_segment(plot, verts[i], verts[j + 3], eye, right, up, forward, color, 1.2)
            draw_segment(plot, verts[i + 3], verts[j], eye, right, up, forward, color, 1.2)
            draw_segment(plot, verts[i + 3], verts[j + 3], eye, right, up, forward, color, 1.2)


def draw_ground(plot, eye, right, up, forward):
    for x in range(-10, 71, 10):
        draw_segment(plot, np.array([x, 0.0, -24.0]), np.array([x, 0.0, 24.0]),
                     eye, right, up, forward, GROUND_LINE, 0.4, zorder=0)
    for z in range(-24, 25, 8):
        draw_segment(plot, np.array([-10.0, 0.0, z]), np.array([70.0, 0.0, z]),
                     eye, right, up, forward, GROUND_LINE, 0.4, zorder=0)
    road = np.array([[-2.0, 0.04, -2.6], [55.0, 0.04, -2.6], [55.0, 0.04, 2.6], [-2.0, 0.04, 2.6]])
    if np.all((road - eye) @ forward > 0.4):
        px, py, _ = project(road, eye, right, up, forward)
        plot.fill(px, py, color=ROAD, zorder=0)


def draw_bolt(plot, points, tip, eye, right, up, forward):
    reach = np.linalg.norm(points - tip, axis=1)
    shade = np.clip(reach / max(np.percentile(reach, 95), 1e-6), 0, 1)
    colors = heat(shade)
    colors[:, 3] = 0.92
    px, py, depth = project(points, eye, right, up, forward)
    keep = depth > 0.5
    if keep.sum() == 0:
        return
    diameter = (DROP * (1.25 - 0.35 * shade[keep])) / depth[keep] * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
    area = (diameter * 72 / 100) ** 2
    order = np.argsort(depth[keep])[::-1]
    plot.scatter(px[keep][order], py[keep][order], s=area[order],
                 c=colors[keep][order], linewidths=0, zorder=3)


heat = LinearSegmentedColormap.from_list("dry", PALETTE)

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
tip = bow[arm_index][np.argmax(bow[arm_index, 0])]
strike_at = arm_index[np.argmax(bow[arm_index, 0])]
returning = arm_index[arm_index > strike_at]
returning = returning[np.linalg.norm(bow[returning] - tip, axis=1) <= BRANCH_METRES]
branch = peel_up(bow[returning], tip, BRANCH_ANGLE)
bolt = np.vstack([bow_points, branch])

drone = np.array([0.0, shot_height, 0.0])
truck_center = np.array([SHOT, TRUCK[2] / 2, 0.0])
eye, right, up, forward = chase_camera(drone, truck_center)

length, width = arc_size(bolt)
fork = float(np.linalg.norm(branch - tip, axis=1).max())
gap = truck_gap(bolt, truck_center)
met = "meets the truck" if gap <= GAP else f"ends {gap:.1f} m short"
seconds = HOLD_FRAMES * FRAME_MS / 1000
text = (f"bow and fork, from the drone\n"
        f"{length:.1f} m by {width:.1f} m    fork {fork:.0f} m, {met}\n"
        f"{seconds:.2f} s    jump 0.00    {CHASE_BEHIND:.1f} m behind, {CHASE_ABOVE:.1f} m above")

fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=SKY)
plot = fig.add_axes([0, 0, 1, 1])
images = []
for _ in range(HOLD_FRAMES):
    plot.clear()
    plot.set_facecolor(SKY)
    plot.set_xlim(0, WIDTH)
    plot.set_ylim(0, HEIGHT)
    plot.axis("off")
    draw_ground(plot, eye, right, up, forward)
    octahedron(plot, drone, DRONE_RADIUS, eye, right, up, forward, DRONE_EDGE)
    draw_bolt(plot, bolt, tip, eye, right, up, forward)
    # The strike sits on the truck. Draw the box after it so the target stays visible.
    box_wire(plot, truck_center, TRUCK, eye, right, up, forward, TRUCK_EDGE, zorder=4)
    plot.text(0.02, 0.04, text, transform=plot.transAxes, color=TEXT,
              fontsize=8, va="bottom", ha="left", family="sans-serif")
    fig.canvas.draw()
    images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
plt.close(fig)

images = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in images]
OUTPUT.mkdir(exist_ok=True)
name = OUTPUT / "mandel3d_thunder_drone.gif"
images[0].save(name, save_all=True, append_images=images[1:], duration=FRAME_MS, loop=0)
print(f"c = ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}). Step {stop}. Bow plus the fork.")
print(f"Chase camera {CHASE_BEHIND:.1f} m behind the drone and {CHASE_ABOVE:.1f} m above it, "
      f"looking at the truck.")
print(f"thunder drone  {seconds:4.2f} s   {name.name}")
print(f"    {length:.1f} m by {width:.1f} m    fork {fork:.0f} m, {met}")
print(f"    jump 0.00 of the picture width    {len(bow_points)} bow points, {len(branch)} fork points")
print("Saved in", OUTPUT)
