"""3D Mandelbrot experiment: the missile trail from the ring in mandel3d_julia_02.

Number system:  x^2 = x,  y^2 = -x,  z^2 = -x - T*y,  yz = (T/2)*z
Iteration:      p -> p^2 + c,  with c fixed and the start a ring

The ring is the one from that GIF. c1 = 0, depth 0.99, radius 0.45, centred
at 0. It opens into an arc. The arc is laid along a shot of SHOT metres, from
a drone-sized mark to the 6 m truck, in one fixed frame, so a later swing
stays a swing. The frame is the arc at the step where it is longest and still
thin. That step is scaled to ARC_FIT metres, which is still inside the shot.

A point has left the path when the body of the arc is no longer in the shot:
the 5th-to-95th percentile along the shot falls outside 0..SHOT, or the 95th
percentile of the distance to the shot line is more than PATH_CROSS. The bow
of the long arc is a few metres. The next step is tens of metres. PATH_CROSS
sits between those.

Six animations, mandel3d_missile_01.gif and so on. Each picture carries the
step where the arc leaves the path, the length and the width while it is still
inside, and the largest jump of any drawn point in one step as a share of the
picture width.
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
ANGLE = 0.6                 # direction from the axis to the rim, radians
DEPTH = 0.99                # 1 is the rim. Same c as mandel3d_julia_02
RING_RADIUS = 0.45
POINTS = 180
FAR = 8.0                   # past this length the orbit has flown off
STEPS = 18
INSIDE_ITER = 300
THIN = 0.20                 # width / length below this is still an arc, not a swing

SHOT = 40.0                 # metres, drone mark to the truck
ARC_FIT = 36.0              # metres of that shot taken by the arc while it is inside
ARC_START = 1.0             # metres, where the tail of that arc sits, just past the drone
PATH_CROSS = 6.0            # metres off the shot line. The bow fits; the swing does not
TRAIL_METRES = 20.0         # the trail keeps this much of the arc, at the missile end
LAUNCH_METRES = 2.0
LAUNCH_FRAMES = 4           # 4 * FRAME_MS = 0.28 s, inside 0.3 s
MISS_METRES = 1.5           # shorter than the truck, and shorter than a hit on it
MISS_FROM = 2               # first step that has opened into a short arc
MISS_FRAMES = 5             # 5 * FRAME_MS = 0.35 s, inside 0.4 s
GROUND_CLEAR = 0.5          # the long arc stays at least this far above the road
MISS_HEIGHT = 0.35          # the miss lies on the ground
MISS_GAP = 2.5              # metres of road between the miss and the truck's nose

TRUCK = (6.0, 2.0, 2.5)     # length, width, height
DRONE_RADIUS = 0.6          # the drone in the game. The mark is this big
FOV = 60.0                  # vertical field, degrees, the chase camera
ELEVATION = 14.0
DISTANCE = 40.0
WIDTH, HEIGHT = 640, 360
FRAME_MS = 70
HOLD = 4
DROP = 1.0                  # metres. Shorter shapes use a smaller droplet, so a 2 m launch stays a launch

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

# kind selects the picture. The arc layouts are built once, below.
VARIANTS = [
    ("arc stopped in the path", "arc"),
    ("two steps further", "swing"),
    ("launch, about 2 m", "launch"),
    ("trail born at the missile", "trail"),
    ("miss on the ground", "miss"),
    ("launch, trail and truck", "together"),
]


def find_rim(center, direction):
    """Distance from center to the last point along direction still inside the set."""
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
    """A ring of RING_RADIUS centred at 0, across the rim direction."""
    helper = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(helper, direction)) > 0.9:
        helper = np.array([0.0, 1.0, 0.0])
    across = np.cross(direction, helper)
    across /= np.linalg.norm(across)
    around = np.cross(direction, across)
    angle = np.linspace(0, 2 * np.pi, POINTS, endpoint=False)
    return RING_RADIUS * (np.cos(angle)[:, None] * across + np.sin(angle)[:, None] * around)


def orbits(starts, c):
    """place[step, point] begins with the ring itself. A flown-off point is nan and stays nan."""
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
    """Axes of this cloud. Axis 0 runs out to the far end of the arc, the missile end."""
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


def thin_arc_steps(place):
    """Steps whose own shape is still a thin arc, and the longest of those."""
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
    return max(found)[1], [step for _, step in found]


def layout(place, step, cen, axes, scale, shift, height, ground):
    """World positions. ground lays the arc flat. A flown-off point stays nan."""
    local = (place[step] - cen) @ axes
    world = np.full((len(place[step]), 3), np.nan)
    alive = np.isfinite(local[:, 0])
    along = local[alive, 0] * scale + shift
    if ground:
        side = height + local[alive, 2] * scale
        thick = local[alive, 1] * scale
    else:
        side = height + local[alive, 1] * scale
        thick = local[alive, 2] * scale
    world[alive, 0] = along
    world[alive, 1] = side
    world[alive, 2] = thick
    return world


def fit_flight(place, step, cen, axes, metres, x_tail):
    """Scale so this step's end-to-end length is `metres`, tail at x_tail. Height clears the road."""
    local = (place[step] - cen) @ axes
    along = local[:, 0]
    full = float(along.max() - along.min())
    scale = metres / full
    shift = x_tail - float(along.min()) * scale
    height = GROUND_CLEAR - float(local[:, 1].min()) * scale
    return scale, shift, height


def fit_span(place, step, cen, axes, metres, x_at, at):
    """Scale so this step is `metres` end to end. `at` is 'tail' or 'middle'."""
    local = (place[step] - cen) @ axes
    along = local[:, 0]
    full = float(along.max() - along.min())
    scale = metres / full
    anchor = float(along.min()) if at == "tail" else float(np.median(along))
    shift = x_at - anchor * scale
    return scale, shift


def arc_size(points):
    """Length and width, 5th to 95th percentile on the arc's own axes, in metres."""
    if len(points) < 5:
        return 0.0, 0.0
    cen = np.median(points, axis=0)
    sample = points - cen
    values, vectors = np.linalg.eigh(np.cov(sample.T))
    axes = vectors[:, np.argsort(values)[::-1]]
    coords = sample @ axes
    spans = np.percentile(coords, 95, axis=0) - np.percentile(coords, 5, axis=0)
    return float(spans[0]), float(spans[1])


def on_path(points, shot_height):
    """The body of the cloud still lies in the shot corridor."""
    if len(points) < 5:
        return False
    x5, x95 = np.percentile(points[:, 0], [5, 95])
    cross = np.hypot(points[:, 1] - shot_height, points[:, 2])
    return bool(x5 >= 0.0 and x95 <= SHOT and np.percentile(cross, 95) <= PATH_CROSS)


def path_report(worlds, shot_height):
    """Leave-step, and the length and width at the longest step still inside.

    The leave step is the first step after that longest one where the arc is
    outside. None if it does not leave within the run.
    """
    inside = []
    sizes = []
    for world in worlds:
        points = world[np.isfinite(world[:, 0])]
        sizes.append(arc_size(points))
        inside.append(on_path(points, shot_height))
    best = None
    for step, ok in enumerate(inside):
        if ok and (best is None or sizes[step][0] > sizes[best][0]):
            best = step
    if best is None:
        return None, 0.0, 0.0, None
    leave = None
    for step in range(best + 1, len(worlds)):
        if not inside[step]:
            leave = step
            break
    length, width = sizes[best]
    return leave, length, width, best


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
    """Largest move of one point, in pixels, divided by the picture width.

    Points drawn on both frames and still in front of the camera. The share
    can pass 1 when a point crosses more than the frame.
    """
    both = np.isfinite(before[:, 0]) & np.isfinite(after[:, 0])
    if both.sum() == 0:
        return 0.0
    _, _, za = project(before[both], eye, right, up, forward)
    pxb, pyb, zb = project(after[both], eye, right, up, forward)
    pxa, pya, _ = project(before[both], eye, right, up, forward)
    front = (za > 0.4) & (zb > 0.4)
    if front.sum() == 0:
        return 0.0
    distance = np.hypot(pxb[front] - pxa[front], pyb[front] - pya[front])
    return float(distance.max() / WIDTH)


def largest_jump(frames, eye, right, up, forward):
    """frames is a list of arrays, one per drawn set, shape (n, 3), nan if not drawn.

    Holds repeat a step and are not a jump. Returns the share and the step it happens on.
    """
    best = 0.0
    at = None
    for step in range(1, len(frames)):
        share = 0.0
        for before, after in zip(frames[step - 1], frames[step]):
            share = max(share, jump_share(before, after, eye, right, up, forward))
        if share > best:
            best = share
            at = step
    return best, at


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
    """A drone-sized mark: six points, every pair that is not a straight line through the middle."""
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


def droplet_size(points):
    """A short arc gets a small droplet, or the launch and the miss become one ball."""
    if len(points) < 2:
        return DROP
    length = float(np.percentile(points[:, 0], 95) - np.percentile(points[:, 0], 5))
    return min(DROP, max(0.4, length / 6))


def draw_cloud(plot, world, eye, right, up, forward):
    """Droplets. Hot white at the missile end, ash at the tail.

    Squaring sends a point and its opposite to the same place, so from step 1
    the ring is drawn twice. One copy is enough.
    """
    alive = np.isfinite(world[:, 0])
    if alive.sum() == 0:
        return
    points = world[alive]
    key = np.round(points, 4)
    _, index = np.unique(key, axis=0, return_index=True)
    points = points[np.sort(index)]
    head = float(np.max(points[:, 0]))
    tail = float(np.min(points[:, 0]))
    span = max(head - tail, 1e-6)
    age = np.clip((head - points[:, 0]) / span, 0, 1)
    px, py, depth = project(points, eye, right, up, forward)
    keep = depth > 0.4
    if keep.sum() == 0:
        return
    colors = heat(age[keep])
    colors[:, 3] = 0.9
    drop = droplet_size(points)
    diameter = (drop * (1.15 - 0.35 * age[keep])) / depth[keep] * (HEIGHT / 2) / np.tan(np.radians(FOV) / 2)
    area = (diameter * 72 / 100) ** 2
    order = np.argsort(depth[keep])[::-1]
    plot.scatter(px[keep][order], py[keep][order], s=area[order],
                 c=colors[order], linewidths=0, zorder=3)


def trail_window(world):
    """Points at the missile end. The tail dies once the arc is longer than the trail."""
    kept = world.copy()
    alive = np.isfinite(kept[:, 0])
    if alive.sum() == 0:
        return kept
    head = np.nanmax(kept[:, 0])
    drop = alive & (kept[:, 0] < head - TRAIL_METRES)
    kept[drop] = np.nan
    return kept


def shown_steps(kind, stop):
    """Iteration steps played in this GIF. A repeated last step is the hold, added by the caller."""
    if kind == "arc":
        return list(range(stop + 1))
    if kind == "swing":
        return list(range(min(stop + 3, STEPS)))
    if kind == "launch":
        return list(range(LAUNCH_FRAMES))
    if kind == "trail":
        return list(range(stop + 1))
    if kind == "miss":
        return list(range(MISS_FROM, MISS_FROM + MISS_FRAMES))
    return list(range(stop + 1))


def clouds_at(kind, step, flight, launch, miss):
    """The arrays drawn on this step, each aligned to the ring so a jump is the same point."""
    if kind == "arc":
        return [flight[step]]
    if kind == "swing":
        return [flight[min(step, STEPS - 1)]]
    if kind == "launch":
        return [launch[step]]
    if kind == "trail":
        return [trail_window(flight[step])]
    if kind == "miss":
        return [miss[step]]
    # The launch plays out, then stays, so the held frame has launch, trail and truck.
    launch_step = min(step, LAUNCH_FRAMES - 1)
    return [trail_window(flight[step]), launch[launch_step]]


def hold_for(kind):
    """Launch and miss are gone inside their limit, so they are not held."""
    if kind in ("launch", "miss"):
        return 0
    return HOLD


def shown_inside(worlds, steps, shot_height):
    """Length and width of the longest step this GIF actually draws that is still inside."""
    best = None
    for step in steps:
        points = worlds[step][np.isfinite(worlds[step][:, 0])]
        if not on_path(points, shot_height):
            continue
        length, width = arc_size(points)
        if best is None or length > best[0]:
            best = (length, width, step)
    if best is None:
        return 0.0, 0.0, None
    return best


def caption_for(number, title, leave, length, width, share):
    if leave is None:
        left = "stays inside the path"
    else:
        left = f"leaves at step {leave}"
    return (f"{number:02d}  {title}\n"
            f"{left}    inside {length:.1f} m by {width:.1f} m\n"
            f"jump {share:.2f} of the picture width")


heat = LinearSegmentedColormap.from_list("dry", PALETTE)


def render(number, title, kind, frames, leave, length, width, eye, right, up, forward,
           shot_height, truck_center):
    steps = shown_steps(kind, frames["stop"])
    sequence = []
    for step in steps:
        sequence.append(clouds_at(kind, step, frames["flight"], frames["launch"], frames["miss"]))
    share, jump_step = largest_jump(sequence, eye, right, up, forward)
    shown = sequence + [sequence[-1]] * hold_for(kind)

    fig = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100, facecolor=SKY)
    plot = fig.add_axes([0, 0, 1, 1])
    images = []
    text = caption_for(number, title, leave, length, width, share)
    for drawn in shown:
        plot.clear()
        plot.set_facecolor(SKY)
        plot.set_xlim(0, WIDTH)
        plot.set_ylim(0, HEIGHT)
        plot.axis("off")
        draw_scene(plot, eye, right, up, forward, shot_height, truck_center)
        for world in drawn:
            draw_cloud(plot, world, eye, right, up, forward)
        plot.text(0.02, 0.04, text, transform=plot.transAxes, color=TEXT,
                  fontsize=8, va="bottom", ha="left", family="sans-serif")
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    plt.close(fig)

    images = [frame.quantize(colors=64, dither=Image.Dither.NONE) for frame in images]
    name = OUTPUT / f"mandel3d_missile_{number:02d}.gif"
    images[0].save(name, save_all=True, append_images=images[1:], duration=FRAME_MS, loop=0)
    seconds = len(images) * FRAME_MS / 1000
    where = "no jump" if jump_step is None else f"step {jump_step - 1} to {jump_step}"
    left = "stays inside" if leave is None else f"leaves at step {leave}"
    print(f"missile {number:02d}  {title:<26} {seconds:4.2f} s   {name.name}")
    print(f"    {left}    inside {length:.1f} m long, {width:.1f} m wide")
    print(f"    largest jump {share:.2f} of the picture width, {where}")
    return name


direction = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
center = np.array([C1, 0.0, 0.0])
rim = find_rim(center, direction)
c = center + DEPTH * rim * direction
place = orbits(ring_points(direction), c)

stop, thin_steps = thin_arc_steps(place)
cen, axes = frame_of(place[stop])
scale, shift, flight_height = fit_flight(place, stop, cen, axes, ARC_FIT, ARC_START)
flight = [layout(place, step, cen, axes, scale, shift, flight_height, ground=False) for step in range(STEPS)]

launch_cen, launch_axes = frame_of(place[LAUNCH_FRAMES - 1][np.isfinite(place[LAUNCH_FRAMES - 1, :, 0])])
launch_scale, launch_shift = fit_span(place, LAUNCH_FRAMES - 1, launch_cen, launch_axes,
                                      LAUNCH_METRES, DRONE_RADIUS, "tail")
launch = [layout(place, step, launch_cen, launch_axes, launch_scale, launch_shift,
                 flight_height, ground=False) for step in range(STEPS)]

miss_last = MISS_FROM + MISS_FRAMES - 1
miss_cen, miss_axes = frame_of(place[miss_last][np.isfinite(place[miss_last, :, 0])])
truck_center = np.array([SHOT, TRUCK[2] / 2, 0.0])
miss_x = truck_center[0] - TRUCK[0] / 2 - MISS_GAP - MISS_METRES / 2
miss_scale, miss_shift = fit_span(place, miss_last, miss_cen, miss_axes, MISS_METRES, miss_x, "middle")
miss = [layout(place, step, miss_cen, miss_axes, miss_scale, miss_shift,
               MISS_HEIGHT, ground=True) for step in range(STEPS)]

# The shot line is at the arc's median height. The truck stands on the road at the far end.
shot_height = flight_height
look = np.array([SHOT / 2, shot_height, 0.0])
eye, right, up, forward = camera(look)

flight_report = path_report(flight, shot_height)
launch_report = path_report(launch, shot_height)
miss_report = path_report(miss, shot_height)
reports = {
    "arc": flight_report,
    "swing": flight_report,
    "launch": launch_report,
    "trail": flight_report,
    "miss": miss_report,
    "together": flight_report,
}

OUTPUT.mkdir(exist_ok=True)
print(f"c = ({c[0]:.3f}, {c[1]:.3f}, {c[2]:.3f}), rim {rim:.3f}, depth {DEPTH}")
print(f"Step 0 is the ring. Thin arc at steps {thin_steps}. Longest is step {stop}.")
print(f"That step is fitted to {ARC_FIT:.0f} m, from {ARC_START:.0f} m to "
      f"{ARC_START + ARC_FIT:.0f} m, inside the {SHOT:.0f} m shot.")
print(f"Shot line at {shot_height:.1f} m. A step is inside while its body stays in "
      f"0..{SHOT:.0f} m and within {PATH_CROSS:.0f} m of the line.")
print("Trail layout, each step:")
for step, world in enumerate(flight):
    points = world[np.isfinite(world[:, 0])]
    length, width = arc_size(points)
    state = "inside" if on_path(points, shot_height) else "outside"
    jump = ""
    if step:
        share = jump_share(flight[step - 1], world, eye, right, up, forward)
        jump = f"   jump {share:.2f}"
    print(f"    step {step:2d}  {state:<7}  {length:5.1f} m long  {width:5.1f} m wide  "
          f"{len(points):3d} points{jump}")

built = {
    "stop": stop,
    "flight": flight,
    "launch": launch,
    "miss": miss,
}
visible = trail_window(flight[stop])
visible_points = visible[np.isfinite(visible[:, 0])]
trail_length, trail_width = arc_size(visible_points)
print(f"At step {stop} the trail keeps {TRAIL_METRES:.0f} m at the missile end: "
      f"{trail_length:.1f} m long, {trail_width:.1f} m wide, {len(visible_points)} points.")

layout_of = {
    "arc": flight,
    "swing": flight,
    "launch": launch,
    "trail": flight,
    "miss": miss,
    "together": flight,
}
for number, (title, kind) in enumerate(VARIANTS, start=1):
    leave = reports[kind][0]
    steps = shown_steps(kind, stop)
    length, width, _at = shown_inside(layout_of[kind], steps, shot_height)
    render(number, title, kind, built, leave, length, width, eye, right, up, forward,
           shot_height, truck_center)
print("Saved in", OUTPUT)
