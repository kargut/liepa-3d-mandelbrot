# Hits on trucks and bridges

Notes for the next course of Liepa Drone. The five posts and the gate course are finished work. This file is the later search for blasts, smoke and the air around a missile, and the two tests already run. It is not a post yet.

The game code is in `liepa-drone`. These pictures stay in this repository. Each script stands alone. The settings are at the top, in capitals. Pictures go to `python/output/`.

## The course

The player shoots at bridges and trucks. The fractal is what a shot does to those objects. On the gate course the fractal is the target itself: a fire ring to crash into, a water splash to shoot, a ripple when it dies.

A truck is one small body, about 6 m long, 2 m wide and 2.5 m tall. That is the same order as the current targets, which are balls of radius 2 m. A bridge scar in these tests is a band 30 m long, 4 m wide and 3 m tall, on a deck whose top is at 4 m. Three scars sit end to end, 90 m of deck. The drone radius in the game is 0.6 m. A shot today is an instant line, range 100 m, and the next shot is ready 0.5 s later.

The player aims with taps, so each picture has to answer a question before that next tap:

- Did the missile leave the drone?
- Where did it go?
- Did it hit the truck?
- Did it mark the span?

The camera in the pictures is the chase camera's vertical field, 60°, set 14° above the look point, in a 16:9 frame of 640 × 360. "From 40 m" means 40 m from the look point. From 15 m the same truck fills more of the frame. The chase camera in the game sits 6.5 m behind the drone and 1.9 m above it. These pictures put the camera at the stated distance from the target, not behind a drone.

Water hits in the gate course are blue, green and white. Fire targets are red and yellow. These tests use a dry palette, heat white through sand into grey: `#fff6ea`, `#f0d2a4`, `#d4924a`, `#8a6a48`, `#4a4038`. The sky is `#3e4e64`.

The rule is the one the series settled on, `y² = −x`, `z² = −x − 0.3y`, `yz = 0.15z`:

```python
T = 0.3
a, b, z = (a*a - b*b - z*z + c1,
           2*a*b - T*z*z + c2,
           2*a*z + T*b*z + c3)
```

`c1 = 0` has one body. `c1 = −0.125` has three. A missile effect built at `c1 = −0.125` breaks into three clumps unless that is the shape you want. The rim at `c1 = 0`, along the direction used here (0.6 radians in the yz plane), is 0.635 from the axis.

## What was going to be tested

Three experiments, in this order. The first has been run. The second and the third have not, except for what the Julia sets already showed.

1. **One death, two layouts.** The same cloud just outside the rim, laid as a truck and as a band on a deck. Does one read as a truck hit and the other as a span hit?
2. **The missile.** A short-lived shape at the drone (the launch), a line along the shot (the trail), and a small mark where a miss meets the ground or the deck.
3. **Smoke that stays on the wreck.** A cloud in the long-life band, a few points replaced each frame, still readable 0.5 s after the hit and still there a few seconds later. Truck smoke is a column. Bridge smoke is a low sheet along the deck.

## Test 1. One cloud, truck and bridge

Script: `python/mandel3d_truck_bridge.py`. Pictures: `mandel3d_truck_bridge_01.gif` to `_06.gif`.

The iteration starts at `(0, 0, 0)`, as in the posts. The cloud is 180 points at `c1 = 0`, depths 1.02 to 1.20 (1 is the rim), offset across the rim by at most 0.025 so the depth holds. A point is removed the first time it is more than 1 from the body, and it does not come back. Half are gone at step 9. 90% are gone at step 12. One point of the 180 is still there at step 24.

The cloud is a sheet. Its half-widths are 0.763, 0.628 and 0.025. On the truck the sheet stands up, fitted to the length and the height. On the bridge it lies on the deck, fitted to the length and the width. The thin axis stays 0.45 m. Stretching that axis up to the box turns a later wobble into a tower. The first render did that, and the pictures were columns. The GIFs in `python/output/` are the render after the thin axis was kept thin.

Variants 1 to 5 run for 1.5 s. Variant 6 is the same pair as variant 5, played in 0.6 s.

| GIF | Frame | Step 1 | Step 9, half gone | Step 12, 90% gone |
|---|---|---|---|---|
| 01 | Truck from 40 m | spread 0.2 m | 0.7 m, 36 points | 2.2 m, 8 points |
| 02 | Truck from 15 m | 0.2 m | 0.7 m | 2.2 m |
| 03 | Bridge from 40 m | 2 m long, 0.3 m high | 7 m long, 0.2 m high | 12 m long, 0.7 m high |
| 04 | Three scars from 40 m | one scar 5 m, the three span 33 m | one scar 12 m, span 24 m | span 53 m, from the last few points |
| 05 | Truck and bridge, 40 m | truck 0.2 m, bridge 2 m × 0.3 m | truck 0.7 m, bridge 7 m × 0.2 m | truck 2.2 m, bridge 12 m × 0.7 m |
| 06 | The same pair in 0.6 s | same as 05 | the life is the same | over before the next shot |

Spread is the radius that holds 90% of the remaining droplets, in metres. Bridge length and height are the 5th-to-95th percentile of the points still drawn.

The points move together. Giving the sheet a longer box moves a small puff inside that box. It does not draw a scar the length of the deck. From 40 m the truck puff is a speck in the 6 m box. From 15 m it is a puff in the box, and it shifts from step to step. The bridge mark stays under a metre high, so it does sit on the deck, and it is only a few metres of a 30 m span. Three scars read as three puffs, not as one broken span. In 0.6 s the puff is there and then gone.

A bridge hit needs many of these puffs placed along the span, or a different construction whose points do not share one orbit from the origin. A truck hit can be this one puff, seen from about 15 m.

## Test 2. Six Julia sets

Script: `python/mandel3d_julia_truck.py`. Pictures: `mandel3d_julia_01.gif` to `_06.gif`.

A Julia set fixes `c` and varies the start. The posts start every orbit at `(0, 0, 0)`. Here the 180 points start in a ball, a ring or a line, and `c` stays put. The starting cloud is fitted to the truck silhouette and to the deck, in one frame, from 40 m. A point leaves when its length passes 8. Each GIF runs 1.5 s.

A thin axis of the start keeps the long axis's scale. Dividing by a width of about 0 would turn the ring and the line into towers. That happened in a first render of this script. The GIFs in `python/output/` use the long axis's scale on a thin axis.

| GIF | `c` and the start | Still at step 18 | What remains, and what it did |
|---|---|---|---|
| 01 | `c1 = 0`, depth 0.60, ball of radius 0.45 at 0 | 180 | Shrinks to a point. Truck spread 3.1 m, then 0. Bridge 30 m long, then 0. |
| 02 | `c1 = 0`, depth 0.99, ring of radius 0.45 at 0. `c ≈ (0, 0.519, 0.355)` | 114 | The ring opens into an arc that swings off the deck. Survivors settle: truck spread 1.0 m, bridge 7 m long and 5.2 m high. |
| 03 | `c1 = 0`, depth 1.15, ball of radius 0.50 at 0 | 83 | Breaks apart. Truck spread ends at 15 m. Bridge ends 87 m long. |
| 04 | `c1 = −0.125`, depth 0.99, ball of radius 0.50 at 0 | 72 | Half are gone at step 14 (89 points still drawn). Truck spread 6.2 m. Bridge still 26 m long, risen to 8.4 m. |
| 05 | `c1 = −0.125`, depth 1.08, ball of radius 0.28 centred on `c` | 11 | Half are gone at step 8. Truck spread already 34 m. The bridge figure is hundreds of metres, off the deck. |
| 06 | `c1 = −0.45`, depth 0.99, line of half-length 0.90 through 0 | 140 | The line bends into a hook and sheds. Truck spread stays 2.8 m. Bridge mark shortens to 13 m and rises to 18 m. |

Depth 1 is the rim along the same direction as test 1.

Two of these belong on a target.

- **01** pulls together and stays. Every point is still there at step 18, in one spot. On the bridge the 30 m fill becomes a point on the deck. On the truck it becomes a point in the box. This is a hit settling to a dot.
- **04** still occupies the span while it dies. At half gone, the truck cloud is about the size of the truck, and the bridge cloud is still about as long as the deck. It has risen to 8 m, so it is a burst standing on the span.

**02** is the first shape with a direction. The ring becomes an arc, the arc leaves the deck, and what remains is a 7 m patch. **03** and **05** throw the points clear of both targets. **05** has done that by step 8. **06** stays small on the truck. On the bridge it becomes a hook that climbs off the deck.

## What the next experiment is

The missile trail, from the ring of `mandel3d_julia_02.gif`.

The question: if that arc is laid along a shot, and the animation stops while the arc is still along the line of fire, does it read as a trail? The same ring, cut off early and drawn small at the drone, is the launch. The same arc, cut off on the ground, is a miss. A miss has to stay smaller and shorter than a hit on the truck.

Keep this `c`: `c1 = 0`, depth 0.99, ring of radius 0.45 centred at 0. Frame it from 40 m, with the chase field of 60°. Put a drone-sized mark at one end of a shot about 40 m long, and the 6 m truck at the other. Six animations:

1. The arc alone, along the shot, stopped at the step where it is longest and still inside the 40 m path.
2. The same arc played two steps further, so the swing that leaves the path is visible, as the limit.
3. A launch: the first steps of the same ring, a cone or a short arc about 2 m long at the start of the shot, gone inside 0.3 s.
4. A trail: points born at the missile end and dying as the arc grows, so the line has a length.
5. A miss: the short arc lying on the ground, gone inside 0.4 s, drawn next to the truck so the two sizes can be compared.
6. Launch, trail and truck together in one frame.

Print, for each GIF, the step where the arc leaves the 40 m path, the length and the width of the arc while it is still inside the path, and the largest jump of any point in one step as a share of the picture width. A trail that jumps far off the flight line cannot be used to correct the next tap.

After that, two smaller questions are open, and they can wait:

- Bring the burst of Julia set 04 down onto the deck. At half gone it is 8.4 m high.
- Use Julia set 01 as the dot a truck hit settles to, seen from 15 m as well as from 40 m.

Smoke that hangs, the third experiment above, has not been run.
