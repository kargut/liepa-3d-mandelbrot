# Hits on trucks and bridges

Notes for the next course of Liepa Drone. The five posts and the gate course are finished work. This file is the later search for blasts, smoke and the air around a missile, and the tests already run. The hundred trials at the end look past those tests. It is not a post yet.

The game code is in `liepa-drone`. These pictures stay in this repository. Each script stands alone. The settings are at the top, in capitals. Pictures go to `python/output/`.

## The course

The player shoots at bridges and trucks. The fractal is what a shot does to those objects. On the gate course the fractal is the target itself: a fire ring to crash into, a water splash to shoot, a ripple when it dies.

A truck is one small body, about 6 m long, 2 m wide and 2.5 m tall. That is the same order as the current targets, which are balls of radius 2 m. A bridge scar in these tests is a band 30 m long, 4 m wide and 3 m tall, on a deck whose top is at 4 m. Three scars sit end to end, 90 m of deck. The drone radius in the game is 0.6 m. A shot today is an instant line, range 100 m, and the next shot is ready 0.5 s later.

The player aims with taps, so each picture has to answer a question before that next tap:

- Did the missile leave the drone?
- Where did it go?
- Did it hit the truck?
- Did it mark the span?

The camera in the pictures is the chase camera's vertical field, 60°, set 14° above the look point, in a 16:9 frame of 640 × 360. "From 40 m" means 40 m from the look point. From 15 m the same truck fills more of the frame. The chase camera in the game sits 6.5 m behind the drone and 1.9 m above it. The pictures through test 4 put the camera at the stated distance from the target. The last picture sits in that chase seat.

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

Three experiments, in this order. All three have been run. The missile arc reads as a strike, and the pictures after test 3 search for that strike.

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

- **01** pulls together and stays. Every point is still there at step 18, in one spot. On the bridge the 30 m fill becomes a point. On the truck it becomes a point in the box. This is a hit settling to a dot. Where that dot sits, from 40 m and from 15 m, is measured later in this file.
- **04** still occupies the span while it dies. At half gone the bridge cloud is still about as long as the deck, and it has risen to 8.4 m. Most of those points are below the deck. Bringing that burst down is measured later in this file.

**02** is the first shape with a direction. The ring becomes an arc, the arc leaves the deck, and what remains is a 7 m patch. **03** and **05** throw the points clear of both targets. **05** has done that by step 8. **06** stays small on the truck. On the bridge it becomes a hook that climbs off the deck.

## Test 3. The missile trail

Script: `python/mandel3d_missile.py`. Pictures: `mandel3d_missile_01.gif` to `_06.gif`.

Same `c` as Julia set 02: `c1 = 0`, depth 0.99, ring of radius 0.45 centred at 0. Measured `c ≈ (0, 0.519, 0.355)`, rim 0.635. The camera is 40 m from the middle of the shot, 14° up, 60° vertical field, 640 × 360.

The ring opens into an arc. One frame is fixed on the longest thin arc, so a later swing stays a swing. A step is thin when its own width is under a fifth of its length and at least 95% of the points are still finite. Those steps are 4, 5, 6 and 7. The longest is step 7. It is scaled to 36 m, tail at 1 m, tip at 37 m, so the tip meets the nose of the truck at 40 m. The lowest point of that step sits 0.5 m above the road, and the shot line is at 2.5 m.

A step is inside the path while the 5th-to-95th percentile along the shot stays in 0 to 40 m, and the 95th percentile of the distance to the shot line stays within 6 m. Length and width below are the 5th-to-95th percentile on the cloud's own axes. A jump is the largest move of one point in one step, as a share of the 640 px width. Squaring sends a point and its opposite to the same place, so after step 1 the 180 starts are 90 positions drawn twice. The counts here still say 180.

| Step | On the path | Length | Width | Points | Jump |
|---|---|---|---|---|---|
| 0 | outside | 16.4 m | 16.4 m | 180 | |
| 1 | outside | 7.5 m | 7.4 m | 180 | 0.20 |
| 2 | outside | 9.0 m | 2.3 m | 180 | 0.14 |
| 3 | outside | 13.1 m | 2.7 m | 180 | 0.18 |
| 4 | inside | 10.8 m | 1.4 m | 180 | 0.24 |
| 5 | outside | 13.3 m | 1.9 m | 180 | 0.20 |
| 6 | outside | 22.9 m | 4.1 m | 180 | 0.29 |
| 7 | inside | 34.4 m | 3.9 m | 180 | 0.65 |
| 8 | outside | 66.3 m | 16.7 m | 180 | 0.35 |
| 9 | outside | 75.3 m | 18.4 m | 156 | 0.64 |

Steps 5 and 6 are thin arcs and still outside the 6 m corridor. Step 7 is the longest body that sits inside it. The arc leaves at step 8, swinging up to 66 m by 17 m. Step 17 comes back inside, at 3.9 m by 2.1 m, with 114 points left. The leave step is still 8. From step 10 the jumps pass the width of the picture: 1.70 at step 10, 1.98 at step 13.

| GIF | What is drawn | Life | Inside | Largest jump |
|---|---|---|---|---|
| 01 | The arc, stopped at step 7 | 0.84 s | leaves at step 8, 34.4 m by 3.9 m | 0.65, step 6 to 7 |
| 02 | The same arc through step 9 | 0.98 s | leaves at step 8, 34.4 m by 3.9 m | 0.65, step 6 to 7 |
| 03 | Launch, the first four steps, scaled so step 3 is 2 m | 0.28 s | stays inside, 2.5 m by 2.5 m | 0.03, step 2 to 3 |
| 04 | Trail, the last 20 m at the missile end | 0.84 s | leaves at step 8, 34.4 m by 3.9 m | 0.53, step 6 to 7 |
| 05 | Miss, steps 2 to 6, 1.5 m long, flat on the ground beside the truck | 0.35 s | stays inside, 1.5 m by 0.3 m | 0.02, step 3 to 4 |
| 06 | Launch, trail and truck in one frame | 0.84 s | leaves at step 8, 34.4 m by 3.9 m | 0.53, step 6 to 7 |

At step 7 the 20 m trail window is 19.0 m by 1.3 m, 40 points. Cutting the line to that window leaves the jump at 0.53. GIF 02 plays the swing off the path. That swing, step 7 to 8, moves a point by 0.35 of the width. The larger jump is still the one that lands on the bow, step 6 to 7, at 0.65. Step 8 to 9 is 0.64.

The launch and the miss do the job they were given. The launch is gone in 0.28 s and stays inside the path. The miss is 1.5 m by 0.3 m, shorter than the truck, on the ground 2.5 m short of the nose, gone in 0.35 s, jump 0.02.

The arc along the shot reads as a bow. The step that puts it on the path jumps 0.65 of the picture width, so the player cannot follow a point from one tap to the next. A trail for aiming has to be built some other way. The bow itself is a strike: show step 7, and leave out the steps that get there.

A first render drew the missile head at 2.2 times the droplet and used a 1.5 m droplet. That covered the truck, and the 2 m launch and the 1.5 m miss became balls. The GIFs in `python/output/` use a 1 m droplet, smaller on a short shape, and one mark where two points land on the same pixel.

## Test 4. Six drawings of the strike

Script: `python/mandel3d_thunder.py`. Pictures: `mandel3d_thunder_01.gif` to `_06.gif`.

Every picture is step 7 only, in the same fit as test 3. No later step is played, so the jump is 0.00 on all six. One copy of each doubled point is kept: 90 points. 60 of them sit before 9 m along the shot. That crowd is the knot, at the drone. The other 30 are the arm, 26.9 m by 2.9 m, and the tail of the arm is 9 m from the drone. The arm is one hairpin. The outbound half and the return half lie on top of each other.

The fork is a construction. The return half, within 16 m of the tip, is rotated 52° about the tip, the sign that lifts it. That tongue is 15 m, 8 points.

Pictures 01 to 05 are held for 0.42 s. Picture 06 fades for 0.49 s. Both are inside the 0.5 s before the next shot.

| GIF | Drawing | Size | What it shows |
|---|---|---|---|
| 01 | The whole bow, held | 34.2 m by 3.7 m, 90 points, meets the truck | The knot joins the bolt to the drone. It also reads as the clump at the head of the old trail. |
| 02 | The arm alone | 26.9 m by 2.9 m, 30 points, meets the truck | The line is the bolt. It starts 9 m from the drone. |
| 03 | That arm, every point white | 26.9 m by 2.9 m, 30 points, meets the truck | The bright bolt into the truck. |
| 04 | A fork off the strike | 26.6 m by 8.9 m, 38 points, fork 15 m, meets the truck | The return half peeled up off the truck. This is the thunder. |
| 05 | The arm stood on the truck roof, tail in the sky | 26.9 m by 2.9 m, top at 30 m | A sky strike. 20 of the 30 points stay in the 40 m frame. The drone is unused. |
| 06 | The white arm fading where it stands | 26.9 m by 2.9 m, 30 points, meets the truck | White, then ash, then gone, in 0.49 s. |

The strike to take into the game is the white arm, the 15 m fork, fading where it stands. The knot of 01 is what ties that bolt to the drone, and it is also what makes the shape look like a trail head. The arm alone leaves a 9 m gap at the drone. The sky bolt of 05 reads as thunder and does not come from the drone.

## The bow and the fork, from the drone

Script: `python/mandel3d_thunder_drone.py`. Picture: `mandel3d_thunder_drone.gif`.

This is thunder 01 and thunder 04 in one frame: the 90 points of the bow, plus the same 8-point fork. Nothing moves. Held 0.42 s. Jump 0.00.

The earlier pictures put the camera 40 m from the target. This one uses the chase seat from the game: 6.5 m behind the drone and 1.9 m above it, looking at the truck, same 60° field and 640 × 360 frame. The truck box is drawn after the bolt, so the wire shows through the flash.

The bow is 35.3 m by 4.7 m and meets the truck. The fork is 15 m. From this seat the bow lies along the line of sight, so the side-view arc stacks into a column. The knot is the dark ball over the drone. The arm runs from that ball to the truck box. The fork is a short string of dots rising off the truck.

## Julia set 01, the dot

Script: `python/mandel3d_julia_dot.py`. Pictures: `mandel3d_julia_dot_01.gif` to `_06.gif`.

The set is Julia set 01 from the six above. `c1 = 0`, depth 0.60, a ball of radius 0.45 centred at 0. Rim 0.635, `c ≈ (0, 0.315, 0.215)`. The fit is the one from that test. No axis of the ball is thin (half-widths 0.330, 0.318, 0.315), so each axis fills its box. On the truck the sheet stands up in the 6 × 2 × 2.5 m box. On the bridge it lies across the scar, 30 m by 4 m by 3 m, centred 0.23 m above the deck. All 180 points stay through step 18. Truck spread goes from 3.1 m to 0. Bridge length goes from 30 m to 0.

Spread is the radius that holds 90% of the points. Bridge length and height are the 5th-to-95th percentile. The median is the median of the points still drawn. Inside means the median is in the truck box, or in the scar that stands on the deck, from the deck top up to 3 m.

The truck spread first drops under 1 m at step 3, and under 0.5 m at step 5. The bridge length first drops under 2 m at step 6. Those three steps are the same on every picture, since only the camera changes.

| Step | Truck spread | Bridge | From the truck centre | From where the fill began |
|---|---|---|---|---|
| 1 | 3.1 m | 30 m long, 3.0 m high | 0.09 m, inside | 0.42 m, 0.19 m above the deck, inside |
| 2 | 1.3 m | 12 m long, 1.1 m high | 1.29 m, outside | 1.99 m, 1.74 m above the deck, inside |
| 3 | 0.7 m | 6 m long, 0.9 m high | 1.49 m, inside | 3.32 m, 1.63 m above the deck, inside |
| 5 | 0.3 m | 3 m long, 0.4 m high | 1.23 m, inside | 2.08 m, 1.56 m above the deck, inside |
| 6 | 0.2 m | 1.7 m long, 0.3 m high | 1.34 m, inside | 2.61 m, 1.60 m above the deck, inside |
| 18 | 0.0 m | 0 m long | 1.29 m, inside | 2.49 m, 1.53 m above the deck, inside |

At step 2 the truck median is outside, 0.01 m past the near side. The cloud is still 1.3 m across. From step 3 it stays inside. At step 18 the dot is 0.31 m along the truck, 0.90 m above the centre and 0.87 m toward the near side. That is 1.29 m from the centre, 0.13 m in from the side and 0.35 m under the roof.

On the bridge the median never leaves the scar. The farthest it sits is 3.32 m, at step 3, still inside. It settles 1.56 m along the span, 1.44 m across the deck and 1.53 m above the deck, 2.49 m from the point where the fill began. The start is 3 m tall and centred on the deck, so the first frame hangs below the deck as well as above it. What remains is a point in the scar, 1.5 m above the deck.

| GIF | Frame | Life | Where the median ends |
|---|---|---|---|
| 01 | Truck from 40 m | 1.5 s, the full shrink | step 18, 1.29 m from the centre, inside |
| 02 | The same truck from 15 m | 1.5 s | step 18, 1.29 m from the centre, inside |
| 03 | Bridge from 40 m | 1.5 s | step 18, 2.49 m from where the fill began, inside |
| 04 | Truck from 15 m | 0.5 s, the gap before the next shot | step 18, 1.29 m from the centre, inside |
| 05 | Truck and bridge from 40 m | 1.5 s | both of the step 18 distances |
| 06 | Truck from 15 m, held | to step 5, then that frame for 0.5 s | step 5, 1.23 m from the centre, inside. Spread 0.3 m |

From 40 m the truck dot is a speck in the box. From 15 m it is a dot in the upper part of the box, off the centre and in from the near side. The bridge fill can be seen collapsing onto the span, 30 m down to that point 1.5 m above the deck. In 0.5 s the same shrink finishes before the next shot. Held at step 5, the mark is a patch 0.3 m across, already inside the box. The steps after that only pull the patch into the dot.

The settled dot stays in the truck and in the scar. It is a hit on the target, 1.29 m from the centre of the truck and 1.5 m above the deck.

## Julia set 04, brought down

Script: `python/mandel3d_julia_burst.py`. Pictures: `mandel3d_julia_burst_01.gif` to `_06.gif`.

The set is Julia set 04 from the six above. `c1 = −0.125`, depth 0.99, a ball of radius 0.50 centred at 0. Rim 0.880, `c ≈ (−0.125, 0.719, 0.492)`. The fit is the one from that test. No axis of the ball is thin (half-widths 0.372, 0.348, 0.335). Half the points are gone at step 14, with 89 still drawn. 72 are still there at step 18.

Left raw, the bridge body at step 14 is 26.2 m long, 8.4 m high and 12.6 m wide. The median is 0.20 m below the deck, 3.4 m along the span and 4.8 m off the side. 60 of the 89 points are below the deck, and 4 sit in the scar. The tallest body is step 8, 65 m long and 19.4 m high. The widest is step 11, 21.3 m across a deck that is 4 m wide. The truck at step 14 is 7.9 m high, spread 6.2 m. 3 of the 89 points are in the box, and the median is 3.11 m from the centre.

The seated pictures keep the length. One scale for the whole life brings the tallest step down until its 5th-to-95th height fills the 3 m scar, and each step's 5th percentile stands on the deck. That scale is 0.154, so a rise stays a rise and step 14 is 1.3 m high. The deck pictures do the same across the road. The widest step fills the 4 m deck, scale 0.188, and each step is centred on the deck. One point in twenty stays below the deck, the tail under the 5th percentile. The box picture seats the truck the same way, on all three axes, into the 6 × 2 × 2.5 m box.

Height alone leaves the burst off the deck. At step 14 it is 26.2 m long and 1.3 m high, and still 12.6 m wide. 6 of the 89 points are in the scar. The median is 4.8 m off the side.

Height and width together put it on the deck. At step 14 the bridge is 26.2 m long, 1.3 m high and 2.4 m wide. 75 of the 89 points are in the scar. The median is 0.22 m above the deck, 3.4 m along the span and 0.4 m across. The truck seat puts 81 of the 89 points in the box: spread 1.5 m, 1.8 m long, 1.5 m high, 0.9 m wide, the median 0.44 m from the centre.

The length is free, so the cloud still walks. At step 3 the median is 19.5 m along, off the right-hand end, and the body is 12 m long. At step 9 it is 85 m long, median 18 m along. At step 14 it is back on the scar. At step 15 the median is 17.6 m along again. At step 18 it is 20.2 m along, and 13 of the 72 points are still in the scar.

| GIF | Frame | Life | At half gone, step 14 |
|---|---|---|---|
| 01 | Bridge from 40 m, raw | 1.5 s | 26.2 m by 12.6 m by 8.4 m. 4 of 89 in the scar. Median 0.20 m below the deck. |
| 02 | Truck from 15 m, raw | 1.5 s | spread 6.2 m, 7.9 m high. 3 of 89 in the box. Median 3.11 m outside. |
| 03 | Bridge from 40 m, height down | 1.5 s | 26.2 m by 12.6 m by 1.3 m. 6 of 89 in the scar. |
| 04 | Bridge from 40 m, on the deck | 1.5 s | 26.2 m by 2.4 m by 1.3 m. 75 of 89 in the scar. Median 0.22 m above the deck. |
| 05 | Truck and bridge from 40 m, seated | 1.5 s | truck 81 of 89 in the box, median 0.44 m inside. Bridge as 04. |
| 06 | The deck bridge, held | to step 14, then that frame for 0.5 s | the same cloud as 04 |

The half-gone cloud can sit on the deck and still cover 26 m of the span, 1.3 m high. Bringing the height down is not enough: the width has to come in too. Held at step 14, that is a mark on the scar. The next step carries it off the end.

## Smoke that stays on the wreck

Script: `python/mandel3d_smoke.py`. Pictures: `mandel3d_smoke_01.gif` to `_06.gif`.

The set is Julia set 01. `c1 = 0`, depth 0.60, rim 0.635, `c ≈ (0, 0.315, 0.215)`. All 180 points stay finite. After 200 steps with nothing replaced, 180 are still there. The ball of that set is the dot, already measured, 1.29 m from the truck centre. This cloud is a sheet in the same set, 0.70 along the rim direction and 0.16 along x. Its half-widths are 0.563, 0.126 and 0.000. The thin axis keeps the long axis's scale. On the truck the sheet stands up in the 6 × 2 × 2.5 m box. On the bridge it lies on the deck, so the thin axis is the height.

Left alone, the sheet is the dot as well. The spread is 3.0 m at the start, 0.36 m at step 5 and 0.09 m at step 9. By step 18 it is a point. Replacing points is what keeps it from settling. Each frame, 10 points go back onto that same birth sheet.

A column is taller than it is long and taller than it is wide, and the median is in the truck box. A low sheet is under 1 m high, the median is above the deck, and the median's place along the span is still on the 30 m scar. A spread under 0.5 m would be the dot.

The short pictures are 0.50 s, ten frames of 50 ms. The long pictures are 3.00 s, sixty frames of 50 ms. A GIF stores its delay in hundredths of a second, and 50 ms is five of them. 0.5 s is the tenth frame. The cloud is the same in every picture. Only the camera and the length change.

| GIF | Frame | Life |
|---|---|---|
| 01 | Truck column from 15 m | 0.50 s |
| 02 | The same column from 15 m | 3.00 s |
| 03 | Truck column from 40 m | 3.00 s |
| 04 | Bridge sheet from 40 m | 0.50 s |
| 05 | The same sheet from 40 m | 3.00 s |
| 06 | Truck and bridge from 40 m | 3.00 s |

180 points are drawn in every frame. 10 are replaced each frame.

At 0.5 s the truck spread is 0.79 m, the body 0.73 m long, 1.74 m high and 0.13 m wide. The median is 1.92 m from the centre, inside the box, 0.37 m under the roof. That frame is still a column. The bridge is 3.6 m long, 0.64 m high and 2.8 m wide. 161 of the 180 points sit in the scar. The median is 0.43 m above where the sheet began, 8.5 m along the span and 0.65 m above the deck, 1.4 m across. That frame is still a low sheet.

At 3.00 s the truck spread is 0.89 m, the body 0.66 m long, 1.26 m high and 0.11 m wide. The median is 1.91 m from the centre, inside, 0.40 m under the roof. Still a column. The bridge is 3.3 m long, 0.57 m high and 2.0 m wide. 168 points sit in the scar. The median is 0.42 m above where the sheet began, 8.5 m along the span and 0.64 m above the deck, 1.4 m across. Still a low sheet.

The sheet is about 0.6 m high, the order of the 0.45 m thin sheet. It is not a 3 m slab, and it is not the 18 m climb of Julia set 06. Nine frames in the three seconds are a little longer than they are tall. On those frames the spread stays above 0.6 m, so none of them is the dot, and the sheet stays on the deck through all sixty.

From 15 m the column is a plume in the box, up through the roof line. From 40 m it is a small mark on the truck. The bridge mark is a few metres of the 30 m scar, low on the deck, and it is still there at 3 s. At 0.5 s, when the next shot is ready, both are already that shape.

Julia set 04 dies. Julia set 06 keeps about 140 points, and on the bridge it climbs to about 18 m. Julia set 01 is the long-life cloud: the points stay finite. The ball of it is the hit. The sheet, with 10 points replaced each frame, is the smoke.

## Twelve trials at a larger smoke

Script: `python/mandel3d_smoke_body.py`. Pictures: `mandel3d_smoke_body_01.gif` to `_12.gif`.

The puff above is about 1.5 m high on the truck and about 3.5 m long on the bridge. These twelve pictures try to make a larger body. They are smoke alone. Each one is 3.00 s, sixty frames of 50 ms. A GIF stores its delay in hundredths of a second, and 50 ms is five of them. 0.5 s is the tenth frame.

The set is still Julia set 01, the same sheet, 0.70 along the rim and 0.16 along x, and the same fit. Depth 0.60 has `c ≈ (0, 0.315, 0.215)`. Depth 0.80 has `c ≈ (0, 0.419, 0.287)`. With nothing replaced, both depths keep all 180 points through 200 steps.

A column is taller than it is long and taller than it is wide, the spread is at least 0.5 m, and the median is in the truck box, or the footprint is over the truck and the median is at or above the roof. A low sheet is under 1 m high, the median is above the deck, and the median is on the scar along the span and across the deck. A median past the side of the 4 m deck has left the wreck.

| GIF | Trial | View |
|---|---|---|
| 01 | 24 points replaced, one puff | Truck from 15 m |
| 02 | The same cloud | Bridge from 40 m |
| 03 | 48 points replaced, one puff | Bridge from 40 m |
| 04 | Depth 0.80, 10 replaced, one puff | Truck from 15 m |
| 05 | The same cloud | Bridge from 40 m |
| 06 | Three puffs stacked 1.0 m apart, 10 replaced in each | Truck from 15 m |
| 07 | Three puffs stacked 2.2 m apart | Truck from 15 m |
| 08 | Five puffs, stations 6 m apart | Bridge from 40 m |
| 09 | Eight puffs, stations 3.6 m apart | Bridge from 40 m |
| 10 | Those eight, drawn as 1.6 m marks at opacity 0.28 | Bridge from 40 m |
| 11 | Those eight, a face kept only when every edge is under 2 m | Bridge from 40 m |
| 12 | The 1.0 m stack and the eight-puff row, placed apart | Both from 40 m |

Replacing 24 points each frame keeps the bridge a low sheet and makes it longer. At 0.5 s it is 12.7 m long, 0.66 m high and 2.7 m wide, with 149 of the 180 points in the scar. The median is 8.5 m along the span, 0.63 m above the deck and 1.4 m across. At 3 s it is 11.7 m long, 0.69 m high and 3.0 m wide, 154 points in the scar, and the median has stayed put. It is a low sheet on all 51 frames from 0.5 s on. On the truck those same points are 2.55 m long and 1.68 m high at 0.5 s, and 2.34 m long and 1.85 m high at 3 s. The spread is 1.68 m, then 1.90 m. The median stays inside, 0.40 m under the roof. That passes as a column on 4 of the 51 frames.

Replacing 48 points lengthens the bridge further. At 0.5 s it is 19.8 m long, 0.88 m high and 4.5 m wide, 143 points in the scar. The median is 8.5 m along, 0.48 m above the deck and 1.1 m across. At 3 s it is 21.9 m long, 0.87 m high and 3.9 m wide, 145 points in the scar, the median still 8.5 m along and now 1.4 m across. The 4.5 m width overruns the deck, and a body that long, sitting 8.5 m toward one end, hangs past that end of the scar. The height stays under 1 m on 39 of the 51 frames. On the truck the same cloud is 3.97 m long and 2.83 m high at 0.5 s, and 4.38 m long and 2.45 m high at 3 s. A column on none of those frames.

Depth 0.80, still with 10 points replaced, is a taller column from one puff. At 0.5 s the spread is 1.50 m, the body 1.50 m long, 2.45 m high and 0.19 m wide. The median is 0.32 m above the roof and 2.03 m toward one end, and the footprint is still over the truck. At 3 s it is 1.39 m long, 2.02 m high and 0.20 m wide, the median 0.05 m above the roof. A column on 49 of the 51 frames. Laid on the bridge, that cloud is 7.5 m long and 0.97 m high at 0.5 s, and 7.0 m long and 1.00 m high at 3 s. The median is 10.2 m along the span and 2.5 m across at 0.5 s, and 10.6 m along and 2.1 m across at 3 s, past the side of the deck. 54 points sit in the scar at 0.5 s and 48 at 3 s. A low sheet on 4 of the 51 frames. From the chase camera that sideways step lies nearly along the line of sight, so the mark looks seated. The scar count is the one that shows it has left.

Copies are separate puffs of the depth 0.60 sheet, each with its own 180 points and its own 10 replacements. A puff of this sheet settles 8.5 m along the span and 1.4 m across. The seat is that shift, one fixed move for the whole picture, and it puts the settled median on the puff's station and on the centre line of the deck. New points are still born on the birth sheet, about 8.5 m from the puff they belong to, so a few dots speckle past the band.

Three puffs stacked 1.0 m apart are a column on every frame from 0.5 s on. At 0.5 s the spread is 1.26 m, the body 0.94 m long, 2.38 m high and 0.12 m wide, 540 points. The median is inside, 0.38 m under the roof. At 3 s the spread is 1.38 m, the body 0.84 m long and 2.48 m high, the median 0.40 m under the roof. Three puffs stacked 2.2 m apart are a column on every one of those frames too. At 0.5 s the body is 0.94 m long and 4.54 m high, spread 2.32 m. At 3 s it is 0.84 m long and 4.65 m high, spread 2.46 m. The median is the middle puff, still inside the box, and the top puff stands clear of the roof. The three lobes read as one plume.

Five puffs, stations 6 m apart, are a low sheet on every frame from 0.5 s on. At 0.5 s the body is 24.3 m long, 0.61 m high and 2.1 m wide, 849 of 900 points in the scar. At 3 s it is 24.1 m long, 0.60 m high and 2.0 m wide, 849 still in the scar. The median is on the centre of the deck, 0.64 m above it. Gaps remain between the five knots.

Eight puffs, stations 3.6 m apart, meet. At 0.5 s the body is 25.3 m long, 0.60 m high and 2.1 m wide, 1370 of 1440 points in the scar. At 3 s it is 25.2 m long, 0.59 m high and 2.0 m wide, 1361 in the scar. The median is 1.2 m along the span, on the centre line, 0.64 m above the deck. A low sheet on all 51 frames. Drawn as discs of 1.6 m at opacity 0.28, the same points join into one bank along the scar. A mesh of those points, a face kept only when every edge is shorter than 2 m, adds a faint skin. The camera is 14° above the deck, so a sheet lying flat is seen nearly edge on, and the skin stays faint. The discs are the drawing that reads as one body.

The 1.0 m stack and the eight-puff row can share one picture when the stack is placed on the truck and the row is placed on the bridge. At 40 m, at 0.5 s and at 3 s, the truck is that 2.4 m column with its median inside, and the bridge is the 25 m sheet, 0.6 m high, median on the deck. A column on all 51 frames, and a low sheet on all 51. 1980 points are drawn.

The larger truck smoke is the stack. A metre between the three puffs fills the box and stays a column for the whole three seconds. At 2.2 m the column is about 4.6 m high and the median is still the middle puff, inside the box. Depth 0.80 does make a single puff taller, median just above the roof, and that same puff leaves the side of the bridge deck. The larger bridge smoke is the eight seated puffs, drawn with the soft marks. One puff can be stretched by replacing 24 points, out to about 12 m, and it stays a low sheet on every frame. Replacing 48 reaches about 22 m. That one overruns the deck, hangs past one end of the scar, and rises above 1 m on 12 of the frames.

## One hundred trials

Script: `python/mandel3d_search.py`. Pictures: `mandel3d_search_001.gif` to `_100.gif`, and `mandel3d_search_sheet.png`. The log is `python/output/mandel3d_search.txt`.

Twenty trials in each of five searches. The rule is the same one. The radii, the depths, the angles, the values of `c1`, and the way a cloud is kept alive are the ones the earlier pictures did not use. A strike is a thin step of the orbit, laid along the shot, at least 18 m long and at most 5.5 m across, meeting the truck within 0.5 m. A blast is a fat cloud on the truck that grows by 2.5 from its smallest spread and reaches 8 m by step 8, with the median still within 12 m. A burst has lost half its points and still covers 12 m to 70 m of the span. Smoke is a column or a low sheet, the same tests as the smoke pictures. A flame stands up in one frame and its low end sits in the truck.

Eight strikes, thirteen blasts, six flames. No burst. No smoke.

| GIF | Reading | What it is |
|---|---|---|
| 001 | strike | Ring radius 0.20, step 13. 35.2 m by 2.1 m, gap 0.26 m. |
| 003 | strike | Ring radius 0.35, step 11. 31.2 m by 5.4 m, meets the truck. |
| 007 | strike | Depth 0.90, step 7. 34.8 m by 4.2 m, meets the truck. |
| 008 | strike | Depth 0.95, step 7. 34.4 m by 3.7 m, meets the truck. |
| 009 | strike | Depth 1.04, step 7. 33.5 m by 4.0 m, meets the truck. |
| 012 | strike | Angle 1.00, step 10. 32.7 m by 5.4 m, meets the truck. |
| 014 | strike | Angle 2.20, step 7. 34.7 m by 4.3 m, meets the truck. |
| 015 | strike | `c1 = -0.08`, step 6. 34.1 m by 2.3 m, meets the truck. The arc hooks. |
| 025 | blast | Ball at `c`, depth 1.20. Spread 15.4 m at step 6, median 5.6 m out. |
| 026 | blast | Ball at `c`, depth 1.40. Spread 15.0 m at step 3, median 8.5 m out. |
| 027 | blast | Ball at `c`, depth 1.60. Spread 184 m. The picture is a thin spray. |
| 029 | blast | Shell radius 0.12, depth 1.30. Spread 78 m, median 2.4 m out. |
| 030 | blast | Shell radius 0.22, depth 1.30. Spread 46 m, median 7.7 m out. |
| 031 | blast | Shell radius 0.35, depth 1.45. Spread 36 m at step 3, median 1.1 m out. |
| 032 | blast | Shell radius 0.50, depth 1.45. Spread 24 m at step 4, median 1.8 m out. |
| 033 | blast | Three-body ball at `c`, depth 1.25. Spread 127 m, median 11.9 m out. |
| 036 | blast | Disc at `c`, depth 1.25. Spread 81 m, median 4.1 m out. |
| 037 | blast | Disc at `c`, depth 1.55. Spread 46 m, median 10.5 m out. |
| 038 | blast | Cross at `c`, depth 1.45. Spread 51 m, median 8.9 m out. |
| 039 | blast | Spiral at `c`, depth 1.40. Spread 39 m, median 4.2 m out. |
| 040 | blast | Two balls at `c`, depth 1.50. Spread 167 m, median 12.0 m out. |
| 087 | flame | Period-3 trail, `c1 = -0.08`. Three puffs, 3.6 m high. |
| 088 | flame | Period-3 trail, `c1 = -0.12`. 4.3 m high. |
| 089 | flame | Period-3 trail, `c1 = -0.15`. 3.8 m high. |
| 090 | flame | Period-3 trail, `c1 = -0.19`. 4.0 m high. |
| 091 | flame | Column of depths 0.35 to 1.05. 5.5 m high, 0.3 m long, 0.7 m wide. |
| 100 | flame | Spiral on the period-3, with the trail. 4.0 m high. |

The strikes worth keeping are 001 and 015. Both are thinner than the old bow, which was 3.9 m across. 001 is a clean bolt, 2.1 m across, from a ring of radius 0.20. 015 hooks, 2.3 m across, at `c1 = -0.08`. The ring outside at depth 1.10 is thinner still, 1.9 m across, and its tip stops 0.58 m short of the truck. The wide ring of radius 0.60 meets the truck and is 6.3 m across, just past the 5.5 m cut. A line and eight spokes do not open into a bolt that reaches the truck. Step 0 of a line is the line that was drawn, so it is not counted.

A ball started at the origin collapses and does not blow up while its median is still on the truck. The blast has to start at `c`. The pictures that still sit on the truck are the ball at depth 1.20 (025, a cloud about 15 m across) and the shells of radius 0.35 and 0.50 at depth 1.45 (031 and 032). Past that the spread runs to 50 m, 80 m, 180 m. The median can remain near the box while the droplets have left the frame.

None of the twenty bridge clouds dies on the span. At step 17 the ball at `c1 = -0.22` is still 26.9 m by 2.0 m, with 150 of 160 points in the picture. It covers the deck and it has not burst. Three clouds do leave: the three-body ball at depth 1.15, the three-body ring, and the left-side ball at depth 1.15, at 225 m, 134 m and 201 m. Deeper inside, the points shrink to a dot. The seated burst already measured is still the one that dies on the deck.

None of the twenty smokes is a column, and neither bridge birth is a low sheet. A sheet at depth 0.20 falls toward the dot: spread 0.36 m at the last frame. At depth 0.88 the body is 4.3 m long, 0.58 m high and 2.2 m wide, a flat cloud in the truck. The bridge sheet at angle 1.40 ends 10.5 m long and 2.4 m high. The wide birth ends 5.8 m high. The column and the low sheet already measured come from the sheet at depth 0.60, and from copies of that sheet. These other births lie down or climb.

The flame to take is 091. Depths from 0.35 to 1.05 are laid up the truck, one scale, so the deep end is the base and the shallow end is the tip. The tongue is 5.5 m high, 0.3 m long and 0.7 m wide. The base is dark and the tip is bright. Every point is still finite, so the tongue holds. A wider span of depths, up to 1.25 or 1.45 or 1.60, blows the crown out to 14–27 m and the shape stops being a tongue. The period-3 set near `c1 = -0.1` is a spark that jumps between three stations. One frame of it is a dot under a metre across. Drawn with the two stations it just left, it is three puffs, 3.6 m to 4.3 m high, the bright one in the truck and two above the roof. That is a flicker. The column is the flame.
