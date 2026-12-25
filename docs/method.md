# Method and accuracy

## How the travel times are computed

Travel times are reciprocal, so the eikonal equation is solved once per sensor
and phase, with the sensor as source, and the solution is read at the
hypocentres. The cost is independent of the number of events: about 8 s per
sensor for P and S on the example grid (257 × 257 × 89 nodes at 250 m, one CPU
core). `solver.nworkers` sensors are computed at the same time, in threads.
Memory: about 64 bytes per node for the model plus the same for every worker
(2 GB for the example with 4 workers); `eikonal3d run` prints the estimate.

Pyrocko's solver (`pyrocko.modelling.eikonal`) is a first-order fast-marching
method. Used directly on the 250 m grid, its P travel times are late by about
90 ms at the distances of the example, and the error depends on the direction
of the ray relative to the grid. `eikonal3d` therefore wraps the solver
(`src/eikonal3d/solver.py`):

1. *Richardson extrapolation* of solutions for grid spacing h and 2h, which
   removes the error that is proportional to h. The slowness on the 2h grid
   is an average over the neighbouring nodes, so that thin layers are not lost.
2. *Seeding*: travel times within 8 nodes of the source are not computed on
   the grid but given to the solver as start values.
3. *Refinement*: these start values come from the same procedure on a local
   grid with spacing h/4, which in turn starts from straight rays.
4. *Factoring*: the solver also marches the distance from the source. Travel
   time divided by this numerical distance is the mean slowness along the ray,
   in which errors common to both cancel. In a homogeneous model the result is
   exact.

Solving from the sensor is not only cheaper but also more accurate than
solving from the hypocentre, because the local refinement then sits where the
model is roughest. With the source at the hypocentre, the times at the sensors
of the borehole chain, which lie inside the steep near-surface gradient, are
off by up to 6 ms; with the source at the sensor the error stays below 0.6 ms.

The model is the grid: velocities are given at the nodes and interpolated
linearly between them. All errors below are relative to exact travel times in
that model.

## Accuracy in a 1-D model

Errors against exact ray-theoretical travel times (`tests/reference.py`) in
the 1-D West Bohemia profile, sampled at the nodes of a 250 m grid. Three
sources near the surface, receivers within ±15 km east and north at the given
depth below sea level; mean ± standard deviation, and largest error:

| Receiver depth | Pyrocko FMM, 250 m | eikonal3d, 250 m | eikonal3d, 125 m |
|---|---|---|---|
| P, 8–14 km | 91 ± 25 ms, 133 ms | −0.2 ± 0.3 ms, 1.7 ms | −0.2 ± 0.2 ms, 1.4 ms |
| P, 4–8 km | 96 ± 20 ms, 140 ms | −0.4 ± 0.5 ms, 2.1 ms | −0.4 ± 0.3 ms, 1.5 ms |
| P, 0.5–4 km | 90 ± 19 ms, 140 ms | −0.8 ± 0.7 ms, 3.0 ms | −0.7 ± 0.5 ms, 2.7 ms |
| P, above 0.5 km | 85 ± 21 ms, 133 ms | −5.9 ± 4.6 ms, 17 ms | −2.4 ± 1.6 ms, 7.1 ms |
| S, 8–14 km | 152 ± 42 ms, 222 ms | −0.3 ± 0.5 ms, 2.9 ms | −0.3 ± 0.3 ms, 1.8 ms |
| S, 4–8 km | 161 ± 33 ms, 233 ms | −0.6 ± 0.8 ms, 3.5 ms | −0.6 ± 0.5 ms, 2.7 ms |
| S, 0.5–4 km | 150 ± 32 ms, 234 ms | −1.3 ± 1.2 ms, 4.9 ms | −1.2 ± 0.9 ms, 3.7 ms |
| S, above 0.5 km | 142 ± 36 ms, 222 ms | −9.8 ± 7.7 ms, 29 ms | −3.9 ± 2.9 ms, 12 ms |

The rows "above 0.5 km" show a limit of the method. The profile rises from 4.3
to 5.3 km/s within 200 m, which a 250 m grid cannot resolve, and rays that run
along this zone, between a station and a point less than about 1 km below it,
are up to 2 % early.

Other exact solutions that the tests check: a homogeneous model (exact to
1e-9 s) and a model whose velocity rises linearly in an oblique direction
(errors below 2 ms).

## Accuracy in 3-D models

There is no exact solution for the example model. Two checks:

* *Convergence.* Halving the node spacing to 125 m changes the arrival times
  of the example (6 sensors, 200 events) by −0.05 ± 0.28 ms for P and
  −0.12 ± 0.53 ms for S, at most 1.1 and 2.5 ms.
* *Ray bending.* During a review of the code, 160 arrival times of the
  example were compared with travel times from Fermat ray bending in the same
  model: −0.13 ± 0.33 ms for P (−1.0 to 0.5 ms) and −0.28 ± 0.68 ms for S (−2.1
  to 1.6 ms).

The errors are larger for rays that pass through a slow anomaly and are
recorded far behind it. In the same review, a −8 % anomaly of 2 km width at
9 km depth gave errors of up to −4.6 ms (P) and −7.7 ms (S) at 250 m spacing
for targets 16–23 km away, and −1.8 and −3.1 ms at 125 m. With receivers
spread over ±15 km in the example model, S errors reached −6.9 ms.

### Thin anomalies

Waves that travel along a thin zone of low or high velocity are the hardest
case: the first arrival runs along the flank of a slow zone, or inside a fast
one, and the grid has to resolve it. `config_dike.yaml` has such a zone, 1 km thick (4 nodes), with −5 % in Vp
and −12 % in Vs, through the hypocentres:

* Waves that *cross* the zone are accurate. In a homogeneous model with a
  zone of that thickness, the delay of a wave that crosses it at a right angle
  (23 ms for P at −10 %, 83 ms for S at −20 %) is within 0.1 ms (P) and 0.3 ms
  (S) of the integral along the straight path (`tests/test_velocity.py`).
* Waves that travel *along* it are less accurate. For the four stations
  closest to the upward continuation of the zone (200 events, model box
  reduced to ±12 km), compared with a solution at 62.5 m spacing:

  | Solver spacing | P | S |
  |---|---|---|
  | 250 m | 0.1 ± 0.9 ms, largest 5.6 ms | 0.6 ± 3.5 ms, largest 19 ms |
  | 125 m | 0.0 ± 0.4 ms, largest 2.9 ms | 0.1 ± 1.1 ms, largest 8.2 ms |

  The largest errors belong to events at the far end of the zone.
* For all 35 sensors of the example, the solutions at 250 and 125 m differ by
  0.0 ± 0.6 ms (P) and 0.1 ± 2.0 ms (S). 95 % of the S times agree within
  3.6 ms and 99 % within 8 ms; the largest differences, 5 ms (P) and 18 ms
  (S), are at the stations in the strike direction of the zone (`SX.GUNZ`,
  `SX.WERD`, `SX.WERN`, `WB.LBC`). At the 13 sensors more than 5 km off the
  plane of the zone the S times differ by −0.2 ± 1.2 ms. The slope of the
  Wadati diagram is the same (Vp/Vs = 1.674).
* A slow zone can only delay a first arrival. Compared with the same model
  without the zone, the arrival times of the example (35 sensors, 250 m) are
  later by 5 ± 6 ms (P) and 20 ± 23 ms (S), up to 35 and 110 ms; the earliest
  are 0.9 ms (P) and 2.8 ms (S) *early*, which is the error of the solver.

These numbers depend on the geometry and are not bounds. In a review of the
code, a homogeneous box of 16 × 16 × 12 km with the same zone gave S errors of
4.5 ± 5.5 ms (largest 27 ms) at 250 m and 1.4 ± 2.2 ms (largest 13 ms) at
125 m; a *fast* zone (+5 % in Vp, +12 % in Vs) gave −2.1 ± 3.1 ms (largest
12 ms) at 250 m. The grid of the model is a second limit: built at 250 m
instead of 62.5 m, the zone of the example shifted the S times by
0.3 ± 1.1 ms (largest 3.2 ms), which a finer `solver.spacing` does not remove
but a finer `spacing` of the model builder does.

`eikonal3d` therefore warns if an anomaly of the model builder is thinner than
8 nodes of the solver, and names the `solver.spacing` that puts 8 nodes across
it (125 m for a zone of 1 km). Half the spacing needs 8 times the memory and
10 to 20 times the time: the example at 125 m took 35 minutes with 3 workers
and about 12 GB, against 100 s with 4 workers at 250 m.

**To judge the accuracy for your own model and geometry, run once with half
the node spacing** (`solver.spacing`) and compare the arrival times. The
difference between the two runs is of the size of the error of the coarser one.

## Limitations

* **Smooth models only.** The method is validated for models that vary
  gradually. Behind a sharp velocity step the arrival times are wrong by up to
  14 ms (step from 4 to 6 km/s at 1 km depth; −3 ± 5 ms on average) or 20 ms
  (step from 6 to 3.5 km/s at 0.5 km depth; −10 ± 6 ms), for one sensor at the
  surface, 200 hypocentres at 5–14 km depth and 250 m spacing. Shallow paths
  are affected more, and halving the spacing does not always help. Pyrocko's
  solver does not report this. `eikonal3d` warns if the velocity changes by
  more than 25 % between neighbouring nodes; the example model reaches 15 %.
  Besides, the grid itself turns a discontinuity into a ramp between two
  nodes, so that the times also differ from those in a model with a true
  discontinuity.
* **Layers thinner than the node spacing** are not resolved. The model builder
  gives each node the mean slowness of the 1-D profile around it, which keeps
  the vertical travel time through the whole profile, but not from a sensor
  that sits inside a steep zone. Exact travel times in the grid of the example
  (hypocentres at 8–14 km depth, up to 30 km away) are later than those in the
  layered profile by 0.2 ± 0.2 ms (P) and 0.4 ± 0.3 ms (S), at most 0.7 and
  1.1 ms, for a sensor at the elevation of `CZ.NKC` (564 m), and by less for
  higher ones. The profile rises from 4.3 to 5.3 km/s between 400 and 200 m
  elevation; for sensors in or below this zone, such as the deeper ones of the
  borehole chain `6A.LWS00` (443 to 218 m), the difference is 0.8–2.2 ms (P)
  and 1.4–3.7 ms (S) on average, at most 3.1 and 5.1 ms. With a node
  spacing of 125 m in the builder it is about a third of that.
* **First arrivals only.** At larger distances the first arrival can be a wave
  that dives into faster layers and is weak in real data.
* **The model box.** A first arrival that would travel outside the grid is not
  found, so leave room around stations and events. There is no topography; the
  grid continues above the surface.
* **Flat earth.** The model is Cartesian, like NonLinLoc grids. A spherical
  earth with the same velocity-depth function (`pyrocko.cake`) is faster by
  about 1 ms at 10 km, 2 to 3 ms at 20 km and 4 to 6 ms at 30 km epicentral
  distance for P waves from 8–14 km depth.
* **Projection.** Stations and events are placed in the model frame with
  `pyrocko.orthodrome.latlon_to_ne_numpy`, as qseek does. This differs from
  NonLinLoc's `SIMPLE` transform by about 0.1 % of the distance from the
  origin. Pyrocko's inverse function `ne_to_latlon` is not the exact inverse:
  positions that are converted back and forth move by up to 0.3 % of their
  distance from the origin (9 m for the events of the example).
* **Grid values are node values.** Some programs treat the values of a
  NonLinLoc grid as cell values, which shifts a model by half a node spacing.
* If Pyrocko's solver reports `unexpected/untested code executed`, it used a
  simplified update at some nodes. `eikonal3d` passes this on as a warning.

## References

* Sethian, J. A. (1996). A fast marching level set method for monotonically
  advancing fronts. *Proc. Natl. Acad. Sci.* 93, 1591–1595.
* Fomel, S., Luo, S. & Zhao, H. (2009). Fast sweeping method for the factored
  eikonal equation. *J. Comput. Phys.* 228, 6440–6455.
