# eikonal3d

Synthetic P- and S-wave arrival times of earthquakes at seismic stations in a
3-D velocity model.

Given stations (StationXML), earthquakes (hypocentres and origin times) and a
3-D model of the P and S velocity, `eikonal3d` computes the first-arrival times
of P and S waves with the eikonal solver of [Pyrocko](https://pyrocko.org)
(`pyrocko.modelling.eikonal`) and writes them in the JSON format of
[qseek](https://github.com/pyrocko/qseek), so that software written for qseek
catalogues, for example to estimate Vp/Vs ratios from arrival times, can be
tested with data for which the true model is known.

The example in this repository places 200 earthquakes below Nový Kostel
(West Bohemia / Vogtland) at 8–14 km depth and computes their arrival times at
24 stations of the WEBNET, SXNET, CZ and ICDP-Eger networks.

![Stations and events](docs/figures/stations_events.png)

## Quick start

The project is managed with [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/torstendahm/eikonal3d.git
cd eikonal3d
uv sync                              # creates .venv with Python 3.12 and all dependencies
uv run eikonal3d all config.yaml     # about 2 minutes on a laptop
```

This builds the example velocity model (`models/`), draws a random earthquake
catalogue (`data/events.txt`), computes the arrival times
(`output/detections.json`, `output/detections_receivers.json`) and plots
everything (`output/plots/*.png`).

| Command | What it does |
|---|---|
| `eikonal3d model CONFIG` | Build the velocity model from the `velocity_model.builder` section. |
| `eikonal3d events CONFIG` | Draw a random catalogue from the `events.generator` section. |
| `eikonal3d run CONFIG` | Compute the arrival times and write the qseek-style files. |
| `eikonal3d plot CONFIG` | Plot stations and events, the model and, if computed, the travel times. |
| `eikonal3d all CONFIG` | All of the above; existing model and catalogue files are kept. |

`model` and `events` refuse to overwrite existing files unless `--force` is
given. `run` only reads the model and the catalogue, so both can come from
elsewhere. `plot` can be used before `run` to inspect the model and the
geometry.

## Input

Everything is set in one YAML file; [`config.yaml`](config.yaml) is the
commented example. Lengths are in metres, velocities in m/s, times in UTC.
Depth is positive downwards and relative to sea level. Relative paths are
resolved against the directory of the configuration file. The file is read
with Pyrocko's `guts`, which is why every section carries a `!eikonal3d.…` tag.

### Stations

Stations are read from StationXML files with Pyrocko (`stations.stationxml_paths`,
glob patterns allowed). `meta/stationxml/` holds the metadata of the WB, SX, CZ
and 6A networks, downloaded from the FDSN web services of GEOFON and BGR.

* `stations.selection_path` is an optional text file with one code per line,
  `NET.STA` or `NET.STA.LOC`. Without it all stations are used.
  `meta/stations_names_example.txt` is the example list.
* Only sensors operating at `stations.time` are used (default: origin time of
  the first event).
* With channel-level StationXML every location code is a sensor of its own,
  with its own depth. The borehole chain `6A.LWS00` therefore yields 12
  sensors; select `6A.LWS00.00` to use only one of them. StationXML without
  channels yields one sensor per station at the surface.
* Stations outside the velocity model are skipped with a warning, and so are
  selected codes without metadata. Three codes of the example list (`GX.STC00`,
  `GX.TIS00`, `SX.MOBS7`) are not served under these codes by the FDSN web
  services; put their StationXML into `meta/stationxml/` if you have it.

To use the full temporary ELISE network (FDSN code X2), download its metadata,
remove `selection_path` from the configuration and set `stations.time` to a
date at which the network was running:

```sh
curl -o meta/stationxml/X2.xml \
  "https://geofon.gfz.de/fdsnws/station/1/query?network=X2&level=channel&format=xml"
```

### Events

`events.path` is a catalogue in Pyrocko's event file format (as written by
`pyrocko.model.dump_events`, Snuffler, Grond, …). Name, time, latitude,
longitude and depth are used:

```
name = 5463a490-0843-4102-bf2e-b9bacc5a1c79
time = 2025-09-01 02:41:06.507
latitude = 50.236448
longitude = 12.448897
depth = 13682.9
--------------------------------------------
```

`eikonal3d events` writes such a file with events distributed uniformly in a
box (`events.generator`: centre, half width, depth range, time range, seed).

### Velocity model

The model is a pair of P and S velocity grids in the
[NonLinLoc 3-D grid format](http://alomax.free.fr/nlloc/soft7.00/formats.html#_grid_):
`<path>.P.mod.hdr/.buf` and `<path>.S.mod.hdr/.buf`. This is the common
exchange format of 3-D models in earthquake location; NonLinLoc's `Vel2Grid`
and `Vel2Grid3D` produce it from layered models and from tomography results
(SIMUL2K or FDTOMO models), and qseek's 3-D travel-time tracer
imports it as well (not tested here). Requirements:

* grid types `VELOCITY` (km/s), `VELOCITY_METERS`, `SLOWNESS` or `SLOW_LEN`,
* the same node spacing in x, y and z, no rotation,
* a `TRANSFORM` line with `LatOrig` and `LongOrig`. x is east, y is north and z
  is depth below sea level, relative to that origin. Stations and events are
  projected with `pyrocko.orthodrome`, as in qseek; this differs from
  NonLinLoc's `SIMPLE` transform by about 0.1 % of the distance from the
  origin. For other transforms a warning is printed.

If you do not have a model, `eikonal3d model` builds one in a simple way
(`velocity_model.builder`): a 1-D background model in the `nd` format of
`pyrocko.cake` (depth [km], Vp, Vs [km/s], density per line; two lines with
the same depth make a discontinuity) plus any number of Gaussian anomalies,
each with a centre, standard deviations and a change of Vp and Vs in percent.

The background model of the example, `meta/west_bohemia.nd`, is the 1-D model
of the West Bohemia swarm region of Málek et al. (2005) as tabulated by
Horálek & Šílený (2013, Table 3a), with Vp/Vs = 1.67; the values above 0.2 km
and below 10 km depth are an extrapolation. The three anomalies of the example
are illustrative and not a published model: a body of high Vp/Vs in the focal
zone, a fast upper crust in the north-west and a slow shallow basin in the
south.

The model has to contain stations and events and should leave room around
them: a first arrival that would travel outside the box is not found. The top
of the grid has to be above the highest station. There is no topography; the
grid simply continues above the surface.

## Output

The two output files have one JSON object per line and event, like the files
of the same name that qseek writes.

`detections.json` holds the event: `time` (origin time), `uid`, and the
hypocentre as `lat`/`lon` of the model origin plus `east_shift`, `north_shift`
and `depth` in metres.

`detections_receivers.json` holds, for the event with the same `event_uid`, the
list of `receivers` (network, station, location, coordinates) and their
`phase_arrivals`:

```json
"phase_arrivals": {
  "cake:P": {
    "phase": "cake:P",
    "model":    {"phase": "cake:P", "time": "2025-09-01T02:41:09.326781Z", "tracer": ""},
    "observed": {"phase": "cake:P", "time": "2025-09-01T02:41:09.326781Z",
                 "detection_value": 1.0, "provider": ""},
    "station_delay": "PT0S"
  },
  "cake:S": {"…": "…"}
}
```

* `model.time` is the computed arrival time. `observed.time` is the same time
  plus, if `output.pick_noise_p` / `pick_noise_s` are set, Gaussian noise of
  that standard deviation; use it to mimic picking errors.
* The phase names are configurable (`output.phase_p`, `output.phase_s`). The
  defaults `cake:P` and `cake:S` are the names in catalogues that qseek
  computed with its 1-D ray tracer.
* Fields that only exist for real detections are placeholders: `semblance` and
  `detection_value` are 1, uncertainties and station delays 0, `magnitudes`
  and `features` empty.

In Python:

```python
from pathlib import Path
from eikonal3d.arrivals import read_qseek

results = read_qseek(Path("output"), "cake:P", "cake:S")
tp, ts = results.traveltimes          # seconds, shape (n_events, n_sensors)
print(results.stations[0].nsl(), tp[:, 0])
```

## Figures

`eikonal3d plot` writes eight figures to `output/plots/`; `docs/figures/` has
those of the example. Blue stands for P, orange for S and green for their
ratio in all of them.

| File | Content |
|---|---|
| `stations_events.png` | Map and two depth sections of all stations and events (above). |
| `events.png` | The same, zoomed to the hypocentres. |
| `model_vp.png`, `model_vs.png` | Slices of the model: velocity, and deviation from the median of each depth. |
| `model_vpvs.png` | Slices of Vp/Vs. |
| `traveltimes_distance.png` | Travel times against hypocentral distance, and Wadati diagram. |
| `traveltimes_stations.png` | Median, quartiles and range of the travel times at every station. |
| `traveltimes_direction.png` | Mean velocity along the path and S/P ratio by azimuth and distance. |

The model is sliced through the centre of the events, or through
`plot.slice_point` (east, north, depth).

![S velocity](docs/figures/model_vs.png)

![Travel times in different directions](docs/figures/traveltimes_direction.png)

![Travel times at each station](docs/figures/traveltimes_stations.png)

## Method and accuracy

Travel times are reciprocal, so the eikonal equation is solved once per sensor
and phase, with the sensor as source, and the solution is read at the
hypocentres. The cost is independent of the number of events: about 8 s per
sensor for P and S on the example grid (257 × 257 × 89 nodes at 250 m; one CPU
core, 0.6 GB of memory per process), divided by `solver.nworkers`.

Pyrocko's solver is a first-order fast-marching method. Used directly on the
250 m grid, its travel times are late by about 90 ms (P) at the distances of
the example, and the error depends on the direction of the ray relative to the
grid. `eikonal3d` therefore wraps the solver (see `src/eikonal3d/solver.py`):

1. *Richardson extrapolation* of solutions for grid spacing h and 2h, which
   removes the error that is proportional to h.
2. *Seeding*: travel times within 8 nodes of the source are not computed on
   the grid but given to the solver as start values.
3. *Refinement*: these start values come from the same procedure on a local
   grid with spacing h/4, which in turn starts from straight rays.
4. *Factoring*: the solver also marches the distance from the source. Travel
   time divided by this numerical distance is the mean slowness along the ray,
   in which errors common to both cancel. In a homogeneous model the result is
   exact.

Errors against exact ray-theoretical travel times in the 1-D West Bohemia
model (three sources near the surface, receivers within ±15 km at the given
depth below sea level; mean ± standard deviation, and largest error):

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

For earthquakes at depth the errors are thus a few tenths of a millisecond
(standard deviation 0.3 ms for P and 0.5 ms for S, at most 2 to 3 ms), about
0.01 % of the travel time. In the 3-D example model, halving the grid spacing
changes the arrival times by 0.3 ms (P) and 0.5 ms (S) in standard deviation
and by at most 1.1 and 2.5 ms.

Solving from the sensor is not only cheaper but also more accurate than
solving from the hypocentre, because the local refinement then sits where the
model is roughest. With the source at the hypocentre, the times at the sensors
of the borehole chain, which lie inside the steep near-surface gradient, are
off by up to 6 ms; with the source at the sensor the error stays below 0.6 ms.

The rows "above 0.5 km" show the limit of the method. The 1-D model rises
from 4.3 to 5.3 km/s within 200 m, which a 250 m grid cannot resolve, and rays
that run along this zone, between a station and a point less than about 1 km
below it, are up to 2 % early. If such paths matter, reduce `solver.spacing`
(the model is interpolated to it; time and memory grow by a factor of 8 when
the spacing is halved) or use a smoother model.

Further limitations:

* First arrivals only. At larger distances the first arrival can be a wave
  that dives into faster layers and is weak in real data.
* Flat earth: the model is Cartesian, like NonLinLoc grids. A spherical earth
  with the same velocity-depth function (`pyrocko.cake`) is faster by about
  1 ms at 10 km, 2 to 3 ms at 20 km and 5 to 6 ms at 30 km epicentral distance
  for P waves from 8–14 km depth. Keep this in mind when comparing with
  travel times of a spherical ray tracer.
* Pyrocko's solver occasionally reports `unexpected/untested code executed`
  where a model is very rough. `eikonal3d` passes this on as a warning; compare
  with a run at a smaller spacing in that case.

## Development

```sh
uv run pytest          # 26 tests, about 20 s
uv run ruff check
uv run ruff format
```

`tests/test_solver.py` checks the solver against exact solutions: homogeneous
and constant-gradient models, and a layered model for which
`tests/reference.py` traces rays analytically. The other tests cover the model
files, the station selection, the output format and the command line.

## References

* Heimann, S. et al. (2017). Pyrocko – an open-source seismology toolbox and
  library. GFZ Data Services. https://doi.org/10.5880/GFZ.2.1.2017.001
* Isken, M. P. et al. (2025). Qseek: a data-driven framework for automated
  earthquake detection, localization and characterization. *Seismica*.
  https://github.com/pyrocko/qseek
* Lomax, A. et al. (2000). Probabilistic earthquake location in 3D and layered
  models. In *Advances in Seismic Event Location*, Kluwer, 101–134.
* Horálek, J. & Šílený, J. (2013). Source mechanisms of the 2000 earthquake
  swarm in the West Bohemia/Vogtland region (Central Europe). *Geophys. J.
  Int.* 194, 979–999. https://doi.org/10.1093/gji/ggt138
* Málek, J., Horálek, J. & Janský, J. (2005). One-dimensional qP-wave velocity
  model of the upper crust for the West Bohemia/Vogtland earthquake swarm
  region. *Stud. Geophys. Geod.* 49, 501–524.
* Sethian, J. A. (1996). A fast marching level set method for monotonically
  advancing fronts. *Proc. Natl. Acad. Sci.* 93, 1591–1595.
* Fomel, S., Luo, S. & Zhao, H. (2009). Fast sweeping method for the factored
  eikonal equation. *J. Comput. Phys.* 228, 6440–6455.
