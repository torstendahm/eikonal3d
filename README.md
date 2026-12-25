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
| `eikonal3d all CONFIG` | All of the above. |

The model and the catalogue are generated again only when their settings in the
configuration have changed. A record next to the files (`*.settings.yaml`)
holds these settings and the checksums of the generated files, and a record in
the output directory (`detections.settings.yaml`) tells what the arrival times
were computed from. With them,

* `run` and `plot` stop if the model or the catalogue is not what the `builder`
  or `generator` section describes,
* `plot` leaves out the travel-time figures, with a warning, if the arrival
  times were computed from another model, catalogue, set of stations or other
  settings,
* a file that eikonal3d did not generate, or that was changed afterwards, is
  never overwritten unless you pass `--force`.

To use a model or a catalogue of your own, remove the `builder` or `generator`
section.

Limitations in short (details in [docs/method.md](docs/method.md)): first
arrivals only; smooth models (a warning is printed for sharp velocity
contrasts); flat earth, no topography; solver errors of a few tenths of a
millisecond for the example, a few milliseconds in less favourable 3-D
geometries (S waves along a thin zone of low or high velocity: up to about
20 ms in `config_dike.yaml`), and up to 2 % for paths that run along the
near-surface layers.

## Input

Everything is set in one YAML file; [`config.yaml`](config.yaml) is the
commented example. Lengths are in metres, velocities in m/s, times in UTC.
Depth is positive downwards and relative to sea level. Relative paths refer to
the directory of the configuration file. The file is read with Pyrocko's
`guts`, which is why every section, and every anomaly, starts with a type tag
such as `!eikonal3d.SolverConfig`.

### Stations

Stations are read from StationXML files with Pyrocko (`stations.stationxml_paths`,
glob patterns allowed). `meta/stationxml/` holds the metadata of the WB, SX, CZ
and 6A networks, downloaded from the FDSN web services of GEOFON and BGR.

* `stations.selection_path` is an optional text file with one code per line,
  `NET.STA` or `NET.STA.LOC`; wildcards are allowed (`X2.*`). Without it all
  stations in the files are used. `meta/stations_names_example.txt` is the
  example list.
* Only sensors operating at `stations.time` are used (default: origin time of
  the first event).
* With channel-level StationXML every location code is a sensor of its own,
  with its own depth. The borehole chain `6A.LWS00` therefore yields 12
  sensors, which differ only in their location code; select `6A.LWS00.00` to
  use one of them. StationXML without channels yields one sensor per station
  at the surface.
* A sensor is placed `depth` below `elevation`, as in Pyrocko and qseek. Some
  StationXML files give the elevation of the sensor itself instead of that of
  the surface (in the example `SX.TANN`: 836 m with a depth of 34 m, the
  station being at 870 m); such a sensor ends up too deep by its depth. The
  output files list the elevation and depth that were used.
* Stations outside the velocity model are skipped with a warning, and so are
  selected codes without metadata or not operating at that time. Three codes
  of the example list (`GX.STC00`, `GX.TIS00`, `SX.MOBS7`) are not served
  under these codes by the FDSN web services; put their StationXML into
  `meta/stationxml/` if you have it.

To use the temporary ELISE network (FDSN code X2), download its metadata into
a directory of its own, and in a copy of `config.yaml` point
`stations.stationxml_paths` to it, remove `selection_path`, set
`stations.time` to a date at which the network was running (for example
`2025-09-15 00:00:00`) and choose another `output.path`:

```sh
mkdir -p meta/x2
curl -o meta/x2/X2.xml \
  "https://geofon.gfz.de/fdsnws/station/1/query?network=X2&level=channel&format=xml"
```

About 180 of the 208 stations that were running in September 2025 are inside
the example model (±32 km around Nový Kostel); the others, up to 52 km away,
are skipped with a warning unless `east_range` and `north_range` of the model
builder are widened. Computing time grows with the number of sensors and, like
the memory, with the number of nodes: the 180 X2 stations together with the
permanent ones (214 sensors) take 10 to 15 minutes in the example model with
4 workers.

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

Every event needs a name of its own, which becomes its `uid` in the output
(qseek itself uses UUIDs), a time and a depth.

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
  with finite, positive values; they are taken as the velocities at the nodes,
* the same node spacing in x, y and z, no rotation,
* a `TRANSFORM` line with `LatOrig` and `LongOrig`. x is east, y is north and z
  is depth below sea level, relative to that origin. Stations and events are
  projected with `pyrocko.orthodrome`, as in qseek; this differs from
  NonLinLoc's `SIMPLE` transform by about 0.1 % of the distance from the
  origin. For other transforms a warning is printed.
* The solver needs an odd number of nodes along each axis; the last plane of
  nodes is ignored where the number is even.

If you do not have a model, `eikonal3d model` builds one in a simple way
(`velocity_model.builder`): a 1-D background model in the `nd` format of
`pyrocko.cake` (depth [km], Vp, Vs [km/s], density per line; two lines with
the same depth make a discontinuity) plus any number of anomalies, each with
a centre and a change of Vp and Vs in percent there:

* `!eikonal3d.GaussianAnomaly`: a Gaussian with the standard deviations
  `sigma` in east, north and depth direction.
* `!eikonal3d.EllipsoidAnomaly`: a thin, inclined ellipsoid, like a dike or a
  fault zone. Its axes are `length` along `strike`, `width` down `dip` (not
  the thickness) and `length / aspect_ratio`, its thickness, across; a longer
  ellipsoid of the same aspect ratio is thicker as well. Strike and dip are
  those of a fault in Pyrocko: the strike in degrees clockwise from north, the
  dip from the horizontal, and the ellipsoid dips to the right of the strike
  direction (add 180° to the strike for the other side). The velocity change
  is largest in the centre, half of that on the surface of the ellipsoid, and
  falls off like a Gaussian: a tenth is left at 1.8 times that size.

An anomaly has to be at least two node spacings thick (for a Gaussian one,
2.355 times its smallest `sigma`), and the changes of several anomalies
multiply.

`config_dike.yaml` is the example with such an anomaly in place of the
Gaussian ones: a zone of low velocities and high Vp/Vs through the
hypocentres, 8 km long, 6 km wide and 1 km thick, that strikes
north-north-west (340°) and dips 80° to the east-north-east
(`uv run eikonal3d all config_dike.yaml`, output in `output_dike/`). Waves
that travel along such a thin zone need a finer grid than the others: the
program warns about it and names the `solver.spacing` to use (see "Thin
anomalies" in [docs/method.md](docs/method.md)). `config_dike_125.yaml` is
the same example with that spacing, 125 m; it takes about 35 minutes and 12 GB
of memory and writes to `output_dike_125/`.

![Vp/Vs of the model with a dike-like anomaly](docs/figures/dike_model_vpvs.png)

The ranges of the box are rounded to an even number of cells. Each node gets
the mean slowness of the 1-D model within one node spacing, so that thin
layers keep their travel time; a discontinuity becomes a transition over two
to three node spacings.

The background model of the example, `meta/west_bohemia.nd`, is the 1-D model
of the West Bohemia swarm region of Málek et al. (2005) as tabulated by
Horálek & Šílený (2013, Table 3a), with Vp/Vs = 1.67; the values above 0.2 km
and below 10 km depth are an extrapolation. The three anomalies of `config.yaml`
are illustrative and not a published model: a body of high Vp/Vs in the focal
zone, a fast upper crust in the north-west and a slow shallow basin in the
south.

The model has to contain stations and events and should leave room around
them: a first arrival that would travel outside the box is not found. The top
of the grid has to be above the highest station. There is no topography; the
grid simply continues above the surface. The solver is made for smooth models:
`run` prints the largest velocity difference between neighbouring nodes and
warns above 25 % (see [docs/method.md](docs/method.md)).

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
    "model":    {"phase": "cake:P", "time": "2025-09-01T02:41:09.327608Z", "tracer": ""},
    "observed": {"phase": "cake:P", "time": "2025-09-01T02:41:09.327608Z",
                 "detection_value": 1.0, "provider": ""},
    "station_delay": "PT0S"
  },
  "cake:S": {"…": "…"}
}
```

* `model.time` is the computed arrival time. `observed.time` is the same time
  plus, if `output.pick_noise_p` / `pick_noise_s` are set, Gaussian noise of
  that standard deviation; use it to mimic picking errors. Every arrival has
  an observation; missing picks are not simulated.
* The phase names are configurable (`output.phase_p`, `output.phase_s`). The
  defaults `cake:P` and `cake:S` are the names in catalogues that qseek
  computed with its 1-D ray tracer.
* Sensors of a borehole chain share network and station code. Identify a
  receiver by network, station and location.
* Fields that only exist for real detections are placeholders: `semblance` and
  `detection_value` are 1, uncertainties and station delays 0, `magnitudes`
  and `features` empty.

In Python:

```python
from pathlib import Path
from eikonal3d.arrivals import read_qseek
from eikonal3d.velocity import VelocityModel

results = read_qseek(Path("output"), "cake:P", "cake:S")
tp, ts = results.traveltimes  # modelled, seconds, shape (n_events, n_sensors)
tp_noisy, ts_noisy = results.observed  # with pick noise
print(results.stations[0].nsl(), tp[:, 0])

# The true velocities at the hypocentres, to compare an estimate of Vp/Vs with
model = VelocityModel.load("models/west_bohemia")
vp, vs = (model.grid(phase).linear(results.events) for phase in "PS")
print((vp / vs).min(), (vp / vs).max())
```

## Figures

`eikonal3d plot` writes eight figures to `output/plots/`; `docs/figures/` has
those of the example. Quantities of P waves are blue, those of S waves orange
and ratios of the two green; deviations of the model are red where it is slow
and blue where it is fast.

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
`plot.slice_point` (east, north, depth). The travel-time figures show the
`observed` times, that is with pick noise if there is any. The slope of the
Wadati diagram gives a Vp/Vs that is an average along all ray paths (1.680 in
the example), not the value at the sources (up to 1.76). In a dense network,
station codes are written only where there is room, and
`traveltimes_stations.png` grows by one row per sensor.

![S velocity](docs/figures/model_vs.png)

![Travel times in different directions](docs/figures/traveltimes_direction.png)

![Travel times at each station](docs/figures/traveltimes_stations.png)

## Method and accuracy

Travel times are reciprocal, so the eikonal equation is solved once per sensor
with Pyrocko's fast-marching solver and read at the hypocentres; the cost does
not depend on the number of events. Used directly, the first-order solver is
about 90 ms late on a 250 m grid. `eikonal3d` reduces this error by two orders
of magnitude with Richardson extrapolation, a refined grid around the source
and a factored form of the travel time.

| | Pyrocko FMM, 250 m | eikonal3d, 250 m |
|---|---|---|
| P, sources at 8–14 km depth, 1-D model | 91 ± 25 ms | −0.2 ± 0.3 ms, at most 1.7 ms |
| S, same | 152 ± 42 ms | −0.3 ± 0.5 ms, at most 2.9 ms |
| P and S in the 3-D example, against ray bending | | −0.1 ± 0.3 and −0.3 ± 0.7 ms, at most 1.0 and 2.1 ms |

These numbers hold for the geometry of the example. Rays through strong
anomalies to distant receivers, rays along thin slow zones, paths along the
thin near-surface layers and models with sharp contrasts are less accurate.
[docs/method.md](docs/method.md) has the method, the full table, the checks
in 3-D and the limitations. To judge the accuracy for your own model, run once
with half the node spacing (`solver.spacing`) and compare.

## Development

```sh
uv run pytest          # about 40 s
uv run ruff check
uv run ruff format
```

`tests/test_solver.py` checks the solver against exact solutions: a
homogeneous model, a model with an oblique velocity gradient, and layered
models for which `tests/reference.py` traces rays analytically. The other
tests cover the model files and the model builder with its anomalies (among
them the delay of waves that cross a dike-like zone), the station selection,
the output format, the figures and the command line.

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

## License

GNU General Public License, version 3 (GPLv3); see [LICENSE](LICENSE).
