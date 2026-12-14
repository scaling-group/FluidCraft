# Level-1 example: a larger sphere

`case.toml` takes the catalogue's fixed sphere (`sphere-re100-3d`, bench case `sphere_3d.run`, Re 100) and makes the sphere's
diameter 10% larger (1.1 instead of 1.0) through the library program `sphere3d`. Nothing else changes: the box, the
Reynolds number, the grids and the scheme are the anchor's.

```bash
fluidcraft envelope --spec cases/sphere-larger/case.toml               # nothing runs
fluidcraft certify --spec cases/sphere-larger/case.toml --quick        # quick run: d = 8, 2 time units
fluidcraft gate                                                           # the working tree as the candidate
```

Expected envelope class: `adjacent` (only the shape parameter `diameter` differs, by 0.10 relative; at most 10% is
adjacent): "adjacent to a validated case, verification checks only, not validated". A quick certificate is a health
check of the run.

To start your own variant, copy `case.toml` (without this README) into a new folder `cases/<name>/` and edit it:
the level-1 gate accepts only `cases/<name>/case.toml` and `cases/<name>/geometry.py`.
