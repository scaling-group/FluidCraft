# Level-1 example: the oscillating cylinder at Re 35, KC 1

`case.toml` takes the oscillating cylinder (`oscillating-cylinder-2d`, bench case `oscillating_cylinder_2d.run`) and sets its knob `case` to
the recorded variant `re35kc1`: Re 35, KC 1 (reference values from Dutsch et al. 1998, table 2, and Wang's
small-KC theory). Every other knob keeps its default; the wall shift is set by the anchor.

```bash
fluidcraft envelope --spec cases/oscillating-cylinder-re35/case.toml            # nothing runs
fluidcraft certify --spec cases/oscillating-cylinder-re35/case.toml --quick     # quick run: D/h 16, one period
fluidcraft gate                                                                    # the working tree as the candidate
```

Expected envelope class: `outside`. The catalogue's validated results are at Re 100, KC 5; this variant is 0.46
decades away in Re and 0.70 in KC, beyond the 0.3 decades of `adjacent`. The certificate then reads "new result,
verification checks only, not validated" and records the distance. A variant outside the envelope runs and is
certified like any other; its numbers are new results to be checked on three grids.

To start your own variant, copy `case.toml` (without this README) into a new folder `cases/<name>/` and edit it:
the level-1 gate accepts only `cases/<name>/case.toml` and `cases/<name>/geometry.py`.
