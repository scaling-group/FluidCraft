"""L2 of the harness: compositions of a step with modules at the points of its time step.

:mod:`.manifest` (the ``compose.toml`` manifest, its static check and the recipe check), :mod:`.lockstep` (the
general lockstep executor), :mod:`.invariants` (conservation checks per module), :mod:`.verdicts` (the gates as
check rows), :mod:`.evidence` (the evidence of one manifest; ``fluidcraft compose check`` and ``fluidcraft compose
gate``). The thresholds and the module table are judge-side, in ``fluidcraft/harness/gates/compose.json``.
"""
