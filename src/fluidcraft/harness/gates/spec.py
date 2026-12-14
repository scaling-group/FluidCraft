"""The level-1 spec gates: the checks of a case.toml a candidate adds or changes (fluidcraft.harness.spec_gates).
Each case.toml is loaded, resolved and run once, in the candidate's own interpreter; these functions hand the
pipeline the rows of one gate."""

from __future__ import annotations

from .. import spec_gates
from . import register


@register("spec.schema", evidence="E1", owner="spec")
def spec_schema(ctx):
    return spec_gates.via(ctx, "spec.schema")


@register("spec.layout", evidence="E1", owner="spec")
def spec_layout(ctx):
    return spec_gates.via(ctx, "spec.layout")


@register("run.health", evidence="E1", owner="spec")
def run_health(ctx):
    return spec_gates.via(ctx, "run.health")


@register("run.reference", evidence="E3", owner="spec")
def run_reference(ctx):
    return spec_gates.via(ctx, "run.reference")
