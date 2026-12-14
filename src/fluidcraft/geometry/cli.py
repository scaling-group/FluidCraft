"""``fluidcraft geometry show|check``.

* ``fluidcraft geometry show`` lists the shapes library and the cases whose body a program can replace;
  ``show <program>`` prints a program's parameters, defaults and declarations (``--case`` adds where that case puts
  the body; ``--copy-to cases/<name>/geometry.py`` copies a library program to start a new shape from);
* ``fluidcraft geometry check <case.toml | case>`` runs the geometry gates and prints one JSON object (exit status
  0 when every gate passes or does not apply, 1 when one fails). With a ``case.toml``, its ``[case] bench`` (or
  ``anchor``) names the case and its ``[geometry]`` table the program; with a case id, ``--program`` and ``--param``
  give them (default: the case's own library program).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from . import case_geometry
from .program import library, load


def add_parser(sub) -> None:
    geo = sub.add_parser("geometry", help="geometry programs: show the shapes library, check a program (gates)")
    gsub = geo.add_subparsers(dest="geometry_command", required=True)
    show = gsub.add_parser("show", help="the shapes library, or one program's parameters")
    show.add_argument("program", nargs="?", help="a library name (cylinder2d) or a path to a geometry.py")
    show.add_argument("--case", help="also show where this case puts the body (a case id or catalogue id)")
    show.add_argument("--copy-to", type=Path, help="copy the program's source to this new file")
    show.add_argument("--json", action="store_true", help="print JSON")
    check = gsub.add_parser("check", help="run the geometry gates; prints a JSON object")
    check.add_argument("target", help="a case.toml with a [geometry] table, or a case id (sphere_3d.run, sphere-re100-3d)")
    check.add_argument("--program", help="with a case id: a library name or a path to a geometry.py")
    check.add_argument("--param", action="append", default=[], metavar="NAME=VALUE",
                       help="with a case id: a parameter value (JSON, or a bare string); repeat for more")
    check.add_argument("--grid", help="a named grid of the case (default: its coarsest recorded grid)")
    check.add_argument("--quick", action="store_true", help="on the case's quick grid")
    check.add_argument("--nonce", help="seed of the sample points (hex); default random, recorded in the output")
    check.add_argument("--no-bitwise", action="store_true", help="skip the default.bitwise proof")
    check.add_argument("--out", type=Path, help="also write the JSON to this file")


def read_case_toml(path: Path) -> tuple[str, dict | None, Path]:
    """``(case, [geometry] table or None, folder)`` of a case.toml. A minimal reader: the full CaseSpec (knobs,
    run settings) is read by the harness's spec reader; only ``[case]`` and ``[geometry]`` matter here."""
    import tomllib

    data = tomllib.loads(path.read_text(encoding="utf-8"))
    case = data.get("case", {})
    name = case.get("bench") or case.get("anchor")
    if not name:
        raise ValueError(f"{path}: [case] needs 'bench' (for example b22.B22) or 'anchor' (a catalogue id)")
    try:
        case_geometry.find(name)
    except KeyError:
        if case.get("anchor"):
            name = case["anchor"]
    return name, data.get("geometry"), path.parent


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _show(args) -> int:
    if args.program is None:
        out = {"library": {}, "cases": {}}
        for name in library():
            prog = load(name)
            out["library"][name] = {"dim": prog.dim, "host": prog.host, "params": sorted(prog.params),
                                    "differentiable": list(prog.differentiable),
                                    "about": (prog.module.__doc__ or "").strip().split("\n")[0]}
        for key, a in case_geometry.ANCHORS.items():
            out["cases"][key] = {"catalogue": list(a.catalogue), "program": a.program, "wired": a.wired}
        if args.json:
            print(json.dumps(out, indent=1))
            return 0
        print("shapes library (fluidcraft geometry show <name>):")
        for name, v in out["library"].items():
            print(f"  {name:13s} {v['dim']}D {'host ' if v['host'] else ''}{v['about']}")
        print("cases with a geometry anchor (wired: the case reads [geometry] from its spec):")
        for key, v in out["cases"].items():
            print(f"  {key:9s} {v['program']:13s} {'wired' if v['wired'] else 'proof only':10s} "
                  f"{', '.join(v['catalogue'])}")
        return 0
    prog = load(args.program, Path.cwd())
    info = {"program": args.program, "path": str(prog.path), "sha256": prog.sha256, "dim": prog.dim,
            "host": prog.host, "differentiable": list(prog.differentiable),
            "length": getattr(prog.module, "LENGTH", None) if not callable(getattr(prog.module, "LENGTH", None))
            else "function of p",
            "params": {k: {"default": list(v.default) if isinstance(v.default, tuple) else v.default, "kind": v.kind,
                           "min": v.min, "max": v.max, "choices": list(v.choices) if v.choices else None,
                           "doc": v.doc} for k, v in prog.params.items()},
            "volume": prog.volume(prog.defaults()), "about": (prog.module.__doc__ or "").strip()}
    if args.case:
        a = case_geometry.find(args.case)
        lay = a.layouts(False)[0]
        p = prog.resolve(frame={k: v for k, v in lay.frame.items() if k in prog.params})
        info["case"] = {"case": a.case, "grid": lay.name, "h": lay.h, "box": [list(lay.lo), list(lay.hi)],
                        "frame": {k: list(v) if isinstance(v, tuple) else v for k, v in lay.frame.items()},
                        "volume": prog.volume(p)}
    if args.copy_to is not None:
        if args.copy_to.exists():
            print(f"{args.copy_to} exists; not overwritten", file=sys.stderr)
            return 2
        args.copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prog.path, args.copy_to)
        info["copied_to"] = str(args.copy_to)
    if args.json:
        print(json.dumps(info, indent=1))
        return 0
    print(f"{prog.name} ({prog.dim}D{', host program' if prog.host else ''})  {prog.path}\n")
    print(info["about"] + "\n")
    print("parameters:")
    for k, v in info["params"].items():
        bounds = f" in [{v['min']}, {v['max']}]" if v["min"] is not None or v["max"] is not None else ""
        choices = f" one of {v['choices']}" if v["choices"] else ""
        print(f"  {k:12s} {v['kind']:6s} default {v['default']}{bounds}{choices}  {v['doc']}")
    print(f"differentiable: {info['differentiable']}   reference length: {info['length']}")
    if "case" in info:
        print(f"\n{info['case']['case']} puts it at: {info['case']['frame']} (grid {info['case']['grid']}, "
              f"h = {info['case']['h']:g})")
    if "copied_to" in info:
        print(f"\ncopied to {info['copied_to']}")
    return 0


def _check(args) -> int:
    from . import gates

    target = Path(args.target)
    knobs = None
    if target.suffix == ".toml" and target.is_file():
        import tomllib

        case, block, base = read_case_toml(target)
        knobs = tomllib.loads(target.read_text(encoding="utf-8")).get("knobs") or None
    else:
        case, block, base = args.target, None, Path.cwd()
        if args.program or args.param:
            program = args.program or case_geometry.find(case).program
            block = {"program": program, "params": dict(p.split("=", 1) for p in args.param)}
            block["params"] = {k: _value(v) for k, v in block["params"].items()}
    result = gates.check(case, block, base, quick=args.quick, grid=args.grid, nonce=args.nonce,
                         bitwise=not args.no_bitwise, knobs=knobs)
    text = json.dumps(result, indent=1, default=str)
    print(text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if result["verdict"] == "pass" else 1


def run(args) -> int:
    if args.geometry_command == "show":
        return _show(args)
    return _check(args)


def main(argv=None) -> int:
    """``python -m fluidcraft.geometry.cli ...``: the same as ``fluidcraft geometry ...``."""
    import argparse

    import jax

    jax.config.update("jax_enable_x64", True)
    parser = argparse.ArgumentParser(prog="fluidcraft")
    sub = parser.add_subparsers(dest="command", required=True)
    add_parser(sub)
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
