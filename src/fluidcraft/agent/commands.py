"""The commands the harness gates add to ``fluidcraft``, and whether this build has them.

Each gate tool runs one ``fluidcraft`` subcommand as a local subprocess and reads the JSON
object it prints. Whether the subcommand exists is read from the command's own help (``fluidcraft --help``,
``fluidcraft <command> --help``), once per server process, so a build that has not got a gate yet answers
"not available in this build" instead of failing.

Commands (one row each in ``COMMANDS``):

=================  ==========================================================================================  =====
tool               command                                                                                     level
=================  ==========================================================================================  =====
envelope           ``fluidcraft envelope [case] [--spec <case.toml>] [--quick]``                               0
cost_quote         ``fluidcraft cost quote <id> [--cells N] [--Re R] ... --json``                              0
case_new           ``fluidcraft case new <catalogue id> cases/<name>/case.toml``                               1
gate               ``fluidcraft gate [--scope <scope>] [--judge <rev>] [--seed S] [candidate]``                1-3
geometry_check     ``fluidcraft geometry check <case.toml> [--quick] [--no-bitwise]``                          1
compose_check      ``fluidcraft compose check <compose.toml>``                                                 2
compose_gate       ``fluidcraft compose gate <toml> [--steps N] [--seed S] [--judge-commit C] [--regress]``    2
operator_slots     ``fluidcraft operator slots``                                                               3
operator_init      ``fluidcraft operator init <name> --slot <slot> --option <option>``                         3
operator_freeze    ``fluidcraft operator freeze <name>``                                                       3
operator_gate      ``fluidcraft operator gate <name> [--stages a,b] [--suite-run DIR] [--regress R]``          3
=================  ==========================================================================================  =====

``score --spec`` and ``certify --spec`` (a case specification file) are used when ``--spec`` is in the help of
those commands.
"""

from __future__ import annotations

import contextlib
import functools
import io
import re

COMMANDS = {
    "envelope": ("envelope",),
    "look": ("look",),
    "refine": ("refine",),
    "cost_quote": ("cost", "quote"),
    "case_new": ("case", "new"),
    "gate": ("gate",),
    "geometry_check": ("geometry", "check"),
    "compose_check": ("compose", "check"),
    "compose_gate": ("compose", "gate"),
    "operator_slots": ("operator", "slots"),
    "operator_init": ("operator", "init"),
    "operator_freeze": ("operator", "freeze"),
    "operator_gate": ("operator", "gate"),
}


@functools.lru_cache(maxsize=None)
def help_text(*words: str) -> str:
    """The help that ``fluidcraft <words> --help`` prints (empty when the command does not exist)."""
    from .. import cli

    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            cli.main(list(words) + ["--help"])
        except SystemExit as ex:
            if ex.code not in (0, None):
                return ""
        except Exception:       # a subcommand that cannot even print its help is not usable either
            return ""
    return out.getvalue()


def subcommands(*words: str) -> tuple:
    """The names inside braces in the help of ``fluidcraft <words> --help`` (argparse lists subcommands and
    positional choices as ``{a,b,c}``; option choices are included too, which no command name collides with)."""
    names = []
    for group in re.findall(r"\{([A-Za-z0-9_,\-]+)\}", help_text(*words)):
        names += [n for n in group.split(",") if n not in names]
    return tuple(names)


def has(tool: str) -> bool:
    """Whether this build has the command of ``tool`` (a key of ``COMMANDS``): its first word is a subcommand of
    ``fluidcraft``, and its second word is listed by the first one's help or has a help of its own."""
    words = COMMANDS[tool]
    if words[0] not in subcommands():
        return False
    if len(words) == 1 or words[1] in subcommands(words[0]):
        return True
    return bool(help_text(*words))


def has_flag(command: str, flag: str) -> bool:
    """Whether ``fluidcraft <command> --help`` lists ``flag``."""
    return re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", help_text(command)) is not None


def unavailable(tool: str) -> dict:
    """The answer of a gate tool whose command this build does not have."""
    command = "fluidcraft " + " ".join(COMMANDS[tool])
    return {"available": False, "tool": tool,
            "message": f"not available in this build: this fluidcraft has no `{command}` command",
            "command": command}
