"""The tool surface for agents: the harness as tools (``fluidcraft call`` and ``fluidcraft session``, docs/tools.md).

:mod:`.tools` holds the tools as plain Python functions with typed signatures (every argument is checked against
them); :mod:`.jobs` runs the long ones as local subprocesses behind job handles; :mod:`.commands` names the
command each harness stage adds and says whether this build has it; :mod:`.call` and :mod:`.run_page` give them to
an agent with a shell and to the user's run page. Nothing here submits to a cluster: every run is a local process
of the ``fluidcraft`` command or of :mod:`.worker`.
"""
