"""The agent harness: a catalogue of validated cases (:mod:`.catalogue`), advice on a new problem
(:mod:`.advise`) and short-run certificates (:mod:`.certify`). Command line: ``fluidcraft info|advise|certify``.

Nothing here imports the solver at import time; :mod:`.certify` imports a case only when it runs one.
"""
