# Getting started: FluidCraft with an AI agent

This guide takes you from a fresh machine to your first gated change, made by an AI agent. Any coding agent that
can run shell commands works (Claude Code, Codex, Gemini CLI, Cursor and the like): FluidCraft is a command,
`fluidcraft`, a page in your browser, and a set of skills the agent reads. It says where each thing lives: the
agent's tools, the page that shows a run while it goes, the files a change writes, and the certificate at the end.

## 1. What runs on your machine

FluidCraft picks the best layer your machine has. `python -c "import fluidcraft; fluidcraft.status()"` says
which one.

| Tier | Machine | What runs | Levels of change |
|---|---|---|---|
| A | server GPU (H100, H200: sm_90) | the CUDA layer at full speed, and the JAX reference layer | 0 to 3 |
| B | other NVIDIA GPUs (A100, A40, RTX 30/40/50) | the CUDA layer with kernels sized to the GPU, and the reference layer | 0 to 3; a case larger than the GPU's memory is refused up front with the memory it needs |
| C | no NVIDIA GPU (any CPU) | the JAX reference layer | 0 and 1 in full; 2 and 3 pass as "pass (reference layer)": every check runs except the GPU-against-reference comparison, which runs later on a GPU machine |

[gpus.md](gpus.md) lists what was measured on each GPU.

## 2. Install

```bash
git clone https://github.com/scaling-group/FluidCraft
cd FluidCraft
./install.sh
```

`./install.sh` uses the active Python environment, or makes one in `.venv`, and installs the package. On Linux with an
NVIDIA GPU it also installs JAX's GPU build and builds the CUDA layer for that GPU (`cuda/install.sh --arch native`);
when the CUDA toolkit or GCC 13 is missing it names what is missing and keeps the reference layer. It ends with one
line on what the installation runs; `python -c "import fluidcraft; fluidcraft.status()"` gives the full report.
`./install.sh --no-cuda` stops after the reference layer; [install.md](install.md) gives the steps one by one.

## 3. Start a session and your agent

From the repository root, in a terminal of its own:

```bash
fluidcraft session
```

It runs the jobs and the run page, and prints the page's URL (it starts with `http://127.0.0.1:8765/`). Open it.
Leave the terminal open: Ctrl-C stops the page and the job runner, not runs already going.

1. The level decides which tools the agent may call: 0 reads the catalogue and runs existing cases, 1 adds case
   variants, 2 physics compositions, 3 new operator options. Change the port with `--port` if 8765 is taken.
2. Start your agent in the same repository and tell it where its guide is: start your first message with "Read
   AGENTS.md first" (with Claude Code you can instead add a file `CLAUDE.md` containing the line `@AGENTS.md`).
   The four skills in [skills/](../skills) describe each level's work; AGENTS.md points to them.
3. The agent works with `fluidcraft call <tool> key=value ...` (for example `fluidcraft call design
   target=cases/cylinder-staged/case.toml`). The call goes to the session, so its runs show on the page, and what
   you do on the page (run the design, edit a knob, leave a note) reaches the agent through `fluidcraft call
   session_events`. `fluidcraft call --list` prints the tools with their arguments;
   [tools.md](tools.md) describes each one.

**On a laptop first (a MacBook too).** Without an NVIDIA GPU everything runs on the JAX reference layer on the CPU.
Run `fluidcraft cost calibrate` once (seconds): it times this machine, so the design shows times for it. The
cylinder takes minutes to tens of minutes on a laptop. Every run's command is on the run page and in its
job folder (`job.json`, `command`); to run the same case larger or on a GPU, copy the case file to a clone on the
GPU machine and run that command there, for example in a batch job of your cluster's scheduler.

**On a GPU server.** Clone, install and start the session and the agent on the server, in the repository, the
same way. Open the run page from your own computer through an SSH tunnel:

```bash
ssh -L 8765:127.0.0.1:8765 your-server
```

and open the URL the session printed.

## 4. Ask for what you want

Write the request in plain words. Examples, one per level:

| Level | Request |
|---|---|
| 0 | "Can FluidCraft give me the drag of a sphere at Re 100? How accurate, and what would it cost?" |
| 1 | "What is the drag of a sphere 15% larger than the catalogue's, at the same Reynolds number? I want a certificate and the change gated." |
| 2 | "Simulate a heated solid sphere in a closed box where the temperature drives the flow by buoyancy, and get it through the checks for new physics combinations." |
| 3 | "Add a limited convection scheme as a new option, with criteria frozen first, and take it through the operator gate." |

What the agent does first:

- picks the nearest validated case in the catalogue and tells you how far your request is from it;
- calls `plan` and tells you how long the work should take on your machine, step by step (for example "expected
  52 to 91 min: geometry check, quick certificate, full certificate, gate --scope spec");
- gives you the link to the run page.

Long runs are normal in CFD. The estimate is there so you know what to expect; a run that goes past it keeps
going, and only you stop it.

### The experiment and its resolution

The agent designs the experiment from what you ask for (the body, the physics, the box, the quantities you want),
writes it as a case file and shows you its set-up. Together with it, it gives the resolution, and that is where
the accuracy comes from: a new simulation has nothing to be checked against, so the case rests on a validation
case of the same main physics at numbers within a factor of 3 (`fluidcraft advise` names it; the shape may
differ), run with this solver on a ladder of grids and compared with published results. The recommended
resolution is the coarsest grid on which the validation case lies within 1% of the published results; the agent
tells you the accuracy to expect there and the time on your machine. Today three validation cases carry their
ladders: the cylinder in a free stream at Re 100 (`cases/cylinder-staged`), the fixed sphere at Re 100 and the
cylinder oscillating in fluid at rest (Re 100, KC 5).

For `cases/cylinder-staged` with Re set to 150, on a laptop GPU (RTX 5070 Ti Laptop), `fluidcraft design` gives:

| Resolution | Time here | Accuracy of the validation case there |
|---|---|---|
| D/h 8 | about 3.5 min | Strouhal number 1.4% below its range, mean drag 6.2% above |
| D/h 12 (recommended) | about 4.1 min | mean drag 0.5% above its range |
| D/h 16 | about 5.4 min | mean drag 0.2% below its range |
| D/h 24 | about 9.1 min | Strouhal number 0.2% above, mean drag 0.5% below |
| D/h 32 | about 17 min | Strouhal number 0.2% above, mean drag 0.3% below |

with the note that Re 150 is within a factor of 3 of the validation case's Re 100. You can change the
resolution or anything else; then the agent runs it (or press **Run** on the page). Running writes the
resolution and the validation case's numerical settings into the case file; the box and the physics stay yours.
Where your box differs from the validation case's, the design says the accuracy holds less well there.

The details (the case's knobs, the output intervals, the stage-by-stage buttons) are folded under **Details** on
the page, for when you want to see or change them.

## 5. Watch the run page

The run page shows one run while it goes, and refreshes itself every 3 seconds.

![The run page while the compose gate runs](images/run-page-running.png)

- **Top:** the case, the level, the hardware tier and device, and the files the change wrote.
- **Time:** time elapsed against the plan's estimate.
- **Steps:** the plan's steps in order, each with its state (waiting, running, done, failed, stopped), its own
  time bar and its estimate. The running step shows its last log lines and a **Stop** button.
- **Checks:** every finished check as a plain sentence, with its value, its limit and a pass, fail or n/a mark.
  Each report starts with one line that says what the verdict means. The raw JSON is one click away.
- **Pictures:** pictures and films a run writes appear at the bottom.

![The run page after the checks](images/run-page-finished.png)

The page listens on your own machine only (127.0.0.1), and its URL carries a random token. A Stop request must
come from the page itself.

## 6. Read the result

The agent ends with an answer: the numbers, the verdict of each gate, and what the verdict shows and does not
show. The verdict words:

| Verdict | Meaning |
|---|---|
| `pass` | every check of the level ran and passed |
| `pass (reference layer)` | on a machine with no NVIDIA GPU: every check passed except the GPU-against-reference comparison, which was not run here |
| `incomplete` | nothing failed, but a required check did not run (the report names it) |
| `fail` | a check failed (the report names it, with its value and limit) |

A pass is verification: the code computes what it claims to compute, consistently. It is not validation, which
needs a comparison with experiments or published results. The certificate says which applies, and how far your
case is from a validated catalogue case (inside, adjacent or outside).

## 7. Where things are

| What | Where |
|---|---|
| The agent's guide and the skills | `AGENTS.md`, `skills/` |
| The files a change wrote | your repository; `git status` and `git diff` show them |
| A run's folder | `.fluidcraft/jobs/<job-id>/` in the repository |
| The certificate | `result.json` in the run's folder (the agent can read it with `read_certificate`) |
| The case's own results (drag, orders, ...) | `report.json` beside the certificate |
| The run's log | `stdout.txt` and `stderr.txt` |
| A one-run status page, without the server | `status.html` in the run's folder |
| How long things take on your machine | `stage_history.jsonl` in `.fluidcraft/jobs/`; `plan` learns from it |
| The session (process, page URL, level) | `server.json` in `.fluidcraft/jobs/` |

## 8. When something goes wrong

- **The agent says `fluidcraft` is not found.** Start the agent from a shell where the environment is active, or
  tell it to use `/path/to/.venv/bin/python -m fluidcraft.cli` in place of `fluidcraft`.
- **A run takes longer than its estimate.** The run page says so. Wait, or press Stop and ask the agent for a
  smaller grid or a quick run first.
- **"does not fit this GPU: needs about X GB".** The case is larger than your GPU's memory. Ask for a coarser
  grid or a quick run, or run it on a larger GPU.
- **No NVIDIA GPU.** Everything runs on the reference layer. Levels 2 and 3 end in `pass (reference layer)`;
  the comparison with the GPU runs on a GPU machine.
