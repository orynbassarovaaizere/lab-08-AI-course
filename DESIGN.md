# Design notes

## 1. What the program remembers, and what it recomputes

| Information | Saved in the checkpoint, or recomputed? | Why |
|---|---|---|
| fee, seed, alpha, half-life, epsilon | saved | a resume must use the same settings, and the program has to check that the given ones match |
| days trained so far | saved | `evaluate` reports it, and it is a check (it must equal the sum of the visit counts) |
| the table Q (11 × 11) | saved | this is what was learned; `-inf` for orders that do not fit is written as `null` |
| visit count of every (stock, order) pair | saved | the step size `alpha / (1 + n / half_life)` depends on it; without it the next update would use the wrong step |
| the shop: stock, day of the episode, demand generator state | saved (`InventoryEnv.get_state()`) | the next demand and the end of the 100-day episode depend on it |
| the exploration generator state | saved (`bit_generator.state`) | the next ε-greedy choice depends on it; a new generator would give different random orders |
| the legal-order mask, the shop parameters | recomputed | they follow from the fee alone |
| the greedy policy, its score, the optimum, the hash | recomputed by `evaluate` | they follow from Q and the fee; saving them could only make them disagree with Q |

The program is deterministic, so it could save only fee, seed and days and replay all the days on
resume. I do not do that because: (1) replaying costs time that grows with every session (after
a year of real days the program would replay the whole year each morning), (2) the task says the
program must remember, not redo, and a test checks that a resume runs only the new days, and (3) a
replay only gives the same table if the code and library versions are exactly the same as before; a
change in my functions or in numpy's random stream would silently change the past, while a saved
table stays what it was.

## 2. Tools and storage

- **Checkpoint format: JSON** (standard library). Alternative: `numpy.savez` (`.npz`). I chose
  JSON because the generator states from `get_state()` and `bit_generator.state` are already plain
  dicts, the file can be read by a person, and Python writes floats with `repr`, which reads back
  to the same bits, so the table survives exactly. I add a SHA-256 of the content and a format
  version, so a cut or edited file is refused. The file is written to a temporary file first and
  then renamed, so `--out` equal to `--resume` is safe and an error never leaves half a file.
- **Command line library: `argparse`** (standard library). Alternative: `click`. `argparse` needs
  no extra dependency, has subcommands, and its `type=` functions let me reject out-of-range values
  with a short message and exit code 2.
- **Test tool: `pytest`.** Alternative: `unittest`. pytest gives `tmp_path` for checkpoint files,
  `parametrize` for many error cases and `monkeypatch` to count the days a resume plays.
- **Dependency pinning: `requirements.txt` with `==`** (numpy 2.2.6, pytest 8.3.5), which both
  install on Python 3.12. Alternative: `uv` with `uv.lock`. pip is already there with every Python,
  so a stranger needs no extra tool.
- **CI: GitHub Actions** (`.github/workflows/tests.yml`). Alternative: running tests only on my
  laptop. Actions runs the tests and a short train → resume → evaluate on Python 3.12 on every push,
  so the same version the program is checked with.

## 3. Failure behaviour

| Failure | What the program does | Which test covers it |
|---|---|---|
| checkpoint file does not exist | `error: checkpoint not found: …`, exit 1, `--out` not written | `test_missing_checkpoint` |
| checkpoint cut short, empty or not JSON | `error: checkpoint is damaged (not complete JSON)`, exit 1 | `test_damaged_checkpoint[truncate/empty/garbage]` |
| checkpoint edited by hand | checksum does not match → `error: checkpoint is damaged`, exit 1 | `test_damaged_checkpoint[edit]` |
| unknown format version | `error: checkpoint format version 99 is not supported`, exit 1 | `test_damaged_checkpoint[version]` |
| argument missing or out of range (`--fee -1`, `--days 0`, `--alpha 1.5`, `--half-life nan`, …) | argparse prints usage and the reason, exit 2 | `test_argument_out_of_range`, `test_missing_argument_and_too_few_seeds` |
| resume with a different fee, seed, alpha, half-life or epsilon | `error: --fee 200 does not match the checkpoint (100)`, exit 1 | `test_resume_mismatch` |
| `--out` in a folder that does not exist | `error: …` from the operating system, exit 1 | not tested separately |

All errors are caught in `cli.main`, which prints one line to standard error instead of a
traceback. The checks happen before training, and the file is written only at the very end.

**Not handled:** two programs training into the same checkpoint at the same time. The last one to
finish would overwrite the other's days without any warning. Handling it would need a lock file
next to the checkpoint (or a check that the file did not change since it was read) before writing.

## 4. AI-use declaration

I used Claude (Anthropic) in a chat for this lab. It explained the assignment to me in Russian and
wrote most of the code: `shoplearn/training.py`, `checkpoint.py` and `cli.py`, the tests in
`tests/`, the CI workflow, `requirements.txt`, `pyproject.toml` and first drafts of `README.md`
and this file. The three functions in `shoplearn/learners.py` are my functions from Lab 07. I
uploaded the files to my repository step by step, checked that the tests and the train → resume → evaluate
smoke run pass in GitHub Actions, and read the code so that I can explain how the checkpoint and
the resume work.
