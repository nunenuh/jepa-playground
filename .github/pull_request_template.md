Closes #N "issue title"

## What changes

<!-- What the experiment adds or changes, and the result in one line (including a failure). -->

## Experiment standard (`EXPERIMENT_STANDARD.md`)

- [ ] Not an experiment (docs, tooling): label `chore`. Why:
- [ ] `NN_name/name.py` (jupytext) and generated `.ipynb` kept in sync, no outputs committed
- [ ] `assets/results.json` has the raw numbers; every figure uses them
- [ ] Each R-… from the issue has an outcome in the README (confirmed / refuted / inconclusive), including the ones that failed
- [ ] Changes to the plan after the run started are listed under *Deviations* in the issue
- [ ] Baseline or control is in the results table
- [ ] README "What it shows" lists what did not work
- [ ] Root README and ROADMAP updated

## Checks

- [ ] Trained on Colab (GPU), not the laptop; run link or log noted below
- [ ] Pinned versions, seeds and data hash are recorded; runs from a clean Colab
- [ ] No tokens, keys or private data in the diff

## Ran on

<!-- Hardware, seeds, run time, commit of any third-party repo (e.g. le-wm 8edfeb3). -->
