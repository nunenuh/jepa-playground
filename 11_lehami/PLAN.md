# 11 · Physics inside the world model (LeHami): plan

Status: ⏳ planned, not started. When the experiment runs, this file is
replaced by the `README.md` the [standard](../EXPERIMENT_STANDARD.md) asks for.

The plan, pass/fail lines and stop rules live in the GitHub issues, so they
are written before any run:

- Epic: [exp: physics inside the world model (LeHami)](https://github.com/nunenuh/jepa-playground/issues/4)
  - [exp: reproduce LeHami vs LeWM on the actuated pendulum](https://github.com/nunenuh/jepa-playground/issues/1)
  - [exp: energy as a "physics is broken" alarm](https://github.com/nunenuh/jepa-playground/issues/2)
  - [exp: learned friction in a LeHami latent](https://github.com/nunenuh/jepa-playground/issues/3)
- Spin-off: [decision: LeHami at the bottom level of H-JEPA](https://github.com/nunenuh/jepa-game-agent/issues/1) (jepa-game-agent)

## The question in plain words

A world model imagines the future one step at a time. Over many steps it
**loses speed** (09: one latent has positions but no velocity) and its
imagined states **blur together**.
[LeHami](https://rominay.github.io/lehami-website/) (Yalovetzky, Balestriero,
LeCun, [arXiv 2610.15267](https://arxiv.org/abs/2610.15267),
[code](https://github.com/rominay/LeHami), Apache-2.0) fixes this with
physics: the latent is a position **q** plus a speed **p**, stepped by an
energy rule (a Hamiltonian, leapfrog) that can't shrink or merge states.

## How LeHami works (from the code, v2 commit f90a3b1, le-wm pinned at 8edfeb3)

- Only the predictor changes; encoder, action encoder and SIGReg are LeWM's.
- p is not learned: it is dq/dt from fixed least-squares stencils over the
  encoded frames (`derivative.py`), centered for targets, causal at the anchor.
- H = K(p/s) + V(q, u), two MLPs; one step = half kick on p, full drift on q,
  half kick on p (`ham_flow.py`).
- Loss: anchor at frame 3, 8 unrolled steps, MSE on q and on p, SIGReg on q
  (weight 0.25). `a0q` = LeHami, `b0s` = LeWM, `b3s` = LeWM with a 3-frame window.

## What the authors already did (so we don't redo it)

- "LeWM + SG": same encoder, stencil p, loss and rollout, with a free
  (transformer or MLP) predictor instead of the flow, on five environments,
  3 seeds. This answers "physics or just having the speed?".
- An Euler (non-symplectic) control on the conservative pendulum.
- Their abstract says LeWM with a 3-frame encoder is more accurate on four of
  five environments. The Jacobian log-volume of LeHami is ~0 by construction,
  a correctness check and not a result.

## What is new here

- Energy as a "physics is broken" alarm (issue 2).
- A learned friction term inside a LeHami latent (issue 3). Port-Hamiltonian
  networks are known; the claim is only "inside a LeWM-style JEPA latent".

Push-T is not planned until the friction experiment passes.

## Budget

| Part | Hardware | Rough time |
|---|---|---|
| Reproduction (smoke test, then 3 × 3) | laptop CPU / Colab T4–A100 | smoke < 30 min, then a few hours |
| Energy alarm | Colab (train `a0m`), laptop (eval) | a few hours + < 1 h |
| Friction | Colab | a few hours |
