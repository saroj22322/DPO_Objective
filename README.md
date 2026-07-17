# DPO Objective — Report

Implementation and toy experiment for the Direct Preference Optimization (DPO)
objective. Only `src/dpo_objective.py` was completed; everything else is the
provided harness. The original assignment brief is preserved in
`ASSIGNMENT_README.md` and `assignment.md`.

## What the DPO objective does

DPO trains a policy directly from preference pairs — a prompt with a *chosen*
(preferred) and a *rejected* response — without a separate reward model or RL
loop. For each pair it forms a **DPO logit**

```
z = beta * [ (logπθ(chosen) - logπθ(rejected)) - (logπref(chosen) - logπref(rejected)) ]
```

i.e. how much *more* the current policy `πθ` prefers the chosen response than the
frozen reference policy `πref` does. The loss is the binary-cross-entropy of
that logit being positive:

```
L_DPO = -log sigmoid(z)
```

so the loss shrinks as the policy prefers the chosen response more strongly
(beyond the reference), and grows when it still over-favours the rejected one.
The implementation computes `-log sigmoid(z)` with the numerically stable
identity `np.logaddexp(0, -z)`, supports scalar or array inputs, validates equal
shapes and `beta > 0`, and offers `reduction` of `"none" | "mean" | "sum"`.

## Commands

```bash
python -m venv .venv
source .venv/bin/activate           # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

pytest -q                                                                # run tests
python run_experiment.py --data data/toy_preferences.jsonl --beta 0.5    # toy run
```

## Test result

```
........                                                                 [100%]
8 passed in 1.94s
```

All 8 tests pass — logit values, `none/mean/sum` reductions, scalar inputs,
preference accuracy, and the three `ValueError` guards (bad `beta`, bad
`reduction`, mismatched shapes).

## Toy experiment output (`--beta 0.5`)

```
Loaded 12 preference pairs
beta: 0.5
mean DPO loss: 0.6371
preference accuracy from DPO logits: 0.583

Per-example diagnostics:
ex01: logit= 0.350, loss= 0.533, prompt=Explain why RLHF can be unstable.
ex02: logit= 0.250, loss= 0.576, prompt=What is Direct Preference Optimization?
ex03: logit=-0.050, loss= 0.718, prompt=Summarize the main advantage of pairwise preference training.
ex04: logit= 0.400, loss= 0.513, prompt=Why keep a reference policy in DPO?
ex05: logit= 0.300, loss= 0.554, prompt=What does beta control in DPO?
ex06: logit=-0.075, loss= 0.731, prompt=Define a chosen response in preference data.
ex07: logit= 0.300, loss= 0.554, prompt=Explain why scalar reward RL can be difficult for language models.
ex08: logit=-0.150, loss= 0.771, prompt=What is a rejected response?
ex09: logit= 0.350, loss= 0.533, prompt=Why might DPO be easier to implement than PPO-based RLHF?
ex10: logit=-0.125, loss= 0.758, prompt=What is the intuition behind the DPO objective?
ex11: logit=-0.250, loss= 0.826, prompt=What does a negative DPO margin suggest?
ex12: logit= 0.250, loss= 0.576, prompt=How does DPO use preference pairs?
```

## Interpretation of the logits and mean loss

* **Mean loss 0.6371** is just below `log 2 ≈ 0.693` (the loss at logit 0),
  meaning the policy is, on average, only *slightly* aligned with the
  preferences — sensible for an untrained toy policy. It is a diagnostic
  snapshot, not a training curve: no parameters are updated.
* **Preference accuracy 0.583** = 7 of 12 examples have a **positive** logit, i.e.
  the current policy already prefers the chosen response more than the reference
  does. The other 5 (ex03, ex06, ex08, ex10, ex11) have **negative** logits and
  therefore higher losses — these are the pairs that would receive the strongest
  gradient in real training.
* **Monotonic link between logit and loss:** the lowest loss (ex04, `loss=0.513`)
  is the highest logit (`+0.400`), and the highest loss (ex11, `loss=0.826`) is
  the most negative logit (`-0.250`), exactly as `-log sigmoid(z)` predicts.

### Required short answers

* **What does a positive DPO logit mean?** The current policy favours the chosen
  response over the rejected one *more than the reference policy does* — the
  objective is already satisfied for that pair (low loss, no strong update
  needed).
* **Why compare against a reference policy?** The reference anchors optimization
  so the policy improves *relative* preference without drifting far from the
  original model; it cancels how "easy" or "hard" a response already is under the
  base model, so only the *change* in preference is rewarded (the KL-style
  regularization that keeps DPO stable).
* **What does `beta` control?** It scales the preference margin — how strongly the
  loss reacts to policy-vs-reference differences. Large `beta` → sharper updates
  and tighter coupling to the reference; small `beta` → gentler, more permissive
  updates.
* **One low-loss vs. one high-loss example.** `ex04` (loss 0.513, logit +0.400):
  the policy raised the chosen "the reference anchors optimization…" answer and
  lowered the rejected one *more* than the reference did — already well-aligned.
  `ex11` (loss 0.826, logit −0.250): for "what does a negative DPO margin
  suggest", the policy still favours the rejected answer relative to the
  reference, so the objective is unsatisfied and this pair would drive the
  largest correction.

## Reference

Rafailov et al. (2023), *Direct Preference Optimization: Your Language Model is
Secretly a Reward Model*, arXiv:2305.18290. (Lecture 8, slide 44.)
