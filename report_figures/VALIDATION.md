# Validation record

Validated on December 9, 2026, against repository base commit `50c17352f5c98db5992196a48c112aadbc275c36` plus this documentation/figure change.

## Environment

- macOS arm64, Python 3.12.14; fresh virtual environment.
- Installed with `python -m pip install -e ".[rl,gui,dev,report]"`.
- PyTorch 2.15.0, NumPy 2.5.5, Matplotlib 3.11.2, Pygame 2.6.1, pytest 9.2.0.
- This is the validation environment, not a claim about the dependencies used for the original cluster experiments.

## Executed checks

| Check | Result |
| --- | --- |
| `python -m pytest -q` | 230 passed; 3 Pygame "no fast renderer available" warnings |
| `python rl/minimal_example.py` | Completed a game; observation size 1076, action size 112 |
| `python -m rl.critic_example` | Collected two episodes and ran critic updates; printed MSE 0.058455 → 0.025509 on that rollout |
| README one-iteration self-play command | Saved `ppo_1.pt` and `ppo_latest.pt` in the separate smoke directory |
| README two-game evaluation command | Loaded the new checkpoint and completed two games |
| README resume command | Printed iteration 2 and saved `ppo_2.pt` |
| Provided `best_9000/ppo_latest.pt` | Downloaded LFS object; size and SHA256 verified against the committed pointer; two-game evaluation completed |
| `python scripts/plot_report_figures.py` | Generated three PNGs and three PDFs; all three PNGs visually inspected |
| Figure source checks | 24 learning-curve points, 25 tournament cells and 8 action categories extracted from the recorded tables; action counts sum to 1008 |
| `bash -n scripts/train_ppo.sbatch scripts/eval_branches.sbatch` | Shell syntax checks passed |
| `git diff --check` | Passed |

Short train/evaluate runs verify the workflow only. Their outcomes are not added to the historical figures and are not performance claims. The critic example's MSE change is an in-sample implementation check, not a generalization result.

## Not executed / still missing

- Full 1000–9000-iteration training, new cluster submissions, and full checkpoint tournaments were not run.
- `git lfs pull` itself was not tested on this machine because the Git LFS executable is absent; the provided model was downloaded directly and checked against its LFS object identifier.
- The interactive manual demo was not recorded. The existing Pygame tests passed.
- Raw Run 1 evaluation CSVs, s1/s2 curve data, and Run 2/3 evaluation tables were not available in this checkout. The current figures therefore use only the explicitly labeled summaries.
- Evaluation seat bias, train/evaluation seed overlap and exact-resume limitations are documented, not fixed by this change.

The summary figures and captions can be used now; complete issue #34 only after the missing evaluations and curves have been supplied.
