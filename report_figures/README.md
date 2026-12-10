# Report figures: available Run 1 evidence

Prepared by Jingying Gao from the team's recorded experiment summaries. These figures visualize existing measurements; they are not new training or evaluation runs.

## Reproduce

From the repository root, with Python 3.11+ and a virtual environment:

```bash
python -m pip install -e ".[report]"
python scripts/plot_report_figures.py
```

The script writes three PNGs and three vector PDFs here. Use the PDFs in Overleaf and the PNGs for previews. To keep exports elsewhere, pass `--output-dir /path/to/output`.

## Source and limits

The three CSVs in [data/](data/) are transcriptions of the **rounded tables** in [EXPERIMENTS.md](../EXPERIMENTS.md) at commit `50c17352f5c98db5992196a48c112aadbc275c36`. [provenance.json](data/provenance.json) records that source and its checksum. They are not the raw CSV outputs of `rl/learning_curve.py` or `rl/tournament.py`. No missing measurements were filled in, and no error bars or statistical significance claims are inferred from aggregate means.

- Learning curves include only the reported s0, s3 and s4 points. The last points occur at their actual iterations: 3850, 3400 and 3850 respectively. Intermediate connecting lines are visual guides, not additional measurements.
- The tournament uses sampled actions and the fixed learner seat. Its diagonal averages approximately 4.11 rather than the symmetric reference 4.5. This motivates a seat-balanced evaluation; it does not prove that every model receives the same benefit or that the ranking is unaffected.
- The action figure uses **10 greedy-policy games** at s0 iteration 1000. Its move/freeze share is approximately 96.1%, calculated from the rounded mean counts. It must not be mixed with the separate **83–91% sampled-policy range** reported elsewhere in the log.
- Move and freeze are the experiment's "padding" categories. Some actions in these categories can be useful; the chart is not a count of provably useless actions.
- Evaluation seeds are not recorded alongside these historical tables. Do not label them held-out without checking the original logs. The current evaluation scripts' default seed ranges can overlap training.

## Figures and copy-ready captions

### 1. Learning curves

![Reported learning curves](run1_learning_curves.png)

**Caption:** Reported Run 1 mean placements for seeds s0, s3 and s4 against seven copies of the s0 iteration-1000 checkpoint, using sampled actions and 200 games per checkpoint. Lower placement is better. Points are taken from the rounded experiment log; s1 and s2 are unavailable. The curves show improvement against this particular reference, whose limited strength reduces its ability to distinguish later policies.

### 2. Tournament heatmap

![Tournament heatmap](run1_tournament_heatmap.png)

**Caption:** Run 1 tournament at iteration 5000. Each cell is the row checkpoint's mean placement against seven copies of the column checkpoint over 100 games, with all policies sampling actions. Orange outlines identify self-matches. Values are rounded summaries from the experiment log. The self-match scores suggest a possible seat effect, so differences should be interpreted descriptively until a seat-balanced evaluation is available.

### 3. Action distribution

![Action distribution](run1_action_share.png)

**Caption:** Action distribution of the s0 iteration-1000 agent over 10 games using greedy action selection. Board moves and freeze toggles account for approximately 96.1% of the rounded mean action counts. This motivates the action-penalty experiment but does not establish that every move or freeze decision is unnecessary. These results use a different action-selection mode from the sampled-policy learning curves and tournament.

## Example Overleaf insertion

Upload the selected PDF into your Overleaf project. If your template does not already load it, add `\usepackage{graphicx}` to the preamble.

```latex
\begin{figure}[ht]
  \centering
  \includegraphics[width=0.85\linewidth]{run1_tournament_heatmap.pdf}
  \caption{Run 1 tournament at iteration 5000: mean placement of each row policy
  against seven copies of each column policy, over 100 sampled-action games.
  Lower is better. Orange outlines show self-matches; possible seat bias remains.}
  \label{fig:run1-tournament}
\end{figure}
```

For a short executive summary, choose one or two figures rather than inserting all three. Preserve captions describing the evaluation mode and limitations.

## Still required for issue #34

- [x] Visualize the available Run 1 learning summaries (s0, s3, s4).
- [x] Visualize the recorded Run 1 tournament matrix.
- [x] Visualize the recorded greedy action distribution.
- [ ] Obtain original evaluation CSVs and missing s1/s2 learning curves (#31).
- [ ] Plot sampled padding share over training from the per-checkpoint CSVs.
- [ ] Obtain Run 2 evaluation outputs and plot the variant comparison (#29).

The repository includes a `best_9000` model, but the experiment log still has no Run 2 result table. A checkpoint filename is not a substitute for evaluation data. This figure set does not complete the missing-data portions of #34.
