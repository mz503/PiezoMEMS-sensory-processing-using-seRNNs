# Multimodal PiezoMEMS sensory processing using spatially embedded recurrent neural networks

Anonymous reproducibility archive for a double-blind conference submission. The primary study is in `phase10xx/`; the preceding phases are retained as exploratory research history, not additional independent evidence.

## Quick start

Use Python 3.13.5 (the packaging environment) or a compatible Python version, and install `requirements.txt` (CPU PyTorch is sufficient; CPU-only wheels can also be installed using the official PyTorch CPU package index). Package versions record the packaging environment, not an independently verified original training environment. Run commands from the repository root. The three numerical data ZIPs must remain in this directory; scripts discover them by filename pattern. No external data download is needed.

```bash
python -m pip install -r requirements.txt
python verify_results.py
python abstract_figures/build.py
python paper_figures/build.py
```

The verification script checks the saved main result tables and checkpoint counts. Plot builders regenerate the original composite layouts; later formatting variants are included as exported PNG/SVG files and as source scripts where available.

## Primary computational study

- `phase10/`: generalised communicability exponent/strength sweep, 500 regularised models plus 10 unregularised controls, 9,000 regularised evaluation rows, model checkpoints, conditional memory and noise controls. See its README for training details.
- `phase8/`: supporting single-mode versus five-mode comparison and earlier regularisation-strength study; the mode comparison uses checkpoints from `phase6/`.
- `abstract_figures/`: figure scripts, numerical frequency/phase data, and exported figures (including later layout variants).
- `paper_figures/`: full manuscript figure exports and builder.
- `pmut_project/`, `phase2/` through `phase9/`: earlier exploratory studies, scripts, checkpoints and saved outputs. These are retained for transparency. Some historical scripts append/resume existing results; use a separate copy if rerunning.

## Re-training the main study

In a disposable copy, remove `phase10/sweep_*.csv` and the corresponding regularised `.pt` checkpoints to force retraining. From the repository root:

```bash
for fold in 0 1; do
  for seed in 0 1 2 3 4; do
    python phase10/train_sweep.py "$fold" "$seed"
  done
done
python merge_sweeps.py
python phase10/analyse.py
python phase10/memory_controls.py
python phase10/conditional_test.py
python phase10/figures.py
```

The training script resumes completed configurations if their CSV entries exist. Baseline and probe scripts can overwrite output files. Numerical reproducibility across software/hardware versions is not guaranteed. No full retraining was performed during archive assembly. All included Python sources passed a syntax check, both main composite figure builders were smoke-tested successfully, and the main sweep was merged and checked against saved result counts.

## Data and anonymity

The datasets are derived from the original instrument exports, not synthetic replacements. Dataset 1 contains five broadband sweeps; Dataset 2 contains 40 targeted sweep files; Dataset 3 contains 50 fixed-frequency recordings. For Datasets 1/2, only frequency, X, Y, amplitude R and phase rows are retained; absolute timestamps, instrument identifiers, auxiliary fields, original headers and the workbook are omitted. For Dataset 3, the original numerical time/amplitude rows are preserved and acquisition metadata comments removed. Numerical values in all retained rows were checked against the source archives. This is a de-identified numerical copy, not the complete raw instrument export. No device photographs or AI-generated micrographs are included. Keep original raw acquisitions separately.

## Scope and limitations

The sequences are computationally assembled from separate experimental recordings from one PMUT. Synthetic noise, computational spatial distances and post-training pruning do not demonstrate simultaneous sensing, physical wiring savings or measured power reduction. The fractional exponent is not a universally superior model; global validation selection favours the conventional formulation. The underlying voltage-comparison task has a last-stimulus shortcut; conditional memory testing addresses it. Early exploratory results use differing configurations and should not be pooled with final results. See per-phase notes.

## Citation and review

Use an anonymous reference during double-blind review only if permitted by the conference. This archive does not itself anonymise a GitHub account, commit history or hosting URL. Review data-sharing permissions and remaining metadata before publishing.
