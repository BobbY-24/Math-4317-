# Between the Tests

**Lipschitz Guarantees, Adversarial Gaps, and Empirical Behavior Along Linear Slices of GPT-2**

Bob Yan and Gabriel Cruz · MATH 4317 Analysis I final project · Fall 2026

What can a model do between the points where we test it? This project studies that question along straight-line interpolations between GPT-2 small residual-stream activations. The paper derives bounds on how far a logit margin can deviate between tests and how far a passing decision can travel before it can flip. The experiments evaluate those bounds on 306 slices across six layers and three path families.

[Read the paper](paper/between_the_tests_paper.pdf) · [Open the experiment notebook](notebooks/between_the_tests_gpt2_experiments_v2.ipynb) · [Browse the results](data/) · [Browse the figures](assets/figures/)

![Representative GPT-2 logit-margin slices](assets/figures/fig_e1_representative_slices.png)

## Experiments and outputs

| Experiment | What it measures | Data |
| --- | --- | --- |
| E1 | Logit margins, slopes, and curvature on a 1,025-point grid | [Path summaries](data/e1_summary.csv), [slice arrays](data/e1_slices.npz) |
| E2 | Hidden decision flips, slope underestimation, and chord-deviation bounds on coarser grids | [Grid summaries](data/e2_summary.csv) |
| E3 | Tightness of margin-based certificates at the first decision flip | [Flipping-path summaries](data/e3_summary.csv) |
| E4 | Model calls for adaptive, uniform, and dyadic testing | [Passing paths](data/e4_summary.csv), [passing prefixes](data/e4_prefix_summary.csv) |

The [full-run summary](data/experiment_summary.txt) and [postprocessing summary](data/postprocess_summary.txt) record the run and its follow-up diagnostics. The latter applies a floating-point tolerance to the E2 chord-bound checks and reports E4 results on near-flip passing prefixes.

The NPZ archive contains `t_grid` and the row-aligned arrays `F`, `DF`, and `D2F` for the logit margin and its first two derivatives. The plotted figures are available as PNG and PDF. The experiments estimate derivative maxima from a finite grid. The paper's analytical guarantees require derivative bounds that hold throughout the interval.

## Reproduce the experiments

1. Open the [notebook](notebooks/between_the_tests_gpt2_experiments_v2.ipynb) in Google Colab and select a GPU runtime. The saved full run used a Tesla T4.
2. Run the setup cells and review `CONFIG`. Use `MODE = "smoke_test"` for an 18-path check or `MODE = "full"` for the 306-path run. Set `MOUNT_GOOGLE_DRIVE = False` to write outputs to the current working directory.
3. Run all cells in order, including the postprocessing cells at the end. The notebook writes tables and figures to `between_the_tests_outputs/<mode>/`. When Drive mounting is enabled, this directory is created under My Drive.

For local use, create a Python environment, install the dependencies below, and open the notebook in JupyterLab. The first run downloads the GPT-2 small weights and tokenizer from Hugging Face. A CUDA GPU is recommended for the full run.

```bash
python -m pip install -r requirements.txt
jupyter lab notebooks/between_the_tests_gpt2_experiments_v2.ipynb
```
