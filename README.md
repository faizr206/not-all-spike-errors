# Not All Spike Errors Are Equal in Feedforward Spiking Neural Networks

Code for a study of how trained spiking neural networks (SNNs) respond when the spikes
passed between hidden layers are lost, added or moved. Spike-train distances count a lost
spike and an extra spike as errors of the same size. These experiments test whether the
networks agree, holding the number of edited spikes fixed.

All faults are simulated at the level of spike transmission. No physical chip was measured.

**Paper:** [pdf/paper.pdf](pdf/paper.pdf) · **Poster:** [pdf/poster.pdf](pdf/poster.pdf)

## Main findings

Across 14 feedforward model families on eight datasets, editing half of each hidden
layer's spike count (median relative accuracy; 1 is clean, 0 is chance):

| Edit | Relative accuracy |
|---|---|
| Uniform deletion | 0.91 |
| Rate-proportional insertion | 0.91 |
| Rate-proportional move | 0.70 |
| Count-matched deletion | 0.58 |
| Uniform insertion | 0.46 |
| Uniform move (swap) | 0.10 |

- **Where edits land matters more than how many there are.** Random loss scales every
  neuron's rate by about the same factor, which a linear readout largely ignores. Uniform
  insertion and moves rotate the population rate vector.
- **A cosine predicts the damage.** The centered cosine between clean and edited rates
  follows a probit curve and predicts relative accuracy across 1,170 conditions from 78
  models (r = 0.90). A fit to small edits predicts larger ones (r = 0.85). The threshold
  depends on the dataset.
- **Depth makes the asymmetry grow.** For uniform insertion, passing only the expected
  spike changes through the network, with no random placement, reproduces the depth effect.
- **Boundaries.** The asymmetry disappears in recurrent networks, where the cosine still
  ranks the damage. Event-camera CNNs lose accuracy to deletion because their batch
  normalization keeps fixed statistics at test time; re-estimating them, or training
  without batch normalization, brings the asymmetry back.
- **Proportional moves are not always enough.** The recovery is small in four of the 14
  families.

## The edits

Edits act on the output spike train of every hidden layer, before the next layer or the
readout receives it. Input spikes are not edited. For a train with `N` spikes on a sample,
a budget `p` fixes the number of edits at `K = round(p * N)`.

| Operation | Name in code | Definition |
|---|---|---|
| Uniform deletion | `deletion` | remove `K` spikes chosen uniformly |
| Uniform insertion | `insertion` | add `K` spikes in uniformly chosen empty bins |
| Swap | `swap_uniform` | delete `K`, re-insert `K` in uniformly chosen empty bins |
| Rate-proportional insertion | `ins_proportional` | add `K`, weighting empty bins by the neuron's spike count |
| Count-matched deletion | `del_countmatched` | remove the same number of spikes from every neuron |
| Rate-proportional move | `swap_proportional` | delete and re-insert `K`, both in proportion to rate |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
```

Run the commands below from the repository root. The `*.sbatch` and `submit_*.sh` files in
`scripts/` are Slurm wrappers written for our cluster; adjust partitions and paths.

### Data

Datasets are not included. Configs expect them under `data/` in the repository root
(for example `data/SHD`, `data/SSC`, `data/DVSGesture`); change `dataset.root` in a config
to point elsewhere.

| Dataset | Preparation |
|---|---|
| SHD, SSC | place the HDF5 files under the config's `dataset.root` (e.g. `data/SHD/shd_train.h5`) |
| UCI HAR, MIT-BIH, hydraulic, gas drift | `scripts/prepare_temporal_datasets.py` (raw path set at the top of the script) |
| DVS Gesture | SpikingJelly frames; see `scripts/prepare_dvsgesture.sbatch` |
| DVS-Lip | `scripts/prepare_dvslip.py --raw <events> --out <frames>` |
| rot-MNIST OddCount | `scripts/generate_rot_task_data.py` (needs the external rotation-benchmark source) |
| CIFAR10-DVS | `scripts/download_datasets.py --dataset cifar10_dvs` |

## Running the study

There is one config per model, named `config/<dataset>_matched_<neuron>[_mlp][_w<W>_d<D>].yaml`.

**1. Train a model.** Artifacts go to `results/<experiment>/`.

```bash
python -m src.run_experiment --config config/shd_matched_lif_mlp.yaml
```

**2. Apply the edits to one model.**

```bash
python scripts/analyze_edit_asymmetry.py \
  --config config/shd_matched_lif_mlp.yaml \
  --checkpoint results/shd_matched_lif_mlp/checkpoint_best.pt \
  --output-dir results/shd_matched_lif_mlp/asymmetry_analysis
```

**3. Sweep all models and aggregate.** The sweep picks up every experiment that has a
`spike_edit_per_timestep_analysis/` folder, written by `scripts/run_spike_edit_analysis.py`
(see `scripts/run_dvslip_train_spike_edit.sbatch` for the full sequence).

```bash
python scripts/run_asymmetry_sweep.py
```

**4. Fit the cosine-to-accuracy law and compare simpler predictors.**

```bash
python scripts/fit_cosine_accuracy_law.py
python scripts/fit_cosine_baselines.py
```

## Analyses behind the paper

| Question | Script | Output in `results/` |
|---|---|---|
| Five edits across all models | `run_asymmetry_sweep.py` | `asymmetry_sweep_summary/` |
| Cosine law | `fit_cosine_accuracy_law.py`, `derive_cosine_accuracy_law.py` | `cosine_accuracy_law*/` |
| Simpler predictors | `fit_cosine_baselines.py` | `cosine_law_baselines/` |
| Why insertion and moves rotate the code | `analyze_insertion_mechanism.py` | `insertion_mechanism/` |
| Why proportional insertion trails deletion | `analyze_proportional_insertion.py` | `proportional_insertion/` |
| Rate-proportional move | `run_proportional_move_sweep.py` | `proportional_move_sweep/` |
| Edit equations and depth | `analyze_edit_equation.py` | `edit_equation/` |
| Seed replicates and recurrent networks | `submit_hardening.sh`, `summarize_hardening.py` | `hardening_summary/` |

### Figures

Figure scripts read from `results/` and write to `report/image/`, the paper's directory,
which is not part of this repository.

| Script | Figures |
|---|---|
| `make_fig1_mpl.py` | teaser (Fig. 1) |
| `make_poster_figures.py` | edit operations, geometry, dose response, depth, all datasets |
| `make_mechanism_depth_figures.py` | floor mechanism, edit equations against depth |
| `make_hardening_figures.py` | recurrent networks |
| `fit_cosine_accuracy_law.py` | four-panel cosine law (copy of `cosine_accuracy_law.pdf`) |

## Repository layout

| Path | Contents |
|---|---|
| `src/` | neurons (LIF, QIF, RF, BRF), models, data loaders, training, spike perturbations |
| `config/` | one YAML file per experiment |
| `scripts/` | analyses, job files, aggregation and figure scripts |
| `tests/` | `python -m pytest tests/` |
| `docs/experiments.md` | other experiments and configuration switches |
| `pdf/` | paper and poster |

Trained checkpoints, result directories (about 8 GB) and datasets are not in the
repository. Multi-seed runs use seeds 42, 43 and 44.

## Other experiments

The repository also contains spike-order shuffle, temporal-perturbation, spike-retiming
and geometric-loss experiments. They are described, with the configuration switches, in
[docs/experiments.md](docs/experiments.md).

## Citation

```bibtex
@misc{ramadhan2026spikeerrors,
  title  = {Not All Spike Errors Are Equal in Feedforward Spiking Neural Networks},
  author = {Ramadhan, Faiz Rizki and AlQuabeh, Hilal},
  year   = {2026},
  note   = {Mohamed bin Zayed University of Artificial Intelligence}
}
```

## License

MIT. See [LICENSE](LICENSE).
