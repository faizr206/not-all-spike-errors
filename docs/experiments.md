# Other experiments and options

Spike-shuffle, temporal-perturbation, retiming and geometric-loss experiments, plus
configuration switches. For the spike-edit study see the [README](../README.md).

This project compares LIF, quadratic integrate-and-fire (QIF), and
resonate-and-fire SNNs under the
spike-order shuffle perturbation described in the RGA paper. The shuffle
preserves each neuron's total spike count over time and removes temporal order.

Use the existing SNN environment:

```bash
python -m src.run_experiment --config config/cifar10_lif.yaml
python -m src.run_experiment --config config/cifar10_rf.yaml
python -m src.run_experiment --config config/cifar10_brf.yaml
python -m src.run_experiment --config config/cifar10_qif.yaml
python -m src.run_experiment --config config/cifar10dvs_lif.yaml
python -m src.run_experiment --config config/cifar10dvs_rf.yaml
python -m src.run_experiment --config config/cifar10dvs_brf.yaml
python -m src.run_experiment --config config/cifar10dvs_qif.yaml
python -m src.run_experiment --config config/shd_lif.yaml
python -m src.run_experiment --config config/shd_rf.yaml
python -m src.run_experiment --config config/shd_brf.yaml
python -m src.run_experiment --config config/shd_brf_rsnn.yaml
python -m src.run_experiment --config config/shd_qif_mlp.yaml
python -m src.run_experiment --config config/shd_qif_rsnn.yaml
python -m src.run_experiment --config config/shd_brf_original_style.yaml
```

For a quick check:

```bash
python -m src.run_experiment --config config/smoke.yaml
python -m src.run_experiment --config config/shd_smoke.yaml
```

Download datasets directly:

```bash
python scripts/download_datasets.py --dataset all
```

CIFAR-10 uses `torchvision.datasets.CIFAR10(download=True)`. CIFAR10-DVS uses
SpikingJelly's `CIFAR10DVS.resource_url_md5()` Figshare URLs, MD5 verification,
and cache initialization.

After multiple experiment runs, aggregate results:

```bash
python scripts/make_comparison_report.py --results-root results
```

Run the SHD geometric-loss sweep with:

```bash
bash scripts/submit_shd_mlp_geometric_parallel.sh
```

Pass `l4`, `l5`, or `gpu` to submit only one shard, for example
`bash scripts/submit_shd_mlp_geometric_parallel.sh gpu`.

The array runs QIF, LIF, RF, and BRF MLPs at final-to-first loss-weight ratios
`1` (flat), `1.5`, `2`, `3`, and `10`, using seeds `42`, `43`, and `44` for
each setting (60 runs total). The submission is split across `ws-l4-013`,
`ws-l5-011`, and one node from the `gpu` partition, with one active experiment
on each resource. The workstation jobs request 23 hours 55 minutes, while the
GPU-partition job uses that partition's QoS-compatible default time limit. Each
seed writes to a distinct result directory. Existing checkpoints are reused.
After training, each task evaluates uniform and Gaussian jitter, deletion,
insertion, time scaling, signed global shifts, local window shuffles, and the
original full shuffle. Interrupted evaluations resume from the individual JSON
files in `temporal_perturbations/conditions/`. Spike deletion and insertion use
matched event-relative budgets: each changes exactly
`round(p * existing_spike_count)` events per sample and hidden layer. Every
condition reports mean spike rates before and after perturbation.

When all three shards are submitted together, the submission helper also
creates an `afterok` dependency job. Once every array task succeeds, that job
automatically rebuilds the consolidated results in
`results/geometric_perturbation_summary/`.

After the sweep completes, aggregate its clean and shuffled accuracies across
seeds with:

```bash
python scripts/summarize_geometric_sweep.py --strict
```

This writes `results/geometric_ratio_summary.csv` and
`results/geometric_ratio_accuracy.png`.

Each experiment writes artifacts to `results/<experiment_name>/`:

- `metrics.csv`
- `shuffle_summary.csv`
- `shuffle_summary.json`
- `per_class_accuracy.csv`
- `report.md`
- `training_curves.png`
- `clean_vs_shuffled_accuracy.png`
- `per_class_accuracy.png`
- `layer_firing_rates.png`
- `example_spike_shuffle.png`
- `voltage_shuffle_activity_*.png`
- `temporal_perturbations/temporal_perturbations.csv`
- `temporal_perturbations/temporal_perturbations.json`
- `temporal_perturbations/temporal_perturbations.png`
- `temporal_perturbations/temporal_perturbations.md`

Model blocks expose two architecture switches:

```yaml
model:
  use_batchnorm: true
  bias: false
```

`use_batchnorm: false` removes BatchNorm from Conv/Linear-to-neuron blocks.
`bias: true` enables bias in those Conv/Linear layers. Changing either switch
changes checkpoint shapes/keys, so train a new experiment instead of loading an
old checkpoint trained with different values.

Frame datasets (DVS Gesture, CIFAR10-DVS) expose one dataset switch for MLP
models:

```yaml
dataset:
  flatten: true
```

`flatten: true` reshapes each frame `[T, C, H, W]` into a `[T, C*H*W]` feature
vector so the temporal-MLP (`model.architecture: mlp`) can consume frame data;
set `model.input_features` to `C*H*W` accordingly (e.g. 4608 for DVS Gesture at
`img_size: 48`). See `config/dvsgesture_matched_lif_mlp.yaml`.

Voltage activity plots are generated by default:

```yaml
eval:
  voltage_activity:
    enabled: true
    samples: 4
    neurons: 6
    layers: all
```

These plots show membrane voltage, input current, output spikes, and the
post-shuffle spike stream for selected neurons in each spiking layer.

Retiming attacks can additionally record neuron state at shifted-spike arrival
times:

```bash
python scripts/run_spike_retiming_attack.py \
  --config config/cifar10dvs_lif.yaml \
  --record-activity \
  --activity-layers all
```

Activity artifacts are written below `retiming_activity/<attack-stem>/`. RF and
BRF runs record the native real/imaginary membrane state, amplitude, and phase.
Because LIF and QIF have no complex oscillator state, their analyses report
membrane amplitude and threshold-relative voltage instead of phase. Aggregate plots
compare successful and failed attacks; compressed trace data and detailed plots
are retained for selected neurons from successful attacks.

SHD also supports recurrent SNN layers:

```yaml
model:
  architecture: rsnn
  recurrent_bias: false
  hidden_layers: [512, 512]
```

Each RSNN layer adds a recurrent projection from the previous timestep's output
spikes into the next timestep's neuron current. The shuffle perturbation is
still applied after each recurrent spiking layer.

QIF neurons use an Euler-discretized membrane equation:

```text
tau * dv/dt = (v - rest) * (v - critical) + input_scale * input
```

The `qif_rest`, `qif_critical`, `qif_tau`, `qif_dt`, `qif_input_scale`, and
`qif_reset_voltage` fields control the dynamics. Both feedforward and recurrent
layers support `type: qif`.

`config/shd_brf_original_style.yaml` is the closest BRF-SHD reproduction setup:
one 128-neuron RSNN layer, no BatchNorm, per-neuron BRF uniform initialization,
LI output readout, all-timestep classification loss, validation split,
validation-loss checkpointing, Adam at `0.075`, and linear LR decay.
