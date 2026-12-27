# Paper presets

One preset for each training in the paper, named with the paper's terms. Select one with
`+experiment=paper/<name>`. Each preset carries the `run.name` of the run the paper reports,
the name its source comments cite. `runs.txt` lists every run with the exact command that
reproduces its configuration, seeds included.

Every run here except the point-cloud MAE trained with the loss scaled by 65536 before backward
(`optim.loss_scale`, dynamic: halved on a non-finite step, doubled after
`optim.loss_scale_growth_interval` finite steps). Without it the sparse convolutions'
half-precision backward rounds small gradients to zero. The root presets set it
(`grown_from_bottleneck`, `tokens_at_input`, `dino`, `supervised` and the four
`label_efficiency_*`), and every other preset inherits it. The point-cloud MAE has no sparse
convolution and trains without it.

`wcfm submit` resumes a run whose `run.name` already exists, so a preset submitted as written
continues the paper's own run, in its own directory. To train again, give a new `run.name` or a
different `WCFM_OUTPUT_BASE`. This matters most for the label-efficiency presets, which are
meant to be overridden: changing only the fraction keeps the preset's run name.

The presets inherit `mae_frontier`, `pid_supervised`, `dino_enconly`,
`polarmae_long_globalnorm` and the schema defaults. An edit to any of those changes the paper
presets too; compose `runs.txt` again after one (see the last section).

## What "reproduces" means here

Each line of `runs.txt` was composed and compared, key by key, with the run's saved
`<run>/config.yaml`, last on 2026-12-27. Every key matches, with these exceptions:
- `run.output_root` and `data.cache_dir`, which belong to the machine.
- Keys added after a run was made, whose defaults are the behaviour the run had:
  - `model.terms.pid.n_classes: 6`, for the pre-training runs made before the five-class head;
  - `optim.loss_scale: 1.0` and `optim.loss_scale_growth_interval: 2000`, for the point-cloud
    MAE.
- `run.name` of two runs, each trained under another name and adopted as the paper's run; the
  directory named in `runs.txt` links to it, and every other key matches:
  - `wcfm_mae_frontier_prenorm_lr60_c1_roundfix` is `wcfm_mae_frontier_prenorm_lr60_c1_dyn_c2_o0p3`;
  - `wcfm_mae_frontier_prenorm_lr60_c1_chg100_occw015_roundfix` is
    `wcfm_mae_frontier_prenorm_lr60_c1_dyn_c1_o0p15`.

The configuration does not pin the code. The code each run trained with is in its
`<run>/job/repo.tgz`.

Every `_roundfix` run seeds its initial weights with `run.seed` and writes
`checkpoints/init.pt`; `run.resume=<run>/checkpoints/init.pt` replays it from its first step,
with the same weights and RNG state. The point-cloud MAE drew its initial weights unseeded: a
rerun reproduces its configuration, but not its initial weights.

## Pre-training

The paper's two headline models are `position_agnostic` (grown-from-bottleneck: mask token at
`enc0` only, candidate tokens at `enc1` and `enc2`, fixed token norm) and
`tokens_at_input_occupancy_pixel_w030` (tokens-at-input with w_occ/w_charge = 0.3/2). The presets
named only after a strategy are not the headlines: `grown_from_bottleneck` also injects the mask
token at `enc2` and leaves the token norm free, and `tokens_at_input` has no occupancy term
(w_occ = 0). They are the base of the loss-ratio and masking-ratio scans.

| paper | preset | seeds |
|---|---|---|
| Grown-from-bottleneck headline (`tab:readout`, `fig:training_curves`, `fig:confusion`, `fig:readout`, `tab:others`; label-efficiency backbone) | `position_agnostic` | 42, 43, 44 |
| Tokens-at-input headline (the same tables and figures) | `tokens_at_input_occupancy_pixel_w030` | 42, 43, 44 |
| `tab:ratio`, grown column, r = 0.15 (w_charge = 2, w_occ = 0.3); `tab:maskratio`, grown, f_mask = 0.5 | `grown_from_bottleneck` | 42, 43, 44 |
| `tab:ratio`, grown, w_occ = 0, 0.03, 1 (r = 0, 0.015, 0.5) | `grown_from_bottleneck_occupancy_w{000,003,100}` | 42, 43 |
| `tab:ratio`, grown, r = 0.005, 0.05, 1.5, 0.15 at w_charge = 1, occupancy only | `grown_from_bottleneck` with `model.terms.occupancy.weight` or `model.terms.charge.weight` (see `runs.txt`) | 42 |
| `tab:ratio`, tokens-at-input, charge only; `tab:maskratio`, tokens-at-input, f_mask = 0.5 | `tokens_at_input` | 42, 43, 44 |
| `tab:ratio`, tokens-at-input, w_occ = 0.1 (r = 0.05) | `tokens_at_input_occupancy_pixel_w010` | 42, 43 |
| `tab:ratio`, tokens-at-input, w_occ = 3 (r = 1.5) | `tokens_at_input` with `model.terms.occupancy.weight=3.0` | 42, 43, 44 |
| `tab:ratio`, tokens-at-input, w_occ = 0.01, 0.03, 1 (r = 0.005, 0.015, 0.5) | `tokens_at_input` with `model.terms.occupancy.weight` (see `runs.txt`) | 42 |
| `tab:ratio`, tokens-at-input, occupancy only | `tokens_at_input_no_charge` | 42 |
| `tab:maskratio`, grown | `grown_from_bottleneck_mask_ratio_{015,025,035,075}` | 42 |
| `tab:maskratio`, tokens-at-input | `tokens_at_input_mask_ratio_{015,025,035,075}` | 42, 43, 44 (`035`, `075`: 42) |
| `tab:others`, DINO | `dino` | 42, 43, 44 |
| `tab:others`, point-cloud MAE | `polarmae` | 42, 43 |
| Supervised reference (`tab:labeleff`) | `supervised` | 42 |

Three presets train variants the paper does not report: `grown_from_bottleneck_no_quarter_token`,
`tokens_at_input_occupancy_block_w030` (occupancy per 2x2 block at `dec_half`), and
`grown_from_bottleneck` without its occupancy term (the `chargeonly` line of `runs.txt`).

A seed other than 42 adds `run.seed=<n>` and a run name with `_s<n>` before `_roundfix`, as
listed in `runs.txt`.

## Label efficiency (`tab:labeleff`)

There is one preset per arm. Each preset reproduces one run: the position-agnostic backbone,
seed 42, PID over the five classes. Every other run of the study uses the same preset with
overrides, listed line by line in `runs.txt`.

| arm | preset | the run it reproduces |
|---|---|---|
| from scratch | `label_efficiency_scratch` | `wcfm_pid_e2_scratch_p100_c5_roundfix` |
| frozen, head on `out+bottleneck_attn` | `label_efficiency_frozen` | `wcfm_pid_e2_frozencat_p100_prePA_c5_roundfix` |
| fine-tuned, stage 1: head on `out`, frozen backbone | `label_efficiency_head_first` | `wcfm_pid_e2_frozenlr3_p10_prePA_c5_roundfix` |
| fine-tuned, stage 2: every parameter | `label_efficiency_finetuned` | `wcfm_pid_e2_lpft_p100_prePA_c5_roundfix` |

Every run has the same budget of about 5.9e4 steps:

| fraction | `data.n_subset` | `optim.epochs` | `optim.warmup_epochs` | `run.save_every` | `_dense` runs add `run.save_at` |
|---|---|---|---|---|---|
| 1% | 1897 | 1000 | 100 | 200 | `[25,50,75,100,125,150,175]` |
| 10% | 18974 | 100 | 10 | 20 | `[2,4,6,8,10,12,14,16,18]` |
| 50% | 94870 | 20 | 2 | 4 | |
| 100% | -1 | 10 | 1 | 2 | |

The extra checkpoints of the `_dense` runs are for the validation pick at 1% and 10%
(scored on `conf/data/fdhd_smeared_200k_mixed_michelfix_val.yaml`; the picks are in
`compare/e2/roundfix/picks.json`).

Run names read `wcfm_pid_e2_<arm>_p<fraction>[<backbone>][_dense][_s<n>]_c5_roundfix`. The
backbone suffix names the `model.init_from` they load (`checkpoint_epoch50.pt` of each):

| suffix | backbone run |
|---|---|
| `_prePA`, `_prePA43`, `_prePA44` | `wcfm_mae_frontier_growenc2_tokennorm_c1_roundfix`, `_s43_roundfix`, `_s44_roundfix` (position-agnostic) |
| none | no backbone: the from-scratch arm |

The second stage, `label_efficiency_finetuned`, starts from a stage-1 checkpoint of the same
backbone (`model.init_from`, `model.init_heads=true`):
- at 1%, the 1% head: `wcfm_pid_e2_frozenlr3_p1<suffix>_c5_roundfix/checkpoints/checkpoint_epoch1000.pt`;
- at 10%, 50% and 100%, the 10% head: `wcfm_pid_e2_frozenlr3_p10<suffix>_c5_roundfix/checkpoints/checkpoint_epoch100.pt`.

A `_s<n>` in a run name is `run.seed=<n>`, the fine-tuning seed.

## Adding a run

Write the preset, add its line to `runs.txt`, and compose the line against the run's saved
`config.yaml` once the run exists. `tests/test_model_config.py` composes every file here.
