# Paper presets

One preset for each training in the paper, named with the paper's terms. Select one with
`+experiment=paper/<name>`. Each preset keeps its run's original `run.name`, the name the
paper's source comments cite. `runs.txt` lists every run with the exact command that reproduces
its configuration, seeds included.

`wcfm submit` resumes a run whose `run.name` already exists, so a preset submitted as written
continues the paper's own run, in its own directory. To train again, give a new `run.name` or a
different `WCFM_OUTPUT_BASE`. This matters most for the label-efficiency presets, which are
meant to be overridden: changing only the fraction keeps the preset's run name.

The presets inherit `mae_frontier`, `pid_supervised`, `dino_enconly`,
`polarmae_long_globalnorm` and the schema defaults. An edit to any of those changes the paper
presets too; compose `runs.txt` again after one (see the last section).

## What "reproduces" means here

Each line of `runs.txt` was composed and compared, key by key, with the run's saved
`<run>/config.yaml` on 2026-12-11. Every key matches, with these exceptions:
- `run.output_root` and `data.cache_dir`, which belong to the machine.
- Keys added after a run was made, whose defaults are the behaviour the run had:
  - `data.skip_shards: 0`, `data.epoch_split: 1`, `data.return_rich_truth: false`;
  - `model.backbone.zero_roles: []`, `model.backbone.token_norm: false`;
  - `model.init_heads: false`;
  - `model.terms.occupancy.grow_pre: 0`, `model.terms.occupancy.grow_enc2: false`;
  - `model.terms.charge.inject: true`;
  - `model.terms.pid.read: out`.
- `model.backbone.grn: false`, a key since removed; `false` is the behaviour without it.

The configuration does not pin the code. The code each run trained with is in its
`<run>/job/repo.tgz`.

Commit 05fae10 seeds the initial weights with `run.seed` and writes `checkpoints/init.pt`.
Only the runs listed below trained with it. For them, `run.resume=<run>/checkpoints/init.pt`
replays the run from its first step, with the same weights and RNG state:
- `wcfm_mae_dense_input_c1_chg000`;
- the `_preL2M` label-efficiency runs.

Every other run drew its initial weights unseeded. For those runs a rerun reproduces the
configuration, but not the initial weights.

## Pre-training

| paper | preset | seeds |
|---|---|---|
| Grown-from-bottleneck, headline | `grown_from_bottleneck` | 42, 43, 44 |
| Tokens-at-input, headline | `tokens_at_input` | 42, 43, 44 |
| Position-agnostic quarter-resolution tokens (`tab:why`) | `position_agnostic` | 42, 43, 44 |
| `tab:why`, w_occ = 0, 0.03, 1 | `grown_from_bottleneck_occupancy_w{000,003,100}` | 42 |
| `tab:why`, no occupancy term | `grown_from_bottleneck` with `'~model.terms.occupancy' 'model.backbone.inject_roles=[masked]'` (see `runs.txt`) | 42 |
| `tab:why`, no quarter-resolution token | `grown_from_bottleneck_no_quarter_token` | 42 |
| `sec:why`, the same with three copies (gradient measurement) | `grown_from_bottleneck_no_quarter_token_copies3` | 42 |
| `tab:occ_input`, per 2x2 block at `dec_half` | `tokens_at_input_occupancy_block_w{003,010,030}` | 42, 43, 44 (`w010`: 42) |
| `tab:occ_input`, per pixel at `dec_full` | `tokens_at_input_occupancy_pixel_w{010,030}` | 42 |
| `tab:occ_input`, no charge target | `tokens_at_input_no_charge` | 42 |
| `tab:maskratio` | `grown_from_bottleneck_mask_ratio_{015,025,035,075}` | 42 |
| `tab:maskratio`, comment | `tokens_at_input_mask_ratio_{015,025,035,075}` | 42, 43, 44 (`035`, `075`: 42) |
| `tab:ablations`, masked copies 3 | `grown_from_bottleneck_copies3` | 42 |
| `tab:ablations`, bottleneck depth | `grown_from_bottleneck_bottleneck_depth{1,4}` | 42 |
| `tab:ablations`, mask cell | `grown_from_bottleneck_cell{8x12,32x50}` | 42 |
| `tab:ablations`, channel width 0.5x | `grown_from_bottleneck_width05` | 42 |
| `tab:ablations`, 2M events | `grown_from_bottleneck_2M` | 42 |
| `tab:ablations`, comment | `tokens_at_input_{bottleneck_depth1,bottleneck_depth4,cell8x12,cell32x50,width05,width2,width2_lr30,2M}` | 42 |
| `sec:labeleff_ref`, domain control | `grown_from_bottleneck_michelfix`, `tokens_at_input_michelfix` | 42 |
| `sec:nce`, InfoNCE trained jointly | `tokens_at_input_infonce` | 42 |
| `tab:others`, DINO | `dino` | 42, 43, 44 |
| `tab:others`, PoLAr-MAE | `polarmae` | 42 |
| Supervised reference | `supervised` | 42 |

A seed other than 42 adds `run.seed=<n> run.name=<run.name>_s<n>`.

## Label efficiency (`tab:labeleff`, `sec:labeleff_e2`)

There is one preset per arm. Each preset reproduces one run: the grown-from-bottleneck backbone,
seed 42. Every other run of the study uses the same preset with overrides, listed line by line in
`runs.txt`.

| arm | preset | the run it reproduces |
|---|---|---|
| from scratch | `label_efficiency_scratch` | `wcfm_pid_e2_scratch_p100` |
| frozen, head on `out+bottleneck_attn` | `label_efficiency_frozen` | `wcfm_pid_e2_frozencat_p100_preL` |
| fine-tuned, stage 1: head on `out`, frozen backbone | `label_efficiency_head_first` | `wcfm_pid_e2_frozenlr3_p10_preL` |
| fine-tuned, stage 2: every parameter | `label_efficiency_finetuned` | `wcfm_pid_e2_lpft_p100_preL` |
| fine-tuned without training the head first | `label_efficiency_finetuned_no_head_first` | `wcfm_pid_e2_ft_p10_preL_dense` |

Every run has the same budget of about 5.9e4 steps:

| fraction | `data.n_subset` | `optim.epochs` | `optim.warmup_epochs` | `run.save_every` | `_dense` runs add `run.save_at` |
|---|---|---|---|---|---|
| 1% | 1897 | 1000 | 100 | 200 | `[25,50,75,100,125,150,175]` |
| 10% | 18974 | 100 | 10 | 20 | `[2,4,6,8,10,12,14,16,18]` |
| 50% | 94870 | 20 | 2 | 4 | |
| 100% | -1 | 10 | 1 | 2 | |

The extra checkpoints of the `_dense` runs are for the validation pick at 1% and 10%
(scored on `conf/data/fdhd_smeared_200k_mixed_michelfix_val.yaml`; the picks are in
`compare/e2/picks.json`).

Run-name suffixes and the backbone `model.init_from` they load (`checkpoint_epoch50.pt` of each):

| suffix | backbone run |
|---|---|
| `_preL`, `_preL43`, `_preL44` | `wcfm_mae_frontier_prenorm_lr60_c1`, `_s43`, `_s44` (grown-from-bottleneck) |
| `_preL2M` | `wcfm_mae_frontier_prenorm_lr60_c1_2M` |
| none, `_pre43`, `_pre44` | `wcfm_mae_dense_input_c1_occw000`, `_s43`, `_s44` (tokens-at-input) |
| `_pre2M` | `wcfm_mae_dense_input_c1_occw000_2M` |

The second stage, `label_efficiency_finetuned`, starts from a stage-1 checkpoint of the same
backbone (`model.init_from`, `model.init_heads=true`):
- at 1%, the 1% head: `wcfm_pid_e2_frozenlr3_p1<suffix>/checkpoints/checkpoint_epoch1000.pt`;
- at 10%, 50% and 100%, the 10% head: `wcfm_pid_e2_frozenlr3_p10<suffix>/checkpoints/checkpoint_epoch100.pt`.

A trailing `_s<n>` on a run name is `run.seed=<n>`, the fine-tuning seed.

## Adding a run

Write the preset, add its line to `runs.txt`, and compose the line against the run's saved
`config.yaml` once the run exists. `tests/test_model_config.py` composes every file here.
