"""The typed schema for the `model` axis, contributed through the `wcfm.config_schemas` entry
point so that no framework module ever names `wcfm.model`.

Torch-free by construction. `wcfm.config.store.register_plugins` calls `register` in the
config-only environment too, which is where `wcfm env-check` runs, so this module imports
dataclasses and the ConfigStore and nothing else.

A default is written in exactly one place, and that place is here. The files under
`conf/model/` carry only the values that differ from these defaults, which keeps a yaml from
becoming a second copy of a number. Each class's constructor also has defaults, so a test can
build one without a config, and `tests/test_model_config.py` asserts the two agree: a constructor
default that drifts from the schema default is invisible until a run reads one and a test reads
the other.

Each option is registered as the schema of its own group entry, never as a union, because
OmegaConf cannot represent a Union of dataclasses. A yaml selects its schema with a same-group
default (`defaults: [base_dino]`), the way `conf/metrics/full.yaml` selects `minimal`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from omegaconf import MISSING

# ------------------------------------------------------------------------------- backbone


@dataclass
class MinkUNetConfig:
    """`wcfm.model.backbones.MinkUNetAttention`: one class, and the flags that vary it."""

    _target_: str = "wcfm.model.backbones.MinkUNetAttention"
    in_ch: int = 1
    # (stem, encoder stage 1, encoder stage 2, decoder), the four channel widths that were
    # literals at minkunet_attention.py:53-80.
    widths: list[int] = field(default_factory=lambda: [32, 32, 64, 64])
    out_dim: int = 64
    attention: bool = True
    spatial_encoding: bool = True
    flash_attention: bool = True
    encoding_dim: int = 32
    encoding_range: float = 125.0
    attn_ch: int = 128
    heads: int = 4
    # Which roles this backbone holds a mask token for, at every skip it injects into. Empty
    # means the backbone cannot inject and can only run the plain dino objective. The list is
    # what makes injection a declared capability rather than an `inspect.signature` sniff.
    inject_roles: list[str] = field(default_factory=lambda: ["masked"])
    # What follows the bottleneck: `unet` (the decoder with skips), `plain` (the decoder without
    # the skip features) or `none` (no decoder: each pixel takes its parents' features at the
    # `upcast` taps). The class docstring has the details.
    decoder: str = "unet"
    upcast: list[str] = field(default_factory=lambda: ["bottleneck_attn"])
    # Where mask tokens enter: `skips` (only the decoder reads them) or `input` (after `conv0`,
    # through the whole encoder). Any decoder but `unet` needs `input`.
    inject_at: str = "skips"
    # Bottleneck blocks stacked in sequence.
    bottleneck_depth: int = 1
    # A third strided stage before the bottleneck (stride 8); a decoder gains the stage back.
    stage3: bool = False
    # Layer-normalise q and k in the bottleneck attention. Off here and in the constructor, so a
    # checkpoint whose stored config predates the field rebuilds without the norms, as it was
    # trained; `conf/model/backbone/attn_mae.yaml` turns it on for every new run.
    qk_norm: bool = False
    # An injection site at `enc2` (stride 4), with a token per role; needs `stage3`.
    inject_enc2: bool = False
    # The bottleneck as a pre-norm transformer stack with one projection on each side, so the
    # encoder's gradient does not pass through two projections per block. Off rebuilds the
    # stream-norm blocks every existing checkpoint holds.
    bottleneck_prenorm: bool = False
    # Hold every injection token at norm √width and learn only its direction. Off, a token's norm
    # is free; a token that marks most rows of a stage can then grow far past the real rows'
    # scale (see `MinkUNetAttention`).
    token_norm: bool = False
    # Roles, among `inject_roles`, whose rows enter as a fixed zero vector: no parameter, so
    # what those rows carry comes only from the convolutions around them.
    zero_roles: list[str] = field(default_factory=list)


@dataclass
class PolarMAEConfig:
    """`wcfm.model.backbones.PolarMAEBackbone`. `center`, `scale` and `group_radius_px`
    describe the `(channel, tick)` canvas; `overlap_factor` sets group coverage; `norm`
    selects the normalisation, `layer` per token or `global` over the batch as the published
    PoLAr-MAE checkpoints do."""

    _target_: str = "wcfm.model.backbones.PolarMAEBackbone"
    center: list[float] = field(default_factory=lambda: [480.0, 563.0, 0.0])
    scale: float = 1.0 / 600.0
    group_radius_px: float = 5.0
    num_init_groups: int = 256
    context_length: int = 512
    group_max_points: int = 32
    group_upscale_points: int = 256
    overlap_factor: float = 0.5
    reduction_method: str = "fps"
    embed_dim: int = 384
    depth: int = 12
    num_heads: int = 6
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    attn_drop: float = 0.05
    drop_path: float = 0.25
    decoder_depth: int = 4
    norm: str = "layer"
    upsample_k: int = 5


# --------------------------------------------------------------------------------- augment


@dataclass
class PixelMaskerConfig:
    _target_: str = "wcfm.model.augment.PixelMasker"
    ratio: float = 0.5


@dataclass
class BlockMaskerConfig:
    _target_: str = "wcfm.model.augment.BlockMasker"
    ratio: float = 0.5
    win_ch: int = 5
    win_tick: int = 5


@dataclass
class RegionMaskerConfig:
    """The grid is defined on the canvas, so `image_w` and `image_h` are interpolated from
    `data` in the yaml rather than defaulted here."""

    _target_: str = "wcfm.model.augment.RegionMasker"
    image_w: int = MISSING
    image_h: int = MISSING
    cell_w: int = 70
    cell_h: int = 100
    flavor: str = "wipe"
    wipe_max: float = 0.75
    r1: float = 0.5
    r2: float = 0.75
    build_candidates: bool = False
    cand_stride: int = 2
    neg_per_pos: float | None = None
    max_neg: int | None = None


@dataclass
class CropperConfig:
    _target_: str = "wcfm.model.augment.Cropper"
    image_w: int = MISSING
    image_h: int = MISSING
    n_global: int = 2
    n_local: int = 4
    global_scale: list[float] = field(default_factory=lambda: [0.4, 1.0])
    local_scale: list[float] = field(default_factory=lambda: [0.05, 0.2])
    aspect_ratio: list[float] = field(default_factory=lambda: [0.75, 1.333])
    blur_sigma_px: float = 10.0
    heatmap_power: float = 1.0
    min_active_pixels: int = 10
    max_attempts: int = 50


@dataclass
class AugmentConfig:
    """Crops, then a mask per student view. Either half may be absent."""

    _target_: str = "wcfm.model.augment.Augment"
    cropper: Any = None
    masker: Any = None
    # Independently masked copies of the whole image per step; needs a masker and no cropper.
    copies: int = 1


@dataclass
class LogTransformConfig:
    """The charge normalisation is a stage of `training_step`, so it is model config, but its
    constants describe a production, so they interpolate from `data`."""

    _target_: str = "wcfm.model.augment.FeatureLogTransform"
    min_val: float = MISSING
    max_val: float = MISSING
    enabled: bool = True


# --------------------------------------------------------------------------------- teacher


@dataclass
class EmaTeacherConfig:
    _target_: str = "wcfm.model.modules.EmaTeacher"
    momentum_start: float = 0.996
    momentum_end: float = 1.0


@dataclass
class NoTeacherConfig:
    _target_: str = "wcfm.model.modules.NoTeacher"


# ----------------------------------------------------------------------------------- terms


@dataclass
class ProjHeadConfig:
    hidden_dim: int = 256
    output_dim: int = 128
    n_layers: int = 2


@dataclass
class PenaltyConfig:
    enabled: bool = False
    weight: float = 1.0


@dataclass
class VarPenaltyConfig(PenaltyConfig):
    gamma: float = 1.0


@dataclass
class DinoTermConfig:
    """`hybrid` is this term with `score_injected: true`, not a third objective."""

    _target_: str = "wcfm.model.terms.DinoTerm"
    weight: float = 1.0
    score_injected: bool = False
    # `null` removes the head; the loss then L2-normalises the backbone features itself.
    proj_head: ProjHeadConfig | None = field(default_factory=ProjHeadConfig)
    center_momentum: float = 0.9
    use_centering: bool = True
    # > 0: that many Sinkhorn-Knopp iterations replace the teacher softmax and centring, which
    # must then be off (`use_centering: false`).
    sinkhorn_iters: int = 0
    teacher_temp: float = 0.07
    # Set both or neither: the teacher temperature rises linearly from `teacher_temp_start` to
    # `teacher_temp` over the first `teacher_temp_warmup` fraction of the run's steps.
    teacher_temp_start: float | None = None
    teacher_temp_warmup: float = 0.0
    student_temp: float = 0.1
    cov_penalty: PenaltyConfig = field(default_factory=PenaltyConfig)
    var_penalty: VarPenaltyConfig = field(default_factory=VarPenaltyConfig)


@dataclass
class ChargeTermConfig:
    _target_: str = "wcfm.model.terms.ChargeTerm"
    weight: float = 0.1
    # Taps the `masked` token is injected at; empty means every stride-1 injection site.
    inject_taps: list[str] = field(default_factory=list)
    # False: place no token and read the rows a dense occupancy grid provides; needs
    # `backbone.inject_at: input`, where injecting at the removed pixels is refused.
    inject: bool = True


@dataclass
class DistillTermConfig:
    """`checkpoint` is a `wcfm` checkpoint written by an earlier run; the architecture, the
    feature width and the charge convention all come out of that file, so none of them is
    repeated here. `source` picks the branch: the checkpoing might have both student/teacher
    weights; default to 'student' which is always there."""

    _target_: str = "wcfm.model.terms.DistillTerm"
    weight: float = 1.0
    checkpoint: str = MISSING
    source: str = "student"


@dataclass
class InstanceNceTermConfig:
    """Pseudo-instances are connected components of the clean image (2-pixel dilation).
    `window_px` is in full-resolution pixels whatever `tap` is read."""

    _target_: str = "wcfm.model.terms.InstanceNceTerm"
    weight: float = 1.0
    tap: str = "out"
    window_px: int = 64
    temp: float = 0.1
    samples: int = 256


@dataclass
class PidTermConfig:
    """Supervised per-pixel PID over the six probe classes; needs `data.return_pixel_truth`."""

    _target_: str = "wcfm.model.terms.PidTerm"
    weight: float = 1.0
    # pixel_labels 1..n_classes are scored: 6 is the six probe classes, 5 leaves Other out (the
    # 5-class PID); a checkpoint's head width depends on it
    n_classes: int = 6
    # what the head reads: "out", or taps joined with "+" (e.g. "out+bottleneck_attn"), each
    # strided tap upcast to `out`'s rows; a checkpoint's head width depends on it
    read: str = "out"


@dataclass
class ChamferTermConfig:
    """`channels` is 4 to rebuild `(x, y, z, log_q)` per point, 3 for positions alone."""

    _target_: str = "wcfm.model.terms.ChamferTerm"
    weight: float = 1.0
    channels: int = 4


@dataclass
class EnergyTermConfig:
    _target_: str = "wcfm.model.terms.EnergyTerm"
    weight: float = 1.0


@dataclass
class OccupancyTermConfig:
    """`alpha` and `gamma` are the focal-loss knobs. They are exposed rather than fixed at
    0.25/2.0 because the positive rate depends on how the candidate set was built, and this
    term runs on an enumerated set."""

    _target_: str = "wcfm.model.terms.OccupancyTerm"
    weight: float = 1.0
    alpha: float = 0.25
    gamma: float = 2.0
    # `masker`: the masker's enumerated candidates, negatives capped. `dense`: all of them,
    # uncapped (refuses a cap). `grown`: candidates grown from the bottleneck's coordinates,
    # every `dec_half` row scored against the unmasked image.
    candidates: str = "masker"
    # Grown mode only: 3x3 dilations at stride 2 after the upsampling stages, counting the last.
    grow_iters: int = 1
    # Grown mode only: also place a `candidate` token at `enc2` above every grown candidate,
    # so each one has a parent in `dec_quarter`. Needs `backbone.inject_enc2`, and the charge
    # term's `inject_taps` must then leave out `enc2`: the backbone refuses a coordinate
    # requested under two roles.
    grow_enc2: bool = False
    # Grown mode only: 3x3 dilations at the bottleneck's stride before the first doubling. Each
    # reaches one bottleneck cell farther into a hole; at 0 the grown set covers about 40% of
    # what a 16x25 region wipe removes.
    grow_pre: int = 0


@dataclass
class FullOccupancyTermConfig(OccupancyTermConfig):
    """The occupancy question per pixel: candidates injected at `enc0`, read at `dec_full`."""

    _target_: str = "wcfm.model.terms.FullOccupancyTerm"


@dataclass
class BlockOccupancyTermConfig(OccupancyTermConfig):
    """The occupancy question per 2x2 block: full-resolution candidates injected at `enc0`,
    pooled to blocks and read at `dec_half`."""

    _target_: str = "wcfm.model.terms.BlockOccupancyTerm"


# ---------------------------------------------------------------------------------- module


@dataclass
class SslModuleConfig:
    """The composition root of the model axis. `terms` is keyed by the name each term is
    recorded under; `+/model/term@model.terms.pid=pid` adds one, `~model.terms.charge`
    removes one."""

    _target_: str = "wcfm.model.modules.SslModule"
    # Nested containers arrive as plain dicts, so `terms` can become an nn.ModuleDict without
    # anyone unwrapping a DictConfig.
    _convert_: str = "all"
    backbone: Any = MISSING
    terms: dict[str, Any] = field(default_factory=dict)
    augment: Any = MISSING
    teacher: Any = None
    normalize: Any = None
    # Backbone taps to request on every forward and publish as observables.
    observe_taps: list[str] = field(default_factory=list)
    # A `wcfm` checkpoint whose student backbone, injection tokens aside, initialises this one
    # (`_warm_start` in `wcfm/model/modules/ssl.py`). Read whenever the module is built, so
    # extracting from this run later needs the file too, as `distill.checkpoint` does. A
    # resumed run loads it and then overwrites it with its own checkpoint.
    init_from: str | None = None
    # Also load every term's weights from `init_from` (the file must hold each of this run's
    # terms with the same shapes), so a head trained on the frozen backbone starts the run.
    init_heads: bool = False


@dataclass
class PointMaeModuleConfig:
    """The composition root of the Point-MAE model axis: a `PolarMAEBackbone`, `GroupTerm`s
    keyed by name, and the token mask ratio. `max_points` and `charge_threshold` thin each
    event before tokenisation and are off by default."""

    _target_: str = "wcfm.model.modules.PointMaeModule"
    _convert_: str = "all"
    backbone: Any = MISSING
    terms: dict[str, Any] = field(default_factory=dict)
    normalize: Any = None
    mask_ratio: float = 0.6
    max_points: int | None = None
    charge_threshold: float | None = None


GROUPS: tuple[tuple[str, str, type], ...] = (
    ("model/module", "ssl", SslModuleConfig),
    ("model/module", "pointmae", PointMaeModuleConfig),
    ("model/backbone", "base_minkunet", MinkUNetConfig),
    ("model/backbone", "base_polarmae", PolarMAEConfig),
    ("model/masker", "base_pixel", PixelMaskerConfig),
    ("model/masker", "base_block", BlockMaskerConfig),
    ("model/masker", "base_region", RegionMaskerConfig),
    ("model/cropper", "base_cropper", CropperConfig),
    ("model/augment", "base_augment", AugmentConfig),
    ("model/normalize", "base_log", LogTransformConfig),
    ("model/teacher", "base_ema", EmaTeacherConfig),
    ("model/teacher", "base_none", NoTeacherConfig),
    ("model/term", "base_dino", DinoTermConfig),
    ("model/term", "base_charge", ChargeTermConfig),
    ("model/term", "base_distill", DistillTermConfig),
    ("model/term", "base_occupancy", OccupancyTermConfig),
    ("model/term", "base_occupancy_full", FullOccupancyTermConfig),
    ("model/term", "base_occupancy_block", BlockOccupancyTermConfig),
    ("model/term", "base_chamfer", ChamferTermConfig),
    ("model/term", "base_energy", EnergyTermConfig),
    ("model/term", "base_pid", PidTermConfig),
    ("model/term", "base_instance_nce", InstanceNceTermConfig),
)


def register() -> None:
    """The `wcfm.config_schemas` entry point. Idempotent: `store` overwrites."""
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    for group, name, node in GROUPS:
        cs.store(group=group, name=name, node=node)
