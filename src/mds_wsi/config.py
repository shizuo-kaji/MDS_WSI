"""Configuration and Table 1 model presets for WSI-based cMDS classification."""

from __future__ import annotations

from dataclasses import dataclass


# Model presets defined in Table 1 of Kaji et al. (Leukemia Research, 2025)
MODEL_PRESETS: dict[str, tuple[str, bool]] = {
    "AI_RBC": ("RBC", False),
    "AI_RBC+anemia": ("RBC", True),
    "AI_NC": ("NC", False),
    "AI_NC+anemia": ("NC", True),
    "AI_RGB": ("RGB", False),
    "AI_RGB+anemia": ("RGB", True),
}


@dataclass
class WSIExperimentConfig:
    """Experiment hyperparameters matching Section 2.2 of Kaji et al. (2025)."""

    preset: str | None = None
    input_type: str = "RBC"                  # 'RBC' (B channel), 'NC' (R+G channels), 'RGB' (color WSI)
    use_anemia: bool = True                  # Append binary anemia flag prior to final FC head
    model_name: str = "efficientnet_b0"      # 'efficientnet_b0', 'swin_small_patch4_window7_224', etc.
    pretrained: bool = True
    update_mode: str = "BN"                  # 'BN' (BatchNorm/Norm + head), 'head' (head only), 'all'
    hidden_dim: int = 512
    dropout: float = 0.5
    epochs: int = 20                         # 20 epochs x 30 dataset repeats = 600 effective sweeps
    batch_size: int = 32
    lr: float = 1e-2
    momentum: float = 0.0
    lr_min: float = 1e-4
    warmup_epochs: int = 5
    resize_width: int = 640                  # 1920 / 3
    resize_height: int = 362                 # 1088 / 3
    crop_size: int = 224
    overlap: float = 0.5
    repeat: int = 30                         # Dataset repeat multiplier per epoch (20 x 30 = 600 sweeps)
    max_cut_area: float = 0.5                # Simulated fat-droplet ellipse masking ratio
    color_jitter: float = 0.3
    training_mode: str = "crop"              # 'crop' (sliding window + random crop/flip) or 'random'
    aggregation: str = "image_mean_patient_median"  # 'image_mean_patient_median' or 'crop_mean'
    n_splits: int = 3                        # 3-fold stratified CV
    n_trials: int = 20                       # 20 trials with distinct random seeds
    start_seed: int = 0
    eval_every: int = 5
    num_workers: int = 0
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.preset is not None:
            if self.preset not in MODEL_PRESETS:
                valid = ", ".join(MODEL_PRESETS)
                raise ValueError(f"Unknown preset {self.preset!r}. Choose from: {valid}")
            self.input_type, self.use_anemia = MODEL_PRESETS[self.preset]
        self.input_type = self.input_type.upper()
        if self.input_type not in {"RBC", "NC", "RGB"}:
            raise ValueError(f"input_type must be one of 'RBC', 'NC', 'RGB'; got {self.input_type!r}.")

    @property
    def active_channels(self) -> list[int] | None:
        """Channel indices in 3-channel mask PNGs: R=0 (nucleated cell), G=1 (nucleus), B=2 (RBC)."""
        if self.input_type == "RGB":
            return None
        if self.input_type == "RBC":
            return [2]
        return [0, 1]

    @property
    def num_external(self) -> int:
        return 1 if self.use_anemia else 0

    @property
    def resolved_name(self) -> str:
        suffix = "+anemia" if self.use_anemia else ""
        return f"AI_{self.input_type}{suffix}"
