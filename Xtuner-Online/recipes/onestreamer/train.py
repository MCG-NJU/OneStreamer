"""OneStreamer-1M and optional offline LLaVA-Video SFT. Run from the project root."""

import json
import os
from pathlib import Path

from xtuner.v1.config import AdamWConfig, FSDPConfig, LRConfig
from xtuner.v1.datasets import DataloaderConfig, DatasetConfig, Qwen3VLTokenizeFnConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model import Qwen3VLDense4BConfig
from xtuner.v1.train import ResumeConfig, TrainerConfig


class CheckedDatasetConfig(DatasetConfig):
    """Stop before packing if filtering or per-file rounding changes the recipe."""

    expected_samples: int

    def build(self, tokenize_fn=None):
        dataset = super().build(tokenize_fn)
        if len(dataset) != self.expected_samples:
            raise ValueError(
                f"{self.name}: expected {self.expected_samples} sampled records, got {len(dataset)}. "
                "Check annotation version, tokenizer and cache."
            )
        return dataset


recipe = json.loads(Path(__file__).with_name("recipe.json").read_text(encoding="utf-8"))
annotations = Path(os.getenv("ONESTREAMER_ANNOTATIONS", "outputs/onestreamer/annotations"))
media = os.getenv("ONESTREAMER_MEDIA", "data/onestreamer/media")
offline = Path(os.getenv("LLAVA_VIDEO_ROOT", "data/llava_video"))
mode = os.getenv("ONESTREAMER_DATA", "mixed")
if mode not in ("mixed", "online"):
    raise ValueError("ONESTREAMER_DATA must be mixed or online")
model_path = os.getenv("ONESTREAMER_MODEL", "models/Qwen3-VL-4B-Online")
work_dir = os.environ.get("ONESTREAMER_WORK_DIR", f"outputs/onestreamer/train_{mode}")
cache_dir = os.getenv("ONESTREAMER_CACHE", "outputs/onestreamer/cache")
sample_max_length = 131072
pack_max_length = int(os.environ.get("ONESTREAMER_PACK_LENGTH", sample_max_length))
global_batch_size = int(os.environ.get("ONESTREAMER_GLOBAL_BATCH_SIZE", 128))

entries = [(name, annotations / name, media, spec) for name, spec in recipe["files"].items()]
if mode == "mixed":
    for alias, spec in recipe["offline"].items():
        entries.append((alias, offline / "annotations" / f"{alias}.jsonl", str(offline / spec["media"]), spec))

datasets = []
for name, path, root, settings in entries:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. See recipes/onestreamer/README.md for data preparation.")
    datasets.append({
        "dataset": CheckedDatasetConfig(
            name=name,
            anno_path=str(path),
            media_root=root,
            sample_ratio=settings["sample_ratio"],
            expected_samples=settings["samples"],
            class_name="VLMJsonlDataset",
            cache_dir=cache_dir,
        ),
        "tokenize_fn": Qwen3VLTokenizeFnConfig(
            processor_path=model_path,
            max_length=sample_max_length,
            min_pixels=settings.get("min_pixels", 4 * 32 * 32),
            max_pixels=settings.get("max_pixels", int(sample_max_length * 0.8 * 32 * 32)),
            video_min_total_pixels=settings.get("video_min_total_pixels", 2 * 32 * 32),
            video_max_total_pixels=settings.get("video_max_total_pixels", int(sample_max_length * 0.6 * 2 * 32 * 32)),
            video_min_frames=settings.get("video_min_frames", 1),
            video_max_frames=settings.get("video_max_frames", 2048),
            rand_video_max_frames=settings.get("rand_video_max_frames", 32),
            fps=settings.get("fps", 2),
            system_message=recipe["prompts"][settings["prompt"]],
        ),
    })

expected = 991773 if mode == "mixed" else 841259
if sum(item["dataset"].expected_samples for item in datasets) != expected:
    raise ValueError("Unexpected recipe total")

trainer = TrainerConfig(
    seed=42,
    load_from=model_path,
    tokenizer_path=model_path,
    model_cfg=Qwen3VLDense4BConfig(freeze_vision=True, freeze_language=False),
    dataloader_cfg=DataloaderConfig(
        dataset_config_list=datasets,
        pack_max_length=pack_max_length,
        collator="qwen3_vl_sft_collator",
        num_workers=2,
        pack_extra_buffer_size=20,
    ),
    optim_cfg=AdamWConfig(lr=1e-5, weight_decay=0.0, foreach=False),
    lr_cfg=LRConfig(lr_type="cosine", warmup_ratio=0.03, lr_min=1e-6),
    fsdp_cfg=FSDPConfig(recompute_ratio=1.0, torch_compile=False),
    loss_cfg=CELossConfig(mode="chunk", chunk_size=1024, loss_reduction="square"),
    global_batch_size=global_batch_size,
    total_epoch=1,
    hf_interval=25,
    hf_max_keep=1,
    checkpoint_interval=25,
    checkpoint_maxkeep=1,
    resume_cfg=ResumeConfig(auto_resume=True),
    exp_tracker="tensorboard",
    work_dir=work_dir,
)

