# OneStreamer-4B data reference

[Installation and training](../../README.md) · [Data manifest](recipe.json) · [Converter](prepare.py) · [Training configuration](train.py)

## OneStreamer-1M annotations

The `files` section of the manifest maps each public JSONL path to its SHA-256 digest, index digest, prompt, sampling ratio and expected counts. The converter pairs each line with the corresponding line in [index/](index/). IDs can repeat across records. Preserve the original filenames, encoding and row order.

| Input | Used to construct the training conversation |
| --- | --- |
| Public JSONL | Record ID, prompt and answer text, image dimensions and relative media paths |
| Compressed index | Turn boundaries, control tokens, loss flags, media references, frame metadata and resize settings |
| Training manifest | System prompt, FPS, pixel limits and per-file sampling ratio |

Each output line contains `id` and a list of `messages`. User turns can include `image_url`, `video_url` and text with `conversation_timestamps`. An assistant turn with `loss: false` remains in the context while its labels are masked. The converter preserves the public directory structure and writes every record before training applies filtering and sampling.

## Media layout

Resolve each public `video_path` under `ONESTREAMER_MEDIA`, including paths in multi-input records. Use the matching processed clips when annotations refer to crops or segments. The [dataset card](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M#2-video-sources) lists the upstream sources, including [OneStreamer-Core videos](https://huggingface.co/datasets/yyd7/OneStreamer-Core-SourceVideo).

Frame directories must contain only frames in chronological filename order. Streamo uses 4 FPS JPEG frames named `00000_00.jpg`, `00000_25.jpg`, `00000_50.jpg`, `00000_75.jpg`, and so on. The converter maps each one-second update to its absolute frame window. Other sequences retain their annotated storage FPS. The converter's optional `--check-media` flag checks file existence and nonempty frame directories. It does not decode media or validate every frame.

## Offline LLaVA-Video

The `offline` section of [recipe.json](recipe.json) lists the 40 aliases and expected counts. Use the following layout under `LLAVA_VIDEO_ROOT` (default `data/llava_video`).

```text
annotations/<alias>.jsonl
videos/<relative video path>
frames/<relative frame directory>/
```

Each alias names the subset, duration and task. The suffixes `mc` and `oe` denote multiple-choice and open-ended QA. Academic captions have original and rewritten variants. The 28 video entries use `videos/` and the 12 YouTube entries use `frames/`.

Supply one XTuner conversation per line. Each user video part needs a relative `video_url.url`, `image_wh` in width-height order, and frame count and FPS metadata. Use `origin_video_length` and `origin_fps` for original videos or `processed_video_length` and `processed_fps` for processed frames. Include the `<VIDEO_CONTEXT>` placeholder in the corresponding user text and the target response in the assistant turn.

OneStreamer-1M contains the streaming annotations. Obtain the processed offline annotations separately. Raw [LLaVA-Video](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) files may differ in format and counts. The `online` mode skips all offline entries.

## Sampling

| Source | Records | Expected valid | Loaded |
| --- | ---: | ---: | ---: |
| Proactive Caption Memory | 59,941 | 59,941 | 59,941 |
| Proactive Interaction | 276,321 | 276,320 | 211,241 |
| Proactive QA | 197,153 | 197,151 | 142,395 |
| Perception and Memory QA | 626,589 | 626,282 | 427,682 |
| **OneStreamer-1M** | **1,160,004** | **1,159,694** | **841,259** |
| Offline LLaVA-Video | 1,392,855 | 1,392,855 | 150,514 |
| **Mixed** | **2,552,859** | **2,552,549** | **991,773** |

XTuner filters zero-token records, then takes `int(valid * sample_ratio)` per file. Streamo, Seeker and the non-driving StreamForest subsets use 0.5. Other online subsets use 1.0 except for the two supplemental alert files. TimeLens-100K contributes 1,917 of 3,062 at 4 FPS and TimeLens2-93K contributes 1,916 of 3,062 at 2 FPS. The manifest accounts for floating-point rounding. The 40 offline files use 0.1080774 each.

`check.py` verifies the expected arithmetic and index fingerprints without training. The training config checks the actual sampled count for every file before packing. If a count differs, check the data version, special tokens and tokenization cache. A loaded example is a conversation before packing. Media decoding happens later, so check the training log for unreadable inputs.
