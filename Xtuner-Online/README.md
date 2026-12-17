# XTuner-Online

We trained **OneStreamer-4B** on streaming video interactions from [OneStreamer-1M](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M). We added offline [LLaVA-Video](https://huggingface.co/datasets/lmms-lab/LLaVA-Video-178K) examples to preserve general video understanding.

Both modes start from [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and share the same [training configuration](recipes/onestreamer/train.py) and [data manifest](recipes/onestreamer/recipe.json).

| Training mode | Required data | Target conversations before packing |
| --- | --- | ---: |
| `online` | OneStreamer-1M only | 841,259 |
| `mixed` (default) | OneStreamer-1M and 40 prepared offline LLaVA-Video files | 991,773 |

The public mixed recipe combines 841,259 OneStreamer-1M conversations with 150,514 offline examples to match the total reported in the [paper](https://arxiv.org/abs/2610.01762). Sample identities, packed sequence counts and optimizer steps can differ from the original run. See [data formats and sampling](recipes/onestreamer/README.md) for the breakdown.

Run all commands from the `Xtuner-Online` directory. The repository includes the conversion indices. Obtain the media, model weights and any offline training annotations separately.

## Install

The CUDA recipe uses Linux, Python 3.10, PyTorch 2.6.0, torchvision 0.21.0 and FlashAttention 2. Install in a fresh environment. Building FlashAttention from source requires a compatible CUDA toolkit.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e .
python -m pip install ninja wheel
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Prepare the base model

Download a working copy of [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) and register the five state tokens in its tokenizer. The script saves the tokenizer alongside the model. The base model's padded embedding matrix already has rows for all five IDs.

```bash
hf download Qwen/Qwen3-VL-4B-Instruct --local-dir models/Qwen3-VL-4B-Online
python tools/prepare_tokenizer.py models/Qwen3-VL-4B-Online
```

| Token | ID | Meaning |
| --- | ---: | --- |
| `</Response>` | 151669 | Emit an answer or task response |
| `</Standby>` | 151670 | Wait for more evidence about an active event |
| `</Silence>` | 151671 | Emit no content for this update |
| `</Summary>` | 151672 | Summarize a completed segment |
| `</Observe>` | 151673 | Describe an observed detail |

`<STREAM_END>` is ordinary user-side text.

## Prepare OneStreamer-1M

Download the matching annotation revision and verify its 133 JSONL files against the bundled indices.

```bash
hf download MCG-NJU/OneStreamer-1M --repo-type dataset \
  --revision 47c9043b66a4471ee0b34454c6d93cb1dadfa1f8 \
  --local-dir data/onestreamer/meta
python recipes/onestreamer/check.py --source data/onestreamer/meta
```

Prepare the videos, frame directories and images under `data/onestreamer/media/` using the relative paths in the annotations. See the [media sources](https://huggingface.co/datasets/MCG-NJU/OneStreamer-1M#2-video-sources) and [media layout](recipes/onestreamer/README.md#media-layout). Set `ONESTREAMER_MEDIA` if your media root differs.

Convert the annotations to XTuner conversations. Allow about 18 GB for the output.

```bash
python recipes/onestreamer/prepare.py data/onestreamer/meta --workers 4
```

The converter writes 1,160,004 conversations across 133 files under `outputs/onestreamer/annotations/`. The training config reads them directly. To check media paths during conversion, append `--check-media "${ONESTREAMER_MEDIA:-data/onestreamer/media}"` to the command. Conversion requires a fresh output location. For a custom directory, use `--output DIR` and set `ONESTREAMER_ANNOTATIONS=DIR` for training.

## Prepare offline LLaVA-Video for mixed training

The OneStreamer-1M download covers the streaming portion of the recipe. For mixed training, also prepare 40 offline LLaVA-Video annotation files in XTuner format, including rewritten captions. Place or link them under `data/llava_video/annotations/` according to the [offline file layout](recipes/onestreamer/README.md#offline-llava-video). Set `LLAVA_VIDEO_ROOT` to use a different root.

If you have only OneStreamer-1M and its media, skip this step and select `online` below.

## Train

On an eight-GPU node with enough memory for 131,072-token sequences, select a mode and launch the same training configuration.

```bash
export ONESTREAMER_DATA=mixed  # Set to online for OneStreamer-1M alone
export XTUNER_GC_ENABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nproc-per-node=8 --module xtuner.v1.train.cli.sft \
  --config recipes/onestreamer/train.py
```

For multiple nodes, replace `--standalone` with the appropriate `torchrun` rendezvous and node arguments on each node. All ranks need access to the same model, annotations, media, cache and output paths. The data-parallel world size must divide the global batch size.

| Setting | Default |
| --- | --- |
| Trainable modules | Multimodal projector and language model, with the vision encoder frozen |
| Schedule | One epoch, global batch of 128 packed sequences, seed 42 |
| Context | 131,072 tokens per sample and per soft pack |
| Optimizer | AdamW, zero weight decay, 3% warmup, cosine decay from `1e-5` to `1e-6` |
| Loss | Chunked cross-entropy, chunk size 1,024, square reduction |
| Checkpoints | Every 25 steps and at the final step, retaining one resumable checkpoint and one Hugging Face export |

The default cache is `outputs/onestreamer/cache/`. Runs resume automatically from `outputs/onestreamer/train_mixed/` or `outputs/onestreamer/train_online/`. Set `ONESTREAMER_WORK_DIR` to a fresh directory for a new run. Use `ONESTREAMER_MODEL` and `ONESTREAMER_CACHE` to override the model and cache locations.

## Attribution

The engine is adapted from [XTuner V1](https://github.com/InternLM/xtuner/tree/812c1021efb37c911faee11b4b7ef27b7a0a1373). The code is licensed under [Apache-2.0](LICENSE). Dataset annotations, media and model weights retain their respective source terms. See [NOTICE](NOTICE).
