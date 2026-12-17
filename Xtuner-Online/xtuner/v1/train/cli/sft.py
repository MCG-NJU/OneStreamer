"""Launch OneStreamer supervised fine-tuning with torchrun."""

import argparse
from pathlib import Path

import torch.distributed as dist

from xtuner.v1.train import Trainer
from xtuner.v1.utils import Config
from xtuner.v1.utils.misc import monkey_patch_hf_modules_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Training configuration file")
    args = parser.parse_args()
    monkey_patch_hf_modules_cache()
    try:
        trainer = Trainer.from_config(Config.fromfile(args.config)["trainer"])
        trainer.fit()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
