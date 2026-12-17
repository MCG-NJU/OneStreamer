"""Register OneStreamer control tokens in a local Qwen3-VL-4B-Instruct checkpoint."""

import argparse
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer


TOKENS = ["</Response>", "</Standby>", "</Silence>", "</Summary>", "</Observe>"]
TOKEN_IDS = list(range(151669, 151674))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    args = parser.parse_args()
    config = AutoConfig.from_pretrained(args.model_dir, local_files_only=True)
    if config.model_type != "qwen3_vl" or config.text_config.vocab_size <= TOKEN_IDS[-1]:
        parser.error("Expected a Qwen3-VL checkpoint with embedding rows for all five state tokens.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    tokenizer.add_special_tokens({"additional_special_tokens": TOKENS}, replace_additional_special_tokens=False)
    for token, expected_id in zip(TOKENS, TOKEN_IDS):
        if tokenizer.encode(token, add_special_tokens=False) != [expected_id]:
            parser.error(f"Expected {token} to encode as the single token {expected_id}. Check the base tokenizer.")
    tokenizer.save_pretrained(args.model_dir)
    for token, token_id in zip(TOKENS, TOKEN_IDS):
        print(f"{token} {token_id}")


if __name__ == "__main__":
    main()
