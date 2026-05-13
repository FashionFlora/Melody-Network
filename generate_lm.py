from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from model import ResonantConfig, ResonantLanguageModel
from train_lm import (
    ASSISTANT_TOKEN,
    BOS,
    BYTE_OFFSET,
    EOS,
    USER_TOKEN,
    TextTokenizer,
    decode_ids,
    encode_text,
    load_text_tokenizer,
    pick_device,
)


def load_model_and_tokenizer(checkpoint_path: Path, device: torch.device) -> Tuple[ResonantLanguageModel, TextTokenizer]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    meta: Dict[str, Any] = checkpoint["model_meta"]
    config_keys = ResonantConfig.__dataclass_fields__.keys()
    config = ResonantConfig(**{key: meta[key] for key in config_keys if key in meta})
    model = ResonantLanguageModel(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer_kind = str(meta.get("tokenizer", "byte"))
    if tokenizer_kind == "bpe":
        tokenizer_file = meta.get("tokenizer_file") or "tokenizer.json"
        tokenizer = load_text_tokenizer(checkpoint_path.parent / str(tokenizer_file))
    else:
        tokenizer = TextTokenizer(None, kind="byte")
    return model, tokenizer


def load_model(checkpoint_path: Path, device: torch.device) -> ResonantLanguageModel:
    model, _ = load_model_and_tokenizer(checkpoint_path, device)
    return model


def format_chat_prompt(prompt: str) -> str:
    return f"{USER_TOKEN}\n{prompt.strip()}\n{ASSISTANT_TOKEN}\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text with a trained ResonantLanguageModel.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/resonant_lm_tinystories/best.pt"))
    parser.add_argument("--prompt", default="Once upon a time")
    parser.add_argument("--chat", action="store_true", help="Wrap the prompt with the SFT chat template.")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=50)
    args = parser.parse_args()

    device = pick_device(args.device)
    model, tokenizer = load_model_and_tokenizer(args.checkpoint, device)
    prompt = format_chat_prompt(args.prompt) if args.chat else args.prompt

    if tokenizer.kind == "byte":
        input_ids_list = encode_text(prompt, add_bos=True, add_eos=False)
        eos_token_id = EOS
    else:
        input_ids_list = tokenizer.encode(prompt, add_bos=True, add_eos=False)
        eos_token_id = tokenizer.eos_id

    input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=device)
    generated = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=eos_token_id,
    )
    ids = generated[0].detach().cpu().tolist()
    text = decode_ids(ids) if tokenizer.kind == "byte" else tokenizer.decode(ids)
    print(text)


if __name__ == "__main__":
    _ = BOS, BYTE_OFFSET
    main()
