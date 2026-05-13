from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch
import yaml
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.normalizers import NFKC
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset, IterableDataset

from model import ResonantConfig, ResonantLanguageModel


PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
UNK_TOKEN = "<|unk|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
SYSTEM_TOKEN = "<|system|>"
SPECIAL_TOKENS = [
    PAD_TOKEN,
    BOS_TOKEN,
    EOS_TOKEN,
    UNK_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SYSTEM_TOKEN,
]

PAD = 0
BOS = 1
EOS = 2
BYTE_OFFSET = 3
BYTE_VOCAB_SIZE = 256 + BYTE_OFFSET


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def encode_text(text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
    ids: List[int] = []
    if add_bos:
        ids.append(BOS)
    ids.extend(byte + BYTE_OFFSET for byte in text.encode("utf-8", errors="replace"))
    if add_eos:
        ids.append(EOS)
    return ids


def decode_ids(ids: Sequence[int]) -> str:
    data = bytes(max(0, min(255, int(idx) - BYTE_OFFSET)) for idx in ids if int(idx) >= BYTE_OFFSET)
    return data.decode("utf-8", errors="replace")


class TextTokenizer:
    def __init__(self, tokenizer: Optional[Tokenizer] = None, kind: str = "bpe") -> None:
        self.tokenizer = tokenizer
        self.kind = kind

    @property
    def pad_id(self) -> int:
        if self.kind == "byte":
            return PAD
        return self.id_for_token(PAD_TOKEN)

    @property
    def bos_id(self) -> int:
        if self.kind == "byte":
            return BOS
        return self.id_for_token(BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        if self.kind == "byte":
            return EOS
        return self.id_for_token(EOS_TOKEN)

    @property
    def vocab_size(self) -> int:
        if self.kind == "byte":
            return BYTE_VOCAB_SIZE
        if self.tokenizer is None:
            raise RuntimeError("BPE tokenizer is not loaded")
        return self.tokenizer.get_vocab_size()

    def id_for_token(self, token: str) -> int:
        if self.tokenizer is None:
            raise RuntimeError("BPE tokenizer is not loaded")
        idx = self.tokenizer.token_to_id(token)
        if idx is None:
            raise ValueError(f"Tokenizer is missing required token {token!r}")
        return int(idx)

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        if self.kind == "byte":
            return encode_text(text, add_bos=add_bos, add_eos=add_eos)
        if self.tokenizer is None:
            raise RuntimeError("BPE tokenizer is not loaded")
        ids: List[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self.tokenizer.encode(text, add_special_tokens=False).ids)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        if self.kind == "byte":
            return decode_ids(ids)
        if self.tokenizer is None:
            raise RuntimeError("BPE tokenizer is not loaded")
        return self.tokenizer.decode([int(idx) for idx in ids], skip_special_tokens=skip_special_tokens)


def make_bpe_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token=UNK_TOKEN))
    tokenizer.normalizer = NFKC()
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()
    return tokenizer


def train_bpe_tokenizer(texts: Iterable[str], vocab_size: int, min_frequency: int = 2) -> TextTokenizer:
    tokenizer = make_bpe_tokenizer()
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    return TextTokenizer(tokenizer, kind="bpe")


def load_text_tokenizer(path: Path) -> TextTokenizer:
    return TextTokenizer(Tokenizer.from_file(str(path)), kind="bpe")


def format_messages(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""

    chunks: List[str] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).strip().lower()
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str) or not content.strip():
            continue
        token = {"system": SYSTEM_TOKEN, "user": USER_TOKEN, "assistant": ASSISTANT_TOKEN}[role]
        chunks.append(f"{token}\n{content.strip()}\n")
    return "".join(chunks).strip()


def _load_hf_dataset(dataset_cfg: Dict[str, Any], split: str) -> Iterable[Dict[str, Any]]:
    name = str(dataset_cfg["name"])
    subset = dataset_cfg.get("subset")
    streaming = bool(dataset_cfg.get("streaming", False))
    trust_remote_code = bool(dataset_cfg.get("trust_remote_code", False))
    if subset is None:
        return load_dataset(name, split=split, streaming=streaming, trust_remote_code=trust_remote_code)
    return load_dataset(name, str(subset), split=split, streaming=streaming, trust_remote_code=trust_remote_code)


def iter_texts(dataset_cfg: Dict[str, Any], split: str, max_samples: Optional[int] = None) -> Iterable[str]:
    mode = str(dataset_cfg.get("mode", "text"))
    text_field = str(dataset_cfg.get("text_field", "text"))
    messages_field = str(dataset_cfg.get("messages_field", "messages"))

    if max_samples is None and dataset_cfg.get("max_samples") is not None:
        max_samples = int(dataset_cfg["max_samples"])

    yielded = 0
    for row in _load_hf_dataset(dataset_cfg, split):
        if max_samples is not None and yielded >= max_samples:
            break

        if mode == "messages":
            text = format_messages(row.get(messages_field))
        elif mode == "text":
            value = row.get(text_field)
            text = value if isinstance(value, str) else ""
        else:
            raise ValueError(f"Unsupported dataset mode {mode!r}; expected 'text' or 'messages'")

        if text.strip():
            yielded += 1
            yield text


class PackedTokenDataset(Dataset):
    def __init__(self, texts: Iterable[str], tokenizer: TextTokenizer, max_len: int) -> None:
        if max_len < 2:
            raise ValueError("max_len must be at least 2")

        self.max_len = max_len
        block_len = max_len
        buffer: List[int] = []
        blocks: List[torch.Tensor] = []

        for text in texts:
            buffer.extend(tokenizer.encode(text, add_bos=True, add_eos=True))
            while len(buffer) >= block_len:
                blocks.append(torch.tensor(buffer[:block_len], dtype=torch.long))
                buffer = buffer[block_len:]

        if len(buffer) >= 2:
            pad_len = block_len - len(buffer)
            blocks.append(torch.tensor(buffer + [tokenizer.pad_id] * pad_len, dtype=torch.long))

        if not blocks:
            raise ValueError("No training blocks were created. Check dataset/config.")

        self.blocks = blocks
        self.pad_id = tokenizer.pad_id

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        block = self.blocks[idx]
        input_ids = block[:-1]
        labels = input_ids.clone()
        attention_mask = (input_ids != self.pad_id).long()
        labels = labels.masked_fill(attention_mask == 0, -100)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


class PackedTokenIterableDataset(IterableDataset):
    def __init__(self, texts: Iterable[str], tokenizer: TextTokenizer, max_len: int) -> None:
        if max_len < 2:
            raise ValueError("max_len must be at least 2")
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __iter__(self):
        buffer: List[int] = []
        block_len = self.max_len
        for text in self.texts:
            buffer.extend(self.tokenizer.encode(text, add_bos=True, add_eos=True))
            while len(buffer) >= block_len:
                block = torch.tensor(buffer[:block_len], dtype=torch.long)
                buffer = buffer[block_len:]
                input_ids = block
                labels = input_ids.clone()
                attention_mask = (input_ids != self.tokenizer.pad_id).long()
                labels = labels.masked_fill(attention_mask == 0, -100)
                yield {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def collate_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    return {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
        "labels": torch.stack([item["labels"] for item in batch]),
    }


def batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def build_model(model_cfg: Dict[str, Any], max_len: int, vocab_size: int) -> ResonantLanguageModel:
    cfg = ResonantConfig(
        vocab_size=vocab_size,
        d_model=int(model_cfg.get("d_model", 512)),
        n_waves=int(model_cfg.get("n_waves", 256)),
        n_layers=int(model_cfg.get("n_layers", 8)),
        max_len=max_len,
        n_heads=int(model_cfg.get("n_heads", 8)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        causal=True,
        use_global_melody=bool(model_cfg.get("use_global_melody", True)),
        use_resonance_attention=bool(model_cfg.get("use_resonance_attention", True)),
        use_memory_decay=bool(model_cfg.get("use_memory_decay", True)),
        use_slow_waves=bool(model_cfg.get("use_slow_waves", True)),
        attention_mode=str(model_cfg.get("attention_mode", "mixed")),
        init_content_scale=float(model_cfg.get("init_content_scale", 1.0)),
        init_resonance_scale=float(model_cfg.get("init_resonance_scale", 1.0)),
        normalize_resonance_scores=bool(model_cfg.get("normalize_resonance_scores", True)),
    )
    return ResonantLanguageModel(cfg)


def autocast_context(device: torch.device, mixed_precision: str):
    enabled = mixed_precision in {"bf16", "fp16"} and device.type == "cuda"
    dtype = torch.bfloat16 if mixed_precision == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


@torch.no_grad()
def evaluate(
    model: ResonantLanguageModel,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
    mixed_precision: str,
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for step, batch in enumerate(loader, start=1):
        if step > max_batches:
            break
        batch = batch_to_device(batch, device)
        with autocast_context(device, mixed_precision):
            out = model(**batch)
        labels = batch["labels"]
        tokens = int((labels[:, 1:] != -100).sum())
        total_loss += float(out["loss"]) * tokens
        total_tokens += tokens
    return total_loss / max(total_tokens, 1)


@torch.no_grad()
def sample_text(
    model: ResonantLanguageModel,
    tokenizer: TextTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int | None,
) -> str:
    input_ids = torch.tensor([tokenizer.encode(prompt, add_bos=True, add_eos=False)], dtype=torch.long, device=device)
    generated = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        eos_token_id=tokenizer.eos_id,
    )
    return tokenizer.decode(generated[0].detach().cpu().tolist())


def build_scheduler(optimizer: torch.optim.Optimizer, warmup_steps: int, total_steps: Optional[int]) -> LambdaLR:
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, float(step + 1) / float(warmup_steps))
        if total_steps is None or total_steps <= warmup_steps:
            return 1.0
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    path: Path,
    model: ResonantLanguageModel,
    optimizer: torch.optim.Optimizer,
    scheduler: LambdaLR,
    model_meta: Dict[str, Any],
    global_step: int,
    epoch: int,
    best_val: float,
) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "model_meta": model_meta,
            "global_step": global_step,
            "epoch": epoch,
            "best_val": best_val,
        },
        path,
    )


def resolve_tokenizer(cfg: Dict[str, Any], dataset_cfg: Dict[str, Any], out_dir: Path) -> TextTokenizer:
    tokenizer_cfg = cfg.get("tokenizer", {})
    kind = str(tokenizer_cfg.get("kind", "bpe"))
    if kind == "byte":
        return TextTokenizer(None, kind="byte")
    if kind != "bpe":
        raise ValueError(f"Unsupported tokenizer kind {kind!r}; expected 'bpe' or 'byte'")

    tokenizer_path = tokenizer_cfg.get("path")
    if tokenizer_path is not None:
        return load_text_tokenizer(Path(tokenizer_path))

    out_path = out_dir / "tokenizer.json"
    if out_path.exists() and bool(tokenizer_cfg.get("reuse_existing", True)):
        return load_text_tokenizer(out_path)

    train_split = str(tokenizer_cfg.get("train_split", dataset_cfg.get("train_split", "train")))
    train_samples = tokenizer_cfg.get("train_samples", dataset_cfg.get("max_samples"))
    if train_samples is not None:
        train_samples = int(train_samples)
    vocab_size = int(tokenizer_cfg.get("vocab_size", 8192))
    min_frequency = int(tokenizer_cfg.get("min_frequency", 2))
    tokenizer = train_bpe_tokenizer(
        iter_texts(dataset_cfg, train_split, max_samples=train_samples),
        vocab_size=vocab_size,
        min_frequency=min_frequency,
    )
    tokenizer.tokenizer.save(str(out_path))
    return tokenizer


def train(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    set_seed(int(cfg.get("seed", 0)))

    dataset_cfg = cfg["dataset"]
    training_cfg = cfg["training"]
    max_len = int(dataset_cfg.get("max_len", 512))

    out_dir = Path(cfg.get("output_dir", "runs/resonant_lm"))
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = resolve_tokenizer(cfg, dataset_cfg, out_dir)
    if tokenizer.kind == "bpe" and tokenizer.tokenizer is not None:
        tokenizer.tokenizer.save(str(out_dir / "tokenizer.json"))
    train_split = str(dataset_cfg.get("train_split", "train"))
    val_split = str(dataset_cfg.get("validation_split", "validation"))
    val_max_samples = dataset_cfg.get("validation_max_samples")
    if val_max_samples is not None:
        val_max_samples = int(val_max_samples)

    iterable_train = bool(dataset_cfg.get("streaming", False)) or bool(training_cfg.get("iterable_dataset", False))
    if iterable_train:
        train_ds = PackedTokenIterableDataset(iter_texts(dataset_cfg, train_split), tokenizer=tokenizer, max_len=max_len)
    else:
        train_ds = PackedTokenDataset(iter_texts(dataset_cfg, train_split), tokenizer=tokenizer, max_len=max_len)
    val_ds = PackedTokenDataset(
        iter_texts(dataset_cfg, val_split, max_samples=val_max_samples),
        tokenizer=tokenizer,
        max_len=max_len,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(training_cfg.get("batch_size", 8)),
        shuffle=not iterable_train,
        num_workers=int(training_cfg.get("num_workers", 0)),
        collate_fn=collate_batch,
        pin_memory=bool(training_cfg.get("pin_memory", True)),
        persistent_workers=bool(training_cfg.get("persistent_workers", False)),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(training_cfg.get("eval_batch_size", training_cfg.get("batch_size", 8))),
        shuffle=False,
        num_workers=int(training_cfg.get("num_workers", 0)),
        collate_fn=collate_batch,
        pin_memory=bool(training_cfg.get("pin_memory", True)),
        persistent_workers=bool(training_cfg.get("persistent_workers", False)),
    )

    device = pick_device(str(cfg.get("device", "auto")))
    mixed_precision = str(training_cfg.get("mixed_precision", "bf16")).lower()
    model = build_model(cfg["model"], max_len=max_len, vocab_size=tokenizer.vocab_size).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("lr", 3e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 0.01)),
        betas=tuple(training_cfg.get("betas", [0.9, 0.95])),
    )

    epochs = int(training_cfg.get("epochs", 1))
    grad_accum_steps = int(training_cfg.get("grad_accum_steps", 1))
    if grad_accum_steps < 1:
        raise ValueError("training.grad_accum_steps must be >= 1. Use 1 to disable gradient accumulation.")
    max_steps = training_cfg.get("max_steps")
    if max_steps is not None:
        max_steps = int(max_steps)
    if max_steps is None and iterable_train:
        raise ValueError("Streaming/iterable training requires training.max_steps")
    total_steps = max_steps if max_steps is not None else epochs * max(1, math.ceil(len(train_loader) / grad_accum_steps))
    scheduler = build_scheduler(
        optimizer,
        warmup_steps=int(training_cfg.get("warmup_steps", 100)),
        total_steps=total_steps,
    )

    model_meta = asdict(model.config) | {
        "kind": "resonant_lm",
        "tokenizer": tokenizer.kind,
        "tokenizer_file": "tokenizer.json" if tokenizer.kind == "bpe" else None,
        "pad_token_id": tokenizer.pad_id,
        "bos_token_id": tokenizer.bos_id,
        "eos_token_id": tokenizer.eos_id,
        "byte_offset": BYTE_OFFSET if tokenizer.kind == "byte" else None,
    }
    (out_dir / "resolved_config.json").write_text(json.dumps({"config": cfg, "model_meta": model_meta}, indent=2))

    best_val = math.inf
    global_step = 0
    start_epoch = 1
    init_path = training_cfg.get("init_from")
    if init_path:
        checkpoint = torch.load(Path(init_path), map_location=device)
        model.load_state_dict(checkpoint["model"])
        print(f"initialized model weights from {init_path}")

    resume_path = training_cfg.get("resume_from")
    if resume_path:
        checkpoint = torch.load(Path(resume_path), map_location=device)
        model.load_state_dict(checkpoint["model"])
        if "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        global_step = int(checkpoint.get("global_step", 0))
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        best_val = float(checkpoint.get("best_val", math.inf))

    print(f"Device: {device}")
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        print(f"GPU: {props.name} | free {free_bytes / 1024**3:.1f} GiB / total {total_bytes / 1024**3:.1f} GiB")
    train_blocks = "streaming" if iterable_train else f"{len(train_ds):,}"
    print(f"Train blocks: {train_blocks} | Val blocks: {len(val_ds):,}")
    print(f"Vocab: {tokenizer.vocab_size:,} {tokenizer.kind} tokens | max_len: {max_len}")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    log_every = int(training_cfg.get("log_every", 50))
    eval_every = int(training_cfg.get("eval_every", 500))
    eval_batches = int(training_cfg.get("eval_batches", 50))
    sample_every = int(training_cfg.get("sample_every", eval_every))
    grad_clip = float(training_cfg.get("grad_clip", 1.0))
    sample_prompt = str(training_cfg.get("sample_prompt", "Once upon a time"))

    running_loss = 0.0
    running_tokens = 0
    running_start = time.time()
    optimizer.zero_grad(set_to_none=True)

    stop_training = False
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        for micro_step, batch in enumerate(train_loader, start=1):
            batch = batch_to_device(batch, device)
            with autocast_context(device, mixed_precision):
                out = model(**batch)
                loss = out["loss"] / grad_accum_steps
            loss.backward()

            tokens = int((batch["labels"][:, 1:] != -100).sum())
            running_loss += float(out["loss"].detach()) * tokens
            running_tokens += tokens

            if micro_step % grad_accum_steps != 0:
                continue

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % log_every == 0:
                elapsed = max(time.time() - running_start, 1e-6)
                avg_loss = running_loss / max(running_tokens, 1)
                print(
                    f"epoch {epoch:03d} step {global_step:06d} "
                    f"train_loss {avg_loss:.4f} lr {scheduler.get_last_lr()[0]:.3e} "
                    f"tokens_per_sec {running_tokens / elapsed:.0f}"
                )
                running_loss = 0.0
                running_tokens = 0
                running_start = time.time()

            if eval_every > 0 and global_step % eval_every == 0:
                val_loss = evaluate(model, val_loader, device, eval_batches, mixed_precision=mixed_precision)
                print(f"epoch {epoch:03d} step {global_step:06d} val_loss {val_loss:.4f}")
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, model_meta, global_step, epoch, best_val)
                    print(f"saved {out_dir / 'best.pt'}")
                model.train()

            if sample_every > 0 and global_step % sample_every == 0:
                text = sample_text(
                    model,
                    tokenizer=tokenizer,
                    prompt=sample_prompt,
                    device=device,
                    max_new_tokens=int(training_cfg.get("sample_tokens", 200)),
                    temperature=float(training_cfg.get("sample_temperature", 0.8)),
                    top_k=training_cfg.get("sample_top_k"),
                )
                print("sample:")
                print(text)
                model.train()

            save_every = int(training_cfg.get("save_every", 0))
            if save_every > 0 and global_step % save_every == 0:
                save_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, model_meta, global_step, epoch, best_val)

            if max_steps is not None and global_step >= max_steps:
                stop_training = True
                break

        save_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, model_meta, global_step, epoch, best_val)
        if stop_training:
            break


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResonantLanguageModel as a BPE causal LM.")
    parser.add_argument("--config", type=Path, default=Path("configs/resonant_lm_tinystories.yml"))
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
