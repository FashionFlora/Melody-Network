from __future__ import annotations

import argparse
import json
import os
import random
import re
import tarfile
import urllib.request
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn
import yaml
from datasets import concatenate_datasets, load_dataset
from torch.utils.data import DataLoader, Dataset

from baselines import RecurrentClassifier, TransformerClassifier
from model import ResonantClassifier, ResonantConfig
from model_wave import DynamicWaveClassifier, DynamicWaveConfig


TOKEN_RE = re.compile(r"<[^>]+>|[A-Za-z]+|\d+|[^\w\s]")
PAD = "<pad>"
UNK = "<unk>"
ANSWER = "<answer>"
BABI_TARBALL_URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def tokenize(text: str, lowercase: bool = False) -> List[str]:
    if lowercase:
        text = text.lower()
    return TOKEN_RE.findall(text)


def line_type(value: Any) -> str:
    if isinstance(value, str):
        return value
    return "question" if int(value) == 1 else "context"


def iter_story_items(story: Any) -> Iterable[Dict[str, Any]]:
    if isinstance(story, dict):
        keys = list(story.keys())
        for values in zip(*(story[key] for key in keys)):
            yield dict(zip(keys, values))
    else:
        yield from story


def expand_babi_rows(rows: Iterable[Dict[str, Any]], task_name: str, add_task_token: bool) -> List[Dict[str, str]]:
    samples: List[Dict[str, str]] = []
    task_prefix = f"<task_{task_name.replace('qa', '')}> " if add_task_token else ""

    for row in rows:
        facts: List[str] = []
        for item in iter_story_items(row["story"]):
            text = item["text"].strip()
            kind = line_type(item["type"])
            if kind == "context":
                facts.append(text)
                continue

            parts = [task_prefix + "<fact> " + fact for fact in facts]
            parts.append("<question> " + text)
            samples.append({"text": "\n".join(parts), "answer": item["answer"].strip()})

    return samples


def ensure_babi_tarball(cache_dir: Path = Path("data")) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "babi_tasks_1-20_v1-2.tar.gz"
    if not path.exists():
        print(f"Downloading bAbI tasks from {BABI_TARBALL_URL}")
        urllib.request.urlretrieve(BABI_TARBALL_URL, path)
    return path


def find_babi_member(tar: tarfile.TarFile, babi_type: str, task: str, split: str) -> str:
    prefix = f"tasks_1-20_v1-2/{babi_type}/{task}_"
    suffix = f"_{split}.txt"
    matches = [member.name for member in tar.getmembers() if member.name.startswith(prefix) and member.name.endswith(suffix)]
    if not matches:
        raise FileNotFoundError(f"No bAbI file matching {prefix}*{suffix}")
    return matches[0]


def load_raw_babi_split(
    tar: tarfile.TarFile,
    babi_type: str,
    task: str,
    split: str,
    add_task_token: bool,
) -> List[Dict[str, str]]:
    member = find_babi_member(tar, babi_type, task, split)
    handle = tar.extractfile(member)
    if handle is None:
        raise FileNotFoundError(member)

    samples: List[Dict[str, str]] = []
    facts: List[str] = []
    task_prefix = f"<task_{task.replace('qa', '')}> " if add_task_token else ""

    for raw in handle:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        idx_text = line.split(" ", 1)
        if len(idx_text) != 2:
            continue
        line_id = int(idx_text[0])
        text = idx_text[1]
        if line_id == 1:
            facts = []

        if "\t" in text:
            question, answer, *_ = text.split("\t")
            parts = [task_prefix + "<fact> " + fact for fact in facts]
            parts.append("<question> " + question.strip())
            samples.append({"text": "\n".join(parts), "answer": answer.strip()})
        else:
            facts.append(text.strip())

    return samples


def load_raw_babi_samples(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    babi_type = cfg.get("type", "en")
    tasks = cfg.get("tasks", ["qa1"])
    add_task_token = bool(cfg.get("add_task_token", False))
    tar_path = ensure_babi_tarball()

    train: List[Dict[str, str]] = []
    test: List[Dict[str, str]] = []
    with tarfile.open(tar_path) as tar:
        for task in tasks:
            train.extend(load_raw_babi_split(tar, babi_type, task, "train", add_task_token))
            test.extend(load_raw_babi_split(tar, babi_type, task, "test", add_task_token))

    print(f"Loaded raw bAbI {babi_type} tasks {tasks}")
    print(f"Expanded to {len(train)} train QA pairs, {len(test)} test QA pairs")
    return train, test


def load_babi_samples(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, str]], List[Dict[str, str]]]:
    name = cfg.get("name", "facebook/babi_qa")
    babi_type = cfg.get("type", "en")
    tasks = cfg.get("tasks", ["qa1"])
    add_task_token = bool(cfg.get("add_task_token", False))

    train_parts = []
    test_parts = []
    for task in tasks:
        try:
            ds = load_dataset(name, f"{babi_type}-{task}", trust_remote_code=True)
        except (FileNotFoundError, ValueError):
            return load_raw_babi_samples(cfg)
        train_parts.append(ds["train"])
        test_parts.append(ds["test"])

    train_rows = concatenate_datasets(train_parts) if len(train_parts) > 1 else train_parts[0]
    test_rows = concatenate_datasets(test_parts) if len(test_parts) > 1 else test_parts[0]

    train = []
    test = []
    for task, rows in zip(tasks, train_parts):
        train.extend(expand_babi_rows(rows, task, add_task_token))
    for task, rows in zip(tasks, test_parts):
        test.extend(expand_babi_rows(rows, task, add_task_token))

    print(f"Loaded {len(train_rows)} train stories, {len(test_rows)} test stories")
    print(f"Expanded to {len(train)} train QA pairs, {len(test)} test QA pairs")
    return train, test


def build_vocab(samples: Sequence[Dict[str, str]], lowercase: bool, min_freq: int) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for sample in samples:
        counts.update(tokenize(sample["text"], lowercase=lowercase))

    vocab = {PAD: 0, UNK: 1, ANSWER: 2}
    for token, count in sorted(counts.items()):
        if count >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def build_answer_vocab(samples: Sequence[Dict[str, str]]) -> Dict[str, int]:
    answers = sorted({sample["answer"] for sample in samples})
    return {answer: idx for idx, answer in enumerate(answers)}


class BabiDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Dict[str, str]],
        vocab: Dict[str, int],
        answer_to_id: Dict[str, int],
        max_len: int,
        lowercase: bool,
        add_answer_token: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.vocab = vocab
        self.answer_to_id = answer_to_id
        self.max_len = max_len
        self.lowercase = lowercase
        self.add_answer_token = add_answer_token

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        ids = [self.vocab.get(tok, self.vocab[UNK]) for tok in tokenize(sample["text"], self.lowercase)]
        if self.add_answer_token:
            ids = ids[: self.max_len - 1]
            ids.append(self.vocab[ANSWER])
        else:
            ids = ids[: self.max_len]

        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "labels": torch.tensor(self.answer_to_id[sample["answer"]], dtype=torch.long),
        }


def collate_batch(batch: Sequence[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    max_len = max(int(item["input_ids"].numel()) for item in batch)
    input_ids = torch.full((len(batch), max_len), 0, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
    labels = torch.empty(len(batch), dtype=torch.long)

    for idx, item in enumerate(batch):
        length = int(item["input_ids"].numel())
        input_ids[idx, :length] = item["input_ids"]
        attention_mask[idx, :length] = 1
        labels[idx] = item["labels"]

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def batch_to_device(batch: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_ok = 0
    total = 0
    for batch in loader:
        batch = batch_to_device(batch, device)
        validate_batch_for_model(model, batch)
        out = model(**batch)
        labels = batch["labels"]
        total_loss += float(out["loss"]) * labels.size(0)
        total_ok += int((out["logits"].argmax(dim=-1) == labels).sum())
        total += labels.size(0)
    return total_loss / max(total, 1), total_ok / max(total, 1)


@torch.no_grad()
def evaluate_limited(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_ok = 0
    total = 0
    for step, batch in enumerate(loader, start=1):
        if step > max_batches:
            break
        batch = batch_to_device(batch, device)
        validate_batch_for_model(model, batch)
        out = model(**batch)
        labels = batch["labels"]
        total_loss += float(out["loss"]) * labels.size(0)
        total_ok += int((out["logits"].argmax(dim=-1) == labels).sum())
        total += labels.size(0)
    return total_loss / max(total, 1), total_ok / max(total, 1)


def validate_batch_for_model(model: nn.Module, batch: Dict[str, torch.Tensor]) -> None:
    input_ids = batch["input_ids"]
    emb = None
    if hasattr(model, "backbone") and hasattr(model.backbone, "token_emb"):
        emb = model.backbone.token_emb
    elif hasattr(model, "token_emb"):
        emb = model.token_emb
    if emb is None:
        return

    min_id = int(input_ids.min().detach().cpu())
    max_id = int(input_ids.max().detach().cpu())
    if min_id < 0 or max_id >= emb.num_embeddings:
        raise ValueError(
            f"input_ids out of embedding range: min={min_id}, max={max_id}, "
            f"vocab_size={emb.num_embeddings}. Check that the probe/training uses the checkpoint vocab."
        )


def build_model(
    model_cfg: Dict[str, Any],
    vocab_size: int,
    num_classes: int,
    max_len: int,
) -> Tuple[nn.Module, Dict[str, Any]]:
    kind = str(model_cfg.get("kind", "resonant")).lower()
    d_model = int(model_cfg.get("d_model", 96))
    n_layers = int(model_cfg.get("n_layers", 2))
    n_heads = int(model_cfg.get("n_heads", 4))
    dropout = float(model_cfg.get("dropout", 0.1))

    if kind == "resonant":
        resonant_cfg = ResonantConfig(
            vocab_size=vocab_size,
            num_classes=num_classes,
            d_model=d_model,
            n_waves=int(model_cfg.get("n_waves", 48)),
            n_layers=n_layers,
            n_heads=n_heads,
            dropout=dropout,
            max_len=max_len,
            reasoning_steps=int(model_cfg.get("reasoning_steps", 0)),
            use_global_melody=bool(model_cfg.get("use_global_melody", True)),
            use_resonance_attention=bool(model_cfg.get("use_resonance_attention", True)),
            use_memory_decay=bool(model_cfg.get("use_memory_decay", True)),
            use_slow_waves=bool(model_cfg.get("use_slow_waves", True)),
            pooling=str(model_cfg.get("pooling", "mean")),
            attention_mode=str(model_cfg.get("attention_mode", "mixed")),
            init_content_scale=float(model_cfg.get("init_content_scale", 1.0)),
            init_resonance_scale=float(model_cfg.get("init_resonance_scale", 1.0)),
            normalize_resonance_scores=bool(model_cfg.get("normalize_resonance_scores", True)),
            wave_core=str(model_cfg.get("wave_core", "full")),
        )
        return ResonantClassifier(resonant_cfg), asdict(resonant_cfg) | {"kind": kind}

    if kind == "transformer":
        meta = {
            "kind": kind,
            "vocab_size": vocab_size,
            "num_classes": num_classes,
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "dropout": dropout,
            "max_len": max_len,
            "pooling": str(model_cfg.get("pooling", "mean")),
        }
        return TransformerClassifier(
            vocab_size=vocab_size,
            num_classes=num_classes,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            max_len=max_len,
            dropout=dropout,
            pooling=meta["pooling"],
        ), meta

    if kind in {"gru", "lstm"}:
        meta = {
            "kind": kind,
            "vocab_size": vocab_size,
            "num_classes": num_classes,
            "d_model": d_model,
            "n_layers": n_layers,
            "dropout": dropout,
        }
        return RecurrentClassifier(**meta), meta

    if kind in {"wave", "dynamic_wave", "dynamic-wave"}:
        wave_cfg = DynamicWaveConfig(
            vocab_size=vocab_size,
            num_classes=num_classes,
            d_model=d_model,
            n_waves=int(model_cfg.get("n_waves", 64)),
            n_layers=n_layers,
            max_len=max_len,
            dropout=dropout,
            pooling=str(model_cfg.get("pooling", "mean")),
        )
        return DynamicWaveClassifier(wave_cfg), asdict(wave_cfg) | {"kind": kind}

    raise ValueError(
        f"Unknown model.kind={kind!r}; use resonant, wave, transformer, gru, or lstm"
    )


def train(config_path: Path) -> None:
    cfg = yaml.safe_load(config_path.read_text())
    set_seed(int(cfg.get("seed", 0)))

    dataset_cfg = cfg["dataset"]
    train_samples, test_samples = load_babi_samples(dataset_cfg)
    lowercase = bool(dataset_cfg.get("lowercase", False))
    max_len = int(dataset_cfg.get("max_len", 192))

    vocab = build_vocab(train_samples, lowercase, int(dataset_cfg.get("min_freq", 1)))
    answer_to_id = build_answer_vocab(train_samples)

    add_answer_token = bool(dataset_cfg.get("add_answer_token_for_pooling", False))
    train_ds = BabiDataset(train_samples, vocab, answer_to_id, max_len, lowercase, add_answer_token)
    test_ds = BabiDataset(
        [sample for sample in test_samples if sample["answer"] in answer_to_id],
        vocab,
        answer_to_id,
        max_len,
        lowercase,
        add_answer_token,
    )

    training_cfg = cfg["training"]
    train_loader = DataLoader(
        train_ds,
        batch_size=int(training_cfg.get("batch_size", 32)),
        shuffle=True,
        num_workers=int(training_cfg.get("num_workers", 0)),
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(training_cfg.get("batch_size", 32)),
        shuffle=False,
        num_workers=int(training_cfg.get("num_workers", 0)),
        collate_fn=collate_batch,
    )

    device = pick_device(str(cfg.get("device", "auto")))
    model, model_meta = build_model(cfg["model"], len(vocab), len(answer_to_id), max_len)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("lr", 5e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 0.01)),
    )

    out_dir = Path(cfg.get("output_dir", "runs/babi"))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_text(json.dumps(vocab, indent=2, sort_keys=True))
    (out_dir / "answers.json").write_text(json.dumps(answer_to_id, indent=2, sort_keys=True))
    (out_dir / "resolved_config.json").write_text(
        json.dumps({"config": cfg, "model_meta": model_meta}, indent=2)
    )

    print(f"Device: {device}")
    print(f"Model kind: {model_meta['kind']}")
    print(f"Vocab: {len(vocab)} tokens | Answers: {len(answer_to_id)} classes")
    print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

    best_acc = -1.0
    epochs = int(training_cfg.get("epochs", 20))
    log_every = int(training_cfg.get("log_every", 50))
    eval_every = int(training_cfg.get("eval_every", 1))
    grad_clip = float(training_cfg.get("grad_clip", 1.0))
    eval_train_batches = int(training_cfg.get("eval_train_batches", 0))
    max_train_batches = training_cfg.get("max_train_batches")
    if max_train_batches is not None:
        max_train_batches = int(max_train_batches)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for step, batch in enumerate(train_loader, start=1):
            if max_train_batches is not None and step > max_train_batches:
                break
            batch = batch_to_device(batch, device)
            validate_batch_for_model(model, batch)
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            batch_size = batch["labels"].size(0)
            running_loss += float(loss.detach()) * batch_size
            seen += batch_size
            if step % log_every == 0:
                print(f"epoch {epoch:03d} step {step:04d} train_loss {running_loss / seen:.4f}")

        if epoch % eval_every == 0:
            if eval_train_batches > 0:
                train_eval_loss, train_eval_acc = evaluate_limited(model, train_loader, device, eval_train_batches)
                print(
                    f"epoch {epoch:03d} train_eval_loss {train_eval_loss:.4f} "
                    f"train_eval_acc {train_eval_acc:.4f}"
                )
            test_loss, test_acc = evaluate(model, test_loader, device)
            print(f"epoch {epoch:03d} test_loss {test_loss:.4f} test_acc {test_acc:.4f}")
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(
                    {
                        "model": model.state_dict(),
                        "model_meta": model_meta,
                        "vocab": vocab,
                        "answer_to_id": answer_to_id,
                    },
                    out_dir / "best.pt",
                )
                print(f"saved {out_dir / 'best.pt'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ResonantClassifier on supervised bAbI QA.")
    parser.add_argument("--config", type=Path, default=Path("model.yml"))
    args = parser.parse_args()
    train(args.config)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
