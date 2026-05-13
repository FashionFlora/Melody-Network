from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch

from model import ResonantClassifier, ResonantConfig
from train_babi import (
    ANSWER,
    BabiDataset,
    batch_to_device,
    collate_batch,
    load_babi_samples,
    pick_device,
    validate_batch_for_model,
)
from torch.utils.data import DataLoader


def set_resonance_attention(model: ResonantClassifier, enabled: bool) -> None:
    for layer in model.backbone.layers:
        layer.attn.use_resonance_attention = enabled


def attention_scales(model: ResonantClassifier) -> Dict[str, float]:
    content = []
    resonance = []
    for layer in model.backbone.layers:
        content.append(float(torch.exp(layer.attn.content_log_scale).detach().cpu()))
        resonance.append(float(torch.exp(layer.attn.resonance_log_scale).detach().cpu()))
    return {
        "content_scale_mean": sum(content) / len(content),
        "resonance_scale_mean": sum(resonance) / len(resonance),
    }


@torch.no_grad()
def evaluate_limited(
    model: ResonantClassifier,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_ok = 0
    total = 0
    for step, batch in enumerate(loader, start=1):
        if max_batches is not None and step > max_batches:
            break
        batch = batch_to_device(batch, device)
        validate_batch_for_model(model, batch)
        out = model(**batch)
        labels = batch["labels"]
        total_loss += float(out["loss"]) * labels.size(0)
        total_ok += int((out["logits"].argmax(dim=-1) == labels).sum())
        total += labels.size(0)
    return total_loss / max(total, 1), total_ok / max(total, 1)


@torch.no_grad()
def attention_shift(
    model: ResonantClassifier,
    loader: DataLoader,
    device: torch.device,
    max_batches: int,
) -> Dict[str, float]:
    model.eval()
    total_abs = 0.0
    total_max = 0.0
    total_kl = 0.0
    total_entropy_on = 0.0
    total_entropy_off = 0.0
    total = 0

    for step, batch in enumerate(loader, start=1):
        if step > max_batches:
            break
        batch = batch_to_device(batch, device)
        validate_batch_for_model(model, batch)

        set_resonance_attention(model, True)
        weights_on = model(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_weights=True,
        )["weights"][-1]

        set_resonance_attention(model, False)
        weights_off = model(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            return_weights=True,
        )["weights"][-1]

        eps = 1e-8
        diff = (weights_on - weights_off).abs()
        kl = weights_on.clamp_min(eps) * (
            weights_on.clamp_min(eps).log() - weights_off.clamp_min(eps).log()
        )
        entropy_on = -(weights_on.clamp_min(eps) * weights_on.clamp_min(eps).log())
        entropy_off = -(weights_off.clamp_min(eps) * weights_off.clamp_min(eps).log())

        batch_size = batch["input_ids"].size(0)
        total_abs += float(diff.mean()) * batch_size
        total_max += float(diff.max()) * batch_size
        total_kl += float(kl.sum(dim=-1).mean()) * batch_size
        total_entropy_on += float(entropy_on.sum(dim=-1).mean()) * batch_size
        total_entropy_off += float(entropy_off.sum(dim=-1).mean()) * batch_size
        total += batch_size

    return {
        "attn_abs_delta": total_abs / max(total, 1),
        "attn_max_delta": total_max / max(total, 1),
        "attn_kl_on_off": total_kl / max(total, 1),
        "attn_entropy_on": total_entropy_on / max(total, 1),
        "attn_entropy_off": total_entropy_off / max(total, 1),
    }


def load_probe(run_dir: Path, device: torch.device) -> tuple[ResonantClassifier, Dict[str, Any], Dict[str, int], Dict[str, int]]:
    resolved = json.loads((run_dir / "resolved_config.json").read_text())
    checkpoint = torch.load(run_dir / "best.pt", map_location=device)
    model_meta = checkpoint.get("model_meta") or checkpoint.get("config")
    if model_meta.get("kind") == "resonant":
        model_meta = {key: value for key, value in model_meta.items() if key != "kind"}
    model = ResonantClassifier(ResonantConfig(**model_meta)).to(device)
    model.load_state_dict(checkpoint["model"])
    return model, resolved["config"], checkpoint["vocab"], checkpoint["answer_to_id"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe whether a trained ResonantClassifier uses resonance attention.")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/babi_qa1_resonant"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=20)
    parser.add_argument("--attention-batches", type=int, default=5)
    parser.add_argument(
        "--allow-untrained-resonance-toggle",
        action="store_true",
        help="Also toggle resonance on for checkpoints trained with use_resonance_attention=false.",
    )
    args = parser.parse_args()

    device = pick_device(args.device)
    model, cfg, vocab, answer_to_id = load_probe(args.run_dir, device)

    dataset_cfg = cfg["dataset"]
    train_samples, test_samples = load_babi_samples(dataset_cfg)
    lowercase = bool(dataset_cfg.get("lowercase", False))
    max_len = int(dataset_cfg.get("max_len", 192))
    add_answer_token = bool(dataset_cfg.get("add_answer_token_for_pooling", False))
    if add_answer_token and ANSWER not in vocab:
        print("checkpoint has no <answer> token; disabling add_answer_token_for_pooling for this probe")
        add_answer_token = False
    test_ds = BabiDataset(
        [sample for sample in test_samples if sample["answer"] in answer_to_id],
        vocab,
        answer_to_id,
        max_len,
        lowercase,
        add_answer_token,
    )
    loader = DataLoader(test_ds, batch_size=int(cfg["training"].get("batch_size", 32)), collate_fn=collate_batch)

    trained_with_resonance = bool(model.config.use_resonance_attention)
    print(f"trained_with_resonance_attention={trained_with_resonance}")
    print("learned_scales", attention_scales(model))

    if not trained_with_resonance and not args.allow_untrained_resonance_toggle:
        set_resonance_attention(model, False)
        loss, acc = evaluate_limited(model, loader, device, args.max_batches)
        print(f"resonance_off loss={loss:.4f} acc={acc:.4f}")
        print(
            "checkpoint was trained with use_resonance_attention=false; "
            "train with it enabled before interpreting resonance_on vs resonance_off."
        )
        return

    set_resonance_attention(model, True)
    loss_on, acc_on = evaluate_limited(model, loader, device, args.max_batches)
    print(f"resonance_on  loss={loss_on:.4f} acc={acc_on:.4f}")

    set_resonance_attention(model, False)
    loss_off, acc_off = evaluate_limited(model, loader, device, args.max_batches)
    print(f"resonance_off loss={loss_off:.4f} acc={acc_off:.4f}")
    print(f"delta_acc={acc_on - acc_off:+.4f}")
    print("attention_shift", attention_shift(model, loader, device, args.attention_batches))


if __name__ == "__main__":
    main()
