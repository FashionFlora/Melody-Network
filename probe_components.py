from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import torch
from torch.utils.data import DataLoader

from probe_resonance import load_probe
from train_babi import (
    ANSWER,
    BabiDataset,
    collate_batch,
    evaluate_limited,
    load_babi_samples,
    pick_device,
)


def set_resonance(model, enabled: bool) -> None:
    for layer in model.backbone.layers:
        layer.attn.use_resonance_attention = enabled


def set_memory_decay(model, enabled: bool) -> None:
    for layer in model.backbone.layers:
        layer.wave.use_memory_decay = enabled


def set_global_melody(model, enabled: bool) -> None:
    for layer in model.backbone.layers:
        layer.wave.use_global_melody = enabled


def scales(model) -> Dict[str, float]:
    content = []
    resonance = []
    for layer in model.backbone.layers:
        content.append(float(torch.exp(layer.attn.content_log_scale).detach().cpu()))
        resonance.append(float(torch.exp(layer.attn.resonance_log_scale).detach().cpu()))
    return {
        "content_scale_mean": sum(content) / len(content),
        "resonance_scale_mean": sum(resonance) / len(resonance),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablate ResonantClassifier components on one trained checkpoint.")
    parser.add_argument("--run-dir", type=Path, default=Path("runs/babi_qa1_resonant_10k"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-batches", type=int, default=100)
    args = parser.parse_args()

    device = pick_device(args.device)
    model, cfg, vocab, answer_to_id = load_probe(args.run_dir, device)
    dataset_cfg = cfg["dataset"]
    _, test_samples = load_babi_samples(dataset_cfg)
    lowercase = bool(dataset_cfg.get("lowercase", False))
    max_len = int(dataset_cfg.get("max_len", 192))
    add_answer_token = bool(dataset_cfg.get("add_answer_token_for_pooling", False))
    if add_answer_token and ANSWER not in vocab:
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

    base_resonance = bool(model.config.use_resonance_attention)
    base_decay = bool(model.config.use_memory_decay)
    base_melody = bool(model.config.use_global_melody)

    print("trained_config", {
        "use_resonance_attention": base_resonance,
        "use_memory_decay": base_decay,
        "use_global_melody": base_melody,
        "use_slow_waves": bool(model.config.use_slow_waves),
    })
    print("learned_scales", scales(model))

    set_resonance(model, base_resonance)
    set_memory_decay(model, base_decay)
    set_global_melody(model, base_melody)
    base_loss, base_acc = evaluate_limited(model, loader, device, args.max_batches)
    print(f"base             loss={base_loss:.4f} acc={base_acc:.4f}")

    if base_resonance:
        set_resonance(model, False)
        loss, acc = evaluate_limited(model, loader, device, args.max_batches)
        print(f"no_resonance     loss={loss:.4f} acc={acc:.4f} delta={acc - base_acc:+.4f}")
        set_resonance(model, base_resonance)

    if base_decay:
        set_memory_decay(model, False)
        loss, acc = evaluate_limited(model, loader, device, args.max_batches)
        print(f"no_memory_decay  loss={loss:.4f} acc={acc:.4f} delta={acc - base_acc:+.4f}")
        set_memory_decay(model, base_decay)

    if base_melody:
        set_global_melody(model, False)
        loss, acc = evaluate_limited(model, loader, device, args.max_batches)
        print(f"no_global_melody loss={loss:.4f} acc={acc:.4f} delta={acc - base_acc:+.4f}")
        set_global_melody(model, base_melody)

    if not base_melody:
        set_global_melody(model, True)
        loss, acc = evaluate_limited(model, loader, device, args.max_batches)
        print(f"melody_enabled_untrained loss={loss:.4f} acc={acc:.4f} delta={acc - base_acc:+.4f}")
        set_global_melody(model, base_melody)


if __name__ == "__main__":
    main()
