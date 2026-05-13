"""
model_wave.py

Minimal Dynamic Wave Network
============================

Purpose:
    - provide a small and stable dynamic sequence model,
    - avoid attention,
    - avoid resonance readout,
    - avoid re-injection,
    - avoid hand-tuning many initialization parameters.

Core idea:
    Each input acts as an impulse that perturbs a complex-valued wave state:

        z_t = decay * exp(i * freq) * z_{t-1} + impulse_t

    where:
        z_t      = real + i * imag
        decay    = memory decay
        freq     = phase rotation frequency
        impulse  = excitation from the current input

The main configuration knobs are:
    vocab_size, num_classes, d_model, n_waves, n_layers, max_len

The waves are not manually split into slow and fast groups. Instead, the model
starts from a continuous spectrum of frequencies and decay rates. This gives it
multiple memory scales without extra switches.

Future extensions that would make the model more complete:

1. Resonance readout
    Goal:
        After processing a sequence, an output hypothesis/state should be able
        to read from wave_memory several times using phase, frequency, and
        amplitude agreement.

    How to add it:
        - create a ResonanceReadout class,
        - inputs: initial_state [B, D], sequence_states [B, T, D],
          wave_memory [B, T, 2W], base_freq [W], mask [B, T], steps,
        - at each step:
            a) map the current thought to query_phase/query_freq,
            b) score wave_memory with:
                   phase_match * freq_match * log1p(amplitude),
            c) run masked softmax over time,
            d) read context from sequence_states,
            e) update the thought with GRUCell or a small MLP,
        - in the classifier, use this instead of simple pooling when
          reasoning_steps > 0.

2. Re-injection
    Goal:
        The model should be able to read a dominant pattern from its state and
        inject it back into the current wave state as an additional impulse.

    How to add it:
        - add a small module inside DynamicWaveCore:
              state_to_reinject: Linear(2W -> 2W) or low-rank 2W -> R -> 2W,
        - initialize the final projection to zeros,
        - add learnable raw_reinject_strength starting from a small value,
          for example -5.0,
        - after amplitude competition, add:
              reinj_r, reinj_i = state_to_reinject(cat(real, imag)).chunk(2, -1)
              real += strength * tanh(reinj_r)
              imag += strength * tanh(reinj_i)
        - optionally run 1-3 internal re-injection steps per token.

3. Wave-based or hybrid attention
    Goal:
        The current model carries information only through a rolling state and
        residual paths. A later version could let a token/state read previous
        positions through resonance.

    How to add it:
        - start with the simple variant:
              score = resonance_score
              value = token-level sequence_states
        - then try a hybrid variant:
              score = content_score + resonance_score
        - compute resonance_score from wave_memory:
              phase = atan2(imag, real)
              amp = sqrt(real^2 + imag^2)
              freq = base_freq
        - for long sequences, avoid building [B, H, T, T, W] directly; use:
              a) fewer waves for attention,
              b) query chunking,
              c) a local window,
              d) top-k candidates.

This file intentionally implements only the basic core.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DynamicWaveConfig:
    vocab_size: int
    num_classes: int = 2
    d_model: int = 128
    n_waves: int = 128
    n_layers: int = 2
    max_len: int = 512
    dropout: float = 0.1
    pooling: str = "mean"  # "mean" or "last"

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be > 0")
        if self.num_classes <= 0:
            raise ValueError("num_classes must be > 0")
        if self.d_model <= 0:
            raise ValueError("d_model must be > 0")
        if self.n_waves <= 0:
            raise ValueError("n_waves must be > 0")
        if self.n_layers <= 0:
            raise ValueError("n_layers must be > 0")
        if self.max_len <= 0:
            raise ValueError("max_len must be > 0")
        if self.pooling not in {"mean", "last"}:
            raise ValueError("pooling must be 'mean' or 'last'")


def _logit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def _init_frequencies(n_waves: int) -> torch.Tensor:
    """
    Continuous frequency spectrum.

    Early channels start slower and later channels start faster, but there is no
    hard slow/fast split. The parameters are learned after initialization.
    """
    idx = torch.linspace(0.0, 1.0, n_waves)
    min_freq = 0.01
    max_freq = 2.50
    return min_freq * (max_freq / min_freq) ** idx


def _init_decays(n_waves: int) -> torch.Tensor:
    """
    Continuous decay-time spectrum.

    Low-index channels start with longer memory, and high-index channels start
    with shorter memory. This is only an initialization, not a constraint.
    """
    idx = torch.linspace(0.0, 1.0, n_waves)
    min_decay = 0.82
    max_decay = 0.998
    return min_decay + (max_decay - min_decay) * (1.0 - idx).pow(2.0)


def _masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x.mean(dim=1)
    mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)
    return (x * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp_min(1.0)


def _last_valid_token(x: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return x[:, -1]

    mask_bool = mask.to(dtype=torch.bool)
    has_any = mask_bool.any(dim=1)
    last_idx = mask.size(1) - 1 - mask_bool.flip(dims=[1]).long().argmax(dim=1)
    last_idx = torch.where(has_any, last_idx, torch.zeros_like(last_idx))
    return x[torch.arange(x.size(0), device=x.device), last_idx]


class DynamicWaveCore(nn.Module):
    """
    Minimal dynamic wave core.

    Input x_t creates an impulse into the complex real/imag state. The state
    goes through phase rotation, decay, the input impulse, low-rank
    interference, and soft amplitude competition.
    """

    def __init__(self, d_input: int, d_model: int, n_waves: int, dropout: float = 0.1):
        super().__init__()
        self.d_input = d_input
        self.d_model = d_model
        self.n_waves = n_waves

        # Input as an impulse into the waves.
        self.to_impulse = nn.Linear(d_input, 2 * n_waves)
        self.to_gate = nn.Linear(d_input, n_waves)

        # Local dynamics modulation from the current input.
        self.to_phase_shift = nn.Linear(d_input, n_waves)
        self.to_decay_shift = nn.Linear(d_input, n_waves)

        # Low-rank interference: much cheaper than full Linear(2W -> 2W).
        rank = max(8, n_waves // 8)
        self.mix_down = nn.Linear(2 * n_waves, rank, bias=False)
        self.mix_up = nn.Linear(rank, 2 * n_waves, bias=False)
        nn.init.zeros_(self.mix_up.weight)

        # Odczyt fal do przestrzeni modelu.
        self.to_out = nn.Linear(2 * n_waves, d_model)
        self.dropout = nn.Dropout(dropout)

        init_freq = _init_frequencies(n_waves)
        init_decay = _init_decays(n_waves)

        self.raw_freq = nn.Parameter(_logit(init_freq / torch.pi))
        self.raw_decay = nn.Parameter(_logit((init_decay - 0.50) / 0.499))

        # Small initial values keep training stable.
        self.raw_interference_strength = nn.Parameter(torch.tensor(-4.0))
        self.raw_competition_strength = nn.Parameter(torch.tensor(-3.0))

    def frequencies(self) -> torch.Tensor:
        # Range: (0, pi)
        return torch.sigmoid(self.raw_freq) * torch.pi

    def decays(self) -> torch.Tensor:
        # Range: (0.50, 0.999)
        return 0.50 + 0.499 * torch.sigmoid(self.raw_decay)

    def initial_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        real = torch.zeros(batch_size, self.n_waves, device=device, dtype=dtype)
        imag = torch.zeros(batch_size, self.n_waves, device=device, dtype=dtype)
        return real, imag

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Args:
            x: [B, T, d_input]
            attention_mask: [B, T], where 1 = real element and 0 = padding
            state: optional previous state (real, imag), each [B, W]

        Returns:
            y: [B, T, d_model]
            memory: [B, T, 2W]
            new_state: (real, imag)
        """
        bsz, time, _ = x.shape
        device, dtype = x.device, x.dtype

        if state is None:
            real, imag = self.initial_state(bsz, device, dtype)
        else:
            real, imag = state

        base_freq = self.frequencies().to(device=device, dtype=dtype)
        base_decay = self.decays().to(device=device, dtype=dtype)

        impulse_r, impulse_i = self.to_impulse(x).chunk(2, dim=-1)
        input_gate = torch.sigmoid(self.to_gate(x))

        phase_shift = 0.20 * torch.tanh(self.to_phase_shift(x))
        decay_shift = 0.04 * torch.tanh(self.to_decay_shift(x))

        if attention_mask is not None:
            mask_f = attention_mask.unsqueeze(-1).to(dtype=dtype)
            impulse_r = impulse_r * mask_f
            impulse_i = impulse_i * mask_f
            input_gate = input_gate * mask_f

        interference_strength = torch.sigmoid(self.raw_interference_strength).to(dtype=dtype)
        competition_strength = torch.sigmoid(self.raw_competition_strength).to(dtype=dtype)

        states: List[torch.Tensor] = []

        for t in range(time):
            prev_real = real
            prev_imag = imag

            freq_t = (base_freq[None, :] + phase_shift[:, t]).clamp(1e-4, torch.pi - 1e-4)
            decay_t = (base_decay[None, :] + decay_shift[:, t]).clamp(0.01, 0.999)

            cos_t = torch.cos(freq_t)
            sin_t = torch.sin(freq_t)

            # 1. Natural evolution: phase rotation + decay.
            next_real = decay_t * (real * cos_t - imag * sin_t)
            next_imag = decay_t * (real * sin_t + imag * cos_t)

            # 2. Input impulse.
            real = next_real + input_gate[:, t] * impulse_r[:, t]
            imag = next_imag + input_gate[:, t] * impulse_i[:, t]

            # 3. Light interference between waves.
            state_vec = torch.cat([real, imag], dim=-1)
            mixed = self.mix_up(torch.tanh(self.mix_down(state_vec)))
            mix_r, mix_i = mixed.chunk(2, dim=-1)
            real = real + interference_strength * torch.tanh(mix_r)
            imag = imag + interference_strength * torch.tanh(mix_i)

            # 4. Soft amplitude competition.
            amp = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)
            centered_amp = amp - amp.mean(dim=-1, keepdim=True)
            gain = 1.0 + competition_strength * torch.tanh(centered_amp)
            real = real * gain
            imag = imag * gain

            # 5. Padding must not change the state.
            if attention_mask is not None:
                mask_t = attention_mask[:, t].to(dtype=dtype).unsqueeze(-1)
                real = mask_t * real + (1.0 - mask_t) * prev_real
                imag = mask_t * imag + (1.0 - mask_t) * prev_imag

            states.append(torch.cat([real, imag], dim=-1))

        memory = torch.stack(states, dim=1)
        y = self.dropout(self.to_out(memory))

        if attention_mask is not None:
            y = y * attention_mask[:, :, None].to(dtype=y.dtype)
            memory = memory * attention_mask[:, :, None].to(dtype=memory.dtype)

        return y, memory, (real, imag)


class DynamicWaveBlock(nn.Module):
    """One block: dynamic wave core + local MLP."""

    def __init__(self, d_model: int, n_waves: int, dropout: float = 0.1):
        super().__init__()
        self.norm_wave = nn.LayerNorm(d_model)
        self.wave = DynamicWaveCore(
            d_input=d_model,
            d_model=d_model,
            n_waves=n_waves,
            dropout=dropout,
        )

        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        wave_y, memory, new_state = self.wave(
            self.norm_wave(x),
            attention_mask=attention_mask,
            state=state,
        )
        x = x + wave_y
        x = x + self.ff(self.norm_ff(x))

        if attention_mask is not None:
            x = x * attention_mask[:, :, None].to(dtype=x.dtype)

        return x, new_state, memory


class DynamicWaveBackbone(nn.Module):
    """Attention-free backbone: embedding -> wave blocks -> norm."""

    def __init__(self, config: DynamicWaveConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)

        # Position is a practical addition. The wave core already encodes time
        # through state evolution, but pos_emb helps in small models.
        self.pos_emb = nn.Embedding(config.max_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([
            DynamicWaveBlock(
                d_model=config.d_model,
                n_waves=config.n_waves,
                dropout=config.dropout,
            )
            for _ in range(config.n_layers)
        ])
        self.norm = nn.LayerNorm(config.d_model)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_memory: bool = False,
        states: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, time = input_ids.shape
        if time > self.config.max_len:
            raise ValueError(f"Sequence length {time} > max_len {self.config.max_len}")

        pos = torch.arange(time, device=input_ids.device).unsqueeze(0).expand(bsz, time)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        x = self.dropout(x)

        if attention_mask is not None:
            x = x * attention_mask[:, :, None].to(dtype=x.dtype)

        if states is None:
            states = [None] * len(self.layers)  # type: ignore[list-item]
        elif len(states) != len(self.layers):
            raise ValueError("states must have one element per layer")

        memories: List[torch.Tensor] = []
        new_states: List[Tuple[torch.Tensor, torch.Tensor]] = []

        for layer, layer_state in zip(self.layers, states):
            x, new_state, memory = layer(
                x,
                attention_mask=attention_mask,
                state=layer_state,
            )
            memories.append(memory)
            new_states.append(new_state)

        x = self.norm(x)
        if attention_mask is not None:
            x = x * attention_mask[:, :, None].to(dtype=x.dtype)

        if return_memory:
            return x, memories, new_states
        return x


class DynamicWaveClassifier(nn.Module):
    """Sequence classifier based on the dynamic wave core."""

    def __init__(self, config: DynamicWaveConfig):
        super().__init__()
        self.config = config
        self.backbone = DynamicWaveBackbone(config)
        self.head = nn.Linear(config.d_model, config.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_memory: bool = False,
    ) -> Dict[str, Any]:
        if return_memory:
            x, memories, states = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                return_memory=True,
            )
        else:
            x = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                return_memory=False,
            )
            memories = None
            states = None

        if self.config.pooling == "last":
            pooled = _last_valid_token(x, attention_mask)
        else:
            pooled = _masked_mean(x, attention_mask)

        logits = self.head(pooled)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        out: Dict[str, Any] = {
            "loss": loss,
            "logits": logits,
        }
        if return_memory:
            out["memories"] = memories
            out["states"] = states
        return out


class DynamicWaveLanguageModel(nn.Module):
    """
    Minimal causal language model.

    There is no attention, so there is no path for looking into the future. The
    wave core processes the sequence left to right, and logits[t] depend on the
    state after processing positions <= t.
    """

    def __init__(self, config: DynamicWaveConfig):
        super().__init__()
        self.config = replace(config, num_classes=config.vocab_size)
        self.backbone = DynamicWaveBackbone(self.config)
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        # Weight tying.
        self.lm_head.weight = self.backbone.token_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_memory: bool = False,
    ) -> Dict[str, Any]:
        if return_memory:
            x, memories, states = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                return_memory=True,
            )
        else:
            x = self.backbone(
                input_ids,
                attention_mask=attention_mask,
                return_memory=False,
            )
            memories = None
            states = None

        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            if attention_mask is not None:
                # Train only real_token -> real_token transitions.
                valid_shift = (attention_mask[:, :-1] == 1) & (attention_mask[:, 1:] == 1)
                shift_labels = shift_labels.masked_fill(~valid_shift, -100)

            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        out: Dict[str, Any] = {
            "loss": loss,
            "logits": logits,
        }
        if return_memory:
            out["memories"] = memories
            out["states"] = states
        return out


@torch.no_grad()
def inspect_wave_memory(memory: torch.Tensor) -> Dict[str, float | int]:
    """Simple diagnostics: whether waves are active, dead, or unstable."""
    real, imag = memory.chunk(2, dim=-1)
    amp = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)
    per_wave = amp.mean(dim=(0, 1))

    return {
        "amp_mean": float(amp.mean().item()),
        "amp_std": float(amp.std(unbiased=False).item()),
        "amp_max": float(amp.max().item()),
        "dead_waves": int((per_wave < 1e-4).sum().item()),
        "active_waves": int((per_wave >= 1e-4).sum().item()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)

    cfg = DynamicWaveConfig(
        vocab_size=1000,
        num_classes=3,
        d_model=64,
        n_waves=64,
        n_layers=2,
        max_len=128,
        dropout=0.1,
        pooling="mean",
    )

    input_ids = torch.randint(0, cfg.vocab_size, (4, 40))
    attention_mask = torch.ones_like(input_ids)
    labels = torch.randint(0, cfg.num_classes, (4,))

    model = DynamicWaveClassifier(cfg)
    out = model(input_ids, attention_mask=attention_mask, labels=labels, return_memory=True)
    assert out["loss"] is not None
    out["loss"].backward()

    n_params = sum(p.numel() for p in model.parameters())
    print("classifier logits:", tuple(out["logits"].shape))
    print("classifier loss:", float(out["loss"].detach()))
    print("classifier params:", n_params)
    print("memory stats:", inspect_wave_memory(out["memories"][-1]))

    lm_cfg = DynamicWaveConfig(
        vocab_size=1000,
        d_model=64,
        n_waves=64,
        n_layers=2,
        max_len=128,
        dropout=0.1,
    )

    lm = DynamicWaveLanguageModel(lm_cfg)
    lm_out = lm(input_ids, attention_mask=attention_mask, labels=input_ids, return_memory=True)
    assert lm_out["loss"] is not None
    lm_out["loss"].backward()

    lm_params = sum(p.numel() for p in lm.parameters())
    print("lm logits:", tuple(lm_out["logits"].shape))
    print("lm loss:", float(lm_out["loss"].detach()))
    print("lm params:", lm_params)
    print("lm memory stats:", inspect_wave_memory(lm_out["memories"][-1]))
