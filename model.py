"""
model.py

Resonant Wave Network — kompaktowy szkielet architektury:

    impuls wejściowy
    + wygasający ślad pamięci
    + pełna wielogłowicowa atencja rezonansowa
    + konkurencja / interferencja między falami
    + globalne oscylatory synchronizujące kanały wzdłuż sekwencji
    + długoterminowa pamięć jako wolne oscylacje

To jest prototyp badawczy, nie gotowy zamiennik Transformera.
Celowo ma mało pokręteł. Zwykle ustawiasz tylko:
    vocab_size, num_classes, d_model, n_waves, n_layers, max_len

Najważniejsza różnica względem klasycznego attention:
    Transformer: score = QK^T / sqrt(d)
    Tutaj:      score = content_score + resonance_score

Gdzie resonance_score wynika ze zgodności fazy, częstotliwości i amplitudy
falowego śladu pamięci.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple, Dict, Any, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ResonantConfig:
    vocab_size: int
    num_classes: int = 2
    d_model: int = 128
    n_waves: int = 64
    n_layers: int = 2
    max_len: int = 512
    n_heads: int = 4
    dropout: float = 0.1
    causal: bool = False
    reasoning_steps: int = 0
    use_global_melody: bool = True
    use_resonance_attention: bool = True
    use_memory_decay: bool = True
    use_slow_waves: bool = True
    pooling: str = "mean"
    attention_mode: str = "mixed"
    init_content_scale: float = 1.0
    init_resonance_scale: float = 1.0
    normalize_resonance_scores: bool = True
    wave_core: str = "full"

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model musi być podzielne przez n_heads")
        if self.n_waves % self.n_heads != 0:
            raise ValueError("n_waves musi być podzielne przez n_heads")
        if self.wave_core not in {"full", "linear"}:
            raise ValueError("wave_core musi być 'full' albo 'linear'")


def _logit(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def _split_heads(x: torch.Tensor, n_heads: int) -> torch.Tensor:
    """[B, T, D] -> [B, H, T, Dh]"""
    bsz, time, dim = x.shape
    head_dim = dim // n_heads
    return x.view(bsz, time, n_heads, head_dim).transpose(1, 2)


def _merge_heads(x: torch.Tensor) -> torch.Tensor:
    """[B, H, T, Dh] -> [B, T, D]"""
    bsz, heads, time, head_dim = x.shape
    return x.transpose(1, 2).contiguous().view(bsz, time, heads * head_dim)


def _masked_standardize(
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """
    Standardize scores over valid keys only.

    Args:
        scores: [B, H, Q, K]
        valid_mask: broadcastable bool mask [B, 1/H, Q, K]
    """
    mask = valid_mask.to(dtype=scores.dtype)
    denom = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    mean = (scores * mask).sum(dim=-1, keepdim=True) / denom
    centered = (scores - mean) * mask
    var = centered.pow(2).sum(dim=-1, keepdim=True) / denom
    return centered / torch.sqrt(var + eps)


def _masked_softmax(
    scores: torch.Tensor,
    valid_mask: torch.Tensor,
    dim: int = -1,
    eps: float = 1e-9,
) -> torch.Tensor:
    scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
    weights = F.softmax(scores, dim=dim)

    weights = weights * valid_mask.to(dtype=weights.dtype)
    denom = weights.sum(dim=dim, keepdim=True).clamp_min(eps)
    weights = weights / denom

    has_any = valid_mask.any(dim=dim, keepdim=True)
    return torch.where(has_any, weights, torch.zeros_like(weights))




class GlobalMelodyOscillators(nn.Module):
    """
    Globalne oscylatory synchronizujące lokalne kanały wzdłuż sekwencji.

    To jest dokładnie wariant: lokalne kanały robią mikro-dynamikę,
    a globalne oscylatory biegną przez czas jak melodia/metrum i modulują
    lokalne fale wspólnym phase-push oraz gain.

    Nie jest to propagacja wszerz po kanałach przez conv1d.
    To jest globalny, sekwencyjny rytm, który może zsynchronizować wiele kanałów naraz.
    """

    def __init__(self, d_model: int, n_waves: int):
        super().__init__()
        self.d_model = d_model
        self.n_waves = n_waves
        self.n_melody = max(4, min(32, n_waves // 4))

        self.to_drive = nn.Linear(d_model, 2 * self.n_melody)
        self.to_gate = nn.Linear(d_model, self.n_melody)

        init_freq = torch.linspace(0.03, 1.35, self.n_melody)
        init_decay = torch.linspace(0.94, 0.997, self.n_melody)
        self.raw_freq = nn.Parameter(_logit(init_freq / torch.pi))
        self.raw_decay = nn.Parameter(_logit((init_decay - 0.50) / 0.499))

        # Globalne oscylatory czytają też krótki opis lokalnej energii,
        # żeby synchronizacja zależała od tego, co dzieje się w kanałach.
        self.local_summary = nn.Linear(4, 2 * self.n_melody)

        # Melodia -> modulacja lokalnych fal: phase push + gain dla każdego kanału.
        self.to_sync = nn.Linear(2 * self.n_melody, 2 * n_waves)
        nn.init.zeros_(self.to_sync.weight)
        nn.init.zeros_(self.to_sync.bias)

        # Start mały = stabilny trening. Model sam może zwiększyć wpływ melodii.
        self.raw_phase_strength = nn.Parameter(torch.tensor(-3.5))
        self.raw_gain_strength = nn.Parameter(torch.tensor(-3.5))

    def frequencies(self) -> torch.Tensor:
        return torch.sigmoid(self.raw_freq) * torch.pi

    def decays(self) -> torch.Tensor:
        return 0.50 + 0.499 * torch.sigmoid(self.raw_decay)

    def initial_state(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        real = torch.zeros(batch_size, self.n_melody, device=device, dtype=dtype)
        imag = torch.zeros(batch_size, self.n_melody, device=device, dtype=dtype)
        return real, imag

    def step(
        self,
        x_t: torch.Tensor,
        local_real: torch.Tensor,
        local_imag: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
        input_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        melody_real, melody_imag = state
        dtype = x_t.dtype
        device = x_t.device

        freq = self.frequencies().to(device=device, dtype=dtype)[None, :]
        decay = self.decays().to(device=device, dtype=dtype)[None, :]
        cos_t = torch.cos(freq)
        sin_t = torch.sin(freq)

        # Globalna fala biegnie WZDŁUŻ czasu/sekwencji.
        next_real = decay * (melody_real * cos_t - melody_imag * sin_t)
        next_imag = decay * (melody_real * sin_t + melody_imag * cos_t)

        drive_r, drive_i = self.to_drive(x_t).chunk(2, dim=-1)
        gate = torch.sigmoid(self.to_gate(x_t))

        amp = torch.sqrt(local_real.pow(2) + local_imag.pow(2) + 1e-8)
        summary = torch.stack(
            [
                local_real.mean(dim=-1),
                local_imag.mean(dim=-1),
                amp.mean(dim=-1),
                amp.std(dim=-1, unbiased=False),
            ],
            dim=-1,
        )
        fb_r, fb_i = self.local_summary(summary).chunk(2, dim=-1)

        if input_mask is not None:
            gate = gate * input_mask
            drive_r = drive_r * input_mask
            drive_i = drive_i * input_mask
            fb_r = fb_r * input_mask
            fb_i = fb_i * input_mask

        melody_real = next_real + gate * drive_r + 0.10 * torch.tanh(fb_r)
        melody_imag = next_imag + gate * drive_i + 0.10 * torch.tanh(fb_i)

        melody_features = torch.cat([melody_real, melody_imag], dim=-1)
        phase_push, gain_push = self.to_sync(melody_features).chunk(2, dim=-1)

        phase_strength = torch.sigmoid(self.raw_phase_strength).to(dtype=dtype)
        gain_strength = torch.sigmoid(self.raw_gain_strength).to(dtype=dtype)

        # Wspólna melodia lekko przesuwa fazy lokalnych kanałów.
        phase_push = phase_strength * torch.tanh(phase_push)
        cos_p = torch.cos(phase_push)
        sin_p = torch.sin(phase_push)
        synced_real = local_real * cos_p - local_imag * sin_p
        synced_imag = local_real * sin_p + local_imag * cos_p

        # I lekko wzmacnia/osłabia kanały zgodne z melodią.
        gain = 1.0 + gain_strength * torch.tanh(gain_push)
        synced_real = synced_real * gain
        synced_imag = synced_imag * gain

        return synced_real, synced_imag, (melody_real, melody_imag), melody_features


class ResonantWaveMemory(nn.Module):
    """
    Rdzeń falowej pamięci.

    Każdy token/liczba jest impulsem, który pobudza zespolony stan falowy.
    Stan jest parą (real, imag), czyli ukrytym oscylatorem.

    W jednym kroku dzieje się:
        1. fala obraca fazę,
        2. fala wygasa,
        3. wejście dodaje impuls,
        4. fale mieszają się przez interferencję,
        5. fale konkurują o energię,
        6. globalne oscylatory melodii synchronizują kanały wzdłuż sekwencji,
        7. wolne fale przechowują długi kontekst.
    """

    def __init__(
        self,
        d_model: int,
        n_waves: int,
        dropout: float = 0.1,
        use_global_melody: bool = True,
        use_memory_decay: bool = True,
        use_slow_waves: bool = True,
        wave_core: str = "full",
    ):
        super().__init__()
        self.d_model = d_model
        self.n_waves = n_waves
        self.use_global_melody = use_global_melody
        self.use_memory_decay = use_memory_decay
        self.use_slow_waves = use_slow_waves
        if wave_core not in {"full", "linear"}:
            raise ValueError("wave_core musi być 'full' albo 'linear'")
        self.wave_core = wave_core

        self.to_drive = nn.Linear(d_model, 2 * n_waves)
        self.to_input_gate = nn.Linear(d_model, n_waves)

        # Token może lekko modulować częstotliwość/fazę i tłumienie.
        self.to_phase_shift = nn.Linear(d_model, n_waves)
        self.to_decay_shift = nn.Linear(d_model, n_waves)

        # Sprzężenie fal: startuje od zera, żeby model był stabilny na początku.
        self.interference = nn.Linear(2 * n_waves, 2 * n_waves, bias=False)
        nn.init.zeros_(self.interference.weight)

        self.to_out = nn.Linear(2 * n_waves, d_model)
        self.dropout = nn.Dropout(dropout)

        # Globalne oscylatory biegnące wzdłuż sekwencji: „melodia” synchronizująca kanały.
        self.melody = GlobalMelodyOscillators(d_model, n_waves)

        # Wewnętrzne, uczone siły — nie jako hiperparametry w configu.
        self.raw_interference_strength = nn.Parameter(torch.tensor(-4.0))
        self.raw_competition_strength = nn.Parameter(torch.tensor(-3.0))

        if use_slow_waves:
            # Długoterminowa pamięć: część fal jest wolna i bardzo słabo tłumiona.
            slow = max(1, n_waves // 4)
            fast = n_waves - slow

            slow_freq = torch.linspace(0.01, 0.25, slow)
            if fast > 0:
                fast_freq = torch.linspace(0.30, 2.50, fast)
                init_freq = torch.cat([slow_freq, fast_freq], dim=0)
            else:
                init_freq = slow_freq
        else:
            init_freq = torch.linspace(0.20, 2.50, n_waves)
        self.raw_freq = nn.Parameter(_logit(init_freq / torch.pi))

        if use_slow_waves:
            slow_decay = torch.linspace(0.992, 0.998, slow)
            if fast > 0:
                fast_decay = torch.linspace(0.82, 0.975, fast)
                init_decay = torch.cat([slow_decay, fast_decay], dim=0)
            else:
                init_decay = slow_decay
        else:
            init_decay = torch.linspace(0.82, 0.975, n_waves)
        self.raw_decay = nn.Parameter(_logit((init_decay - 0.50) / 0.499))

    def frequencies(self) -> torch.Tensor:
        # Zakres (0, pi).
        return torch.sigmoid(self.raw_freq) * torch.pi

    def decays(self) -> torch.Tensor:
        # Stabilne wygaszanie < 1.0.
        return 0.50 + 0.499 * torch.sigmoid(self.raw_decay)

    def _forward_linear(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Loop-free linear wave core:

            z_t = a * z_{t-1} + impulse_t

        gdzie a = decay * exp(i * freq). Cała sekwencja jest liczona jako
        stabilna causal convolution przez FFT, więc nie ma pętli po czasie.
        """
        bsz, time, _ = x.shape
        device, dtype = x.device, x.dtype

        if state is None:
            real0 = torch.zeros(bsz, self.n_waves, device=device, dtype=dtype)
            imag0 = torch.zeros(bsz, self.n_waves, device=device, dtype=dtype)
            melody_state = self.melody.initial_state(bsz, device, dtype)
        else:
            if len(state) == 2:
                real0, imag0 = state
                melody_state = self.melody.initial_state(bsz, device, dtype)
            else:
                real0, imag0, melody_real, melody_imag = state
                melody_state = (melody_real, melody_imag)

        base_freq = self.frequencies().to(device=device, dtype=dtype)
        base_decay = self.decays().to(device=device, dtype=dtype)

        drive_r, drive_i = self.to_drive(x).chunk(2, dim=-1)
        input_gate = torch.sigmoid(self.to_input_gate(x))
        impulse_r = input_gate * drive_r
        impulse_i = input_gate * drive_i

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(dtype=dtype)
            impulse_r = impulse_r * mask
            impulse_i = impulse_i * mask

        if self.use_memory_decay:
            decay = base_decay
        else:
            decay = torch.ones_like(base_decay)
        powers = torch.arange(time, device=device, dtype=dtype)
        decay_power = decay[:, None].pow(powers[None, :])
        phase_power = base_freq[:, None] * powers[None, :]
        kernel_r = decay_power * torch.cos(phase_power)
        kernel_i = decay_power * torch.sin(phase_power)

        impulse_r = impulse_r.transpose(1, 2)
        impulse_i = impulse_i.transpose(1, 2)
        weight_r = kernel_r.flip(dims=[-1]).unsqueeze(1)
        weight_i = kernel_i.flip(dims=[-1]).unsqueeze(1)

        pad = (time - 1, 0)
        conv_rr = F.conv1d(F.pad(impulse_r, pad), weight_r, groups=self.n_waves)
        conv_ii = F.conv1d(F.pad(impulse_i, pad), weight_i, groups=self.n_waves)
        conv_ri = F.conv1d(F.pad(impulse_r, pad), weight_i, groups=self.n_waves)
        conv_ir = F.conv1d(F.pad(impulse_i, pad), weight_r, groups=self.n_waves)
        real = conv_rr - conv_ii
        imag = conv_ri + conv_ir

        state_powers = powers + 1
        state_decay = decay[:, None].pow(state_powers[None, :])
        state_phase = base_freq[:, None] * state_powers[None, :]
        state_r = state_decay * torch.cos(state_phase)
        state_i = state_decay * torch.sin(state_phase)
        real = real + real0[:, :, None] * state_r[None, :, :] - imag0[:, :, None] * state_i[None, :, :]
        imag = imag + real0[:, :, None] * state_i[None, :, :] + imag0[:, :, None] * state_r[None, :, :]

        memory = torch.cat([real.transpose(1, 2), imag.transpose(1, 2)], dim=-1).to(dtype=dtype)
        y = self.dropout(self.to_out(memory))
        if attention_mask is not None:
            y = y * attention_mask[:, :, None].to(dtype=y.dtype)

        melody_real, melody_imag = melody_state
        return y, memory, (real[:, :, -1].to(dtype), imag[:, :, -1].to(dtype), melody_real, melody_imag)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...]]:
        """
        Args:
            x: [B, T, D]
            state: opcjonalny cache: real [B, W], imag [B, W]

        Returns:
            y: [B, T, D]
            memory: [B, T, 2W]
            new_state: ostatni stan falowy
        """
        if self.wave_core == "linear":
            return self._forward_linear(x, state=state, attention_mask=attention_mask)

        bsz, time, _ = x.shape
        device, dtype = x.device, x.dtype

        if state is None:
            real = torch.zeros(bsz, self.n_waves, device=device, dtype=dtype)
            imag = torch.zeros(bsz, self.n_waves, device=device, dtype=dtype)
            melody_state = self.melody.initial_state(bsz, device, dtype)
        else:
            # Wsteczna kompatybilność: stare cache miało tylko (real, imag).
            if len(state) == 2:
                real, imag = state
                melody_state = self.melody.initial_state(bsz, device, dtype)
            else:
                real, imag, melody_real, melody_imag = state
                melody_state = (melody_real, melody_imag)

        base_freq = self.frequencies().to(device=device, dtype=dtype)
        base_decay = self.decays().to(device=device, dtype=dtype)

        drive_r, drive_i = self.to_drive(x).chunk(2, dim=-1)
        input_gate = torch.sigmoid(self.to_input_gate(x))

        phase_shift = 0.25 * torch.tanh(self.to_phase_shift(x))
        decay_shift = 0.05 * torch.tanh(self.to_decay_shift(x))

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(-1).to(dtype=dtype)
            drive_r = drive_r * mask
            drive_i = drive_i * mask
            input_gate = input_gate * mask

        interference_strength = torch.sigmoid(self.raw_interference_strength)
        competition_strength = torch.sigmoid(self.raw_competition_strength)

        states = []
        for t in range(time):
            prev_real = real
            prev_imag = imag
            prev_melody_state = melody_state

            freq_t = (base_freq[None, :] + phase_shift[:, t]).clamp(1e-4, torch.pi - 1e-4)
            if self.use_memory_decay:
                decay_t = (base_decay[None, :] + decay_shift[:, t]).clamp(0.01, 0.999)
            else:
                decay_t = torch.ones_like(base_decay[None, :])

            cos_t = torch.cos(freq_t)
            sin_t = torch.sin(freq_t)

            # 1) obrót fazy + 2) wygaszenie pamięci
            next_real = decay_t * (real * cos_t - imag * sin_t)
            next_imag = decay_t * (real * sin_t + imag * cos_t)

            # 3) impuls wejściowy
            real = next_real + input_gate[:, t] * drive_r[:, t]
            imag = next_imag + input_gate[:, t] * drive_i[:, t]

            # 4) interferencja między falami
            coupled = self.interference(torch.cat([real, imag], dim=-1))
            coupled_r, coupled_i = coupled.chunk(2, dim=-1)
            real = real + interference_strength * torch.tanh(coupled_r)
            imag = imag + interference_strength * torch.tanh(coupled_i)

            # 5) miękka konkurencja amplitud
            amp = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)
            centered_amp = amp - amp.mean(dim=-1, keepdim=True)
            gain = 1.0 + competition_strength * torch.tanh(centered_amp)
            real = real * gain
            imag = imag * gain

            # 6) globalna melodia: oscylatory biegną wzdłuż czasu i synchronizują kanały.
            mask_t = None
            if attention_mask is not None:
                mask_t = attention_mask[:, t].to(dtype=dtype).unsqueeze(-1)
            if self.use_global_melody:
                real, imag, melody_state, _ = self.melody.step(
                    x_t=x[:, t],
                    local_real=real,
                    local_imag=imag,
                    state=melody_state,
                    input_mask=mask_t,
                )

            if mask_t is not None:
                real = mask_t * real + (1.0 - mask_t) * prev_real
                imag = mask_t * imag + (1.0 - mask_t) * prev_imag

                melody_real, melody_imag = melody_state
                prev_melody_real, prev_melody_imag = prev_melody_state
                melody_real = mask_t * melody_real + (1.0 - mask_t) * prev_melody_real
                melody_imag = mask_t * melody_imag + (1.0 - mask_t) * prev_melody_imag
                melody_state = (melody_real, melody_imag)

            states.append(torch.cat([real, imag], dim=-1))

        memory = torch.stack(states, dim=1)
        y = self.dropout(self.to_out(memory))
        if attention_mask is not None:
            y = y * attention_mask[:, :, None].to(dtype=y.dtype)
        melody_real, melody_imag = melody_state
        return y, memory, (real, imag, melody_real, melody_imag)


class FullResonantAttention(nn.Module):
    """
    Pełny mechanizm atencji rezonansowej.

    To nie jest już uproszczony pooling. Mamy komplet:
        Q = Wq x
        K = Wk x
        V = Wv x
        scores: [B, H, T, T]
        weights = softmax(scores)
        output = weights @ V

    Różnica względem klasycznego Transformer attention:
        scores = content_score + resonance_score

    content_score:
        klasyczne QK^T / sqrt(d_head)

    resonance_score:
        zgodność fazy query z fazą falowej pamięci key,
        zgodność częstotliwości,
        amplituda śladu pamięci.

    Dzięki temu token wybiera nie tylko podobne wektory, ale też stany,
    które z nim współbrzmią dynamicznie.
    """

    def __init__(
        self,
        d_model: int,
        n_waves: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_resonance_attention: bool = True,
        attention_mode: str = "mixed",
        init_content_scale: float = 1.0,
        init_resonance_scale: float = 1.0,
        normalize_resonance_scores: bool = True,
    ):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model musi być podzielne przez n_heads")
        if n_waves % n_heads != 0:
            raise ValueError("n_waves musi być podzielne przez n_heads")

        self.d_model = d_model
        self.n_waves = n_waves
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.waves_per_head = n_waves // n_heads
        self.use_resonance_attention = use_resonance_attention
        self.attention_mode = attention_mode
        self.normalize_resonance_scores = normalize_resonance_scores

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        # Mapujemy Q/K na fazy i częstotliwości użyte w rezonansie.
        # To są małe projekcje per-head, współdzielone przez głowy.
        self.q_to_phase = nn.Linear(self.head_dim, self.waves_per_head)
        self.q_to_freq = nn.Linear(self.head_dim, self.waves_per_head)
        self.k_to_phase_bias = nn.Linear(self.head_dim, self.waves_per_head)
        self.k_to_freq_bias = nn.Linear(self.head_dim, self.waves_per_head)

        self.attn_dropout = nn.Dropout(dropout)
        self.out_dropout = nn.Dropout(dropout)

        # Uczone mieszanie klasycznego attention i rezonansu.
        # To nie jest pokrętło użytkownika — model sam uczy się proporcji.
        self.content_log_scale = nn.Parameter(torch.log(torch.tensor(max(init_content_scale, 1e-4))))
        self.resonance_log_scale = nn.Parameter(torch.log(torch.tensor(max(init_resonance_scale, 1e-4))))
        self.freq_temperature = nn.Parameter(torch.tensor(0.75))

    def _wave_features(
        self,
        memory: torch.Tensor,
        base_freq: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            memory: [B, T, 2W]
            base_freq: [W]

        Returns:
            phase: [B, H, T, Wh]
            amp: [B, H, T, Wh]
            freq: [1, H, 1, Wh]
        """
        bsz, time, _ = memory.shape
        real, imag = memory.chunk(2, dim=-1)

        real = real.view(bsz, time, self.n_heads, self.waves_per_head).transpose(1, 2)
        imag = imag.view(bsz, time, self.n_heads, self.waves_per_head).transpose(1, 2)

        phase = torch.atan2(imag, real)
        amp = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)

        freq = base_freq.view(self.n_heads, self.waves_per_head)
        freq = freq[None, :, None, :]
        return phase, amp, freq

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        base_freq: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
        return_weights: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [B, T, D]
            memory: [B, T, 2W]
            base_freq: [W]
            attention_mask: [B, T], gdzie 1 = token prawdziwy, 0 = padding
            causal: maskuje przyszłość dla language modelingu

        Returns:
            y: [B, T, D]
            opcjonalnie weights: [B, H, T, T]
        """
        bsz, time, _ = x.shape
        dtype = x.dtype

        q = _split_heads(self.q_proj(x), self.n_heads)
        k = _split_heads(self.k_proj(x), self.n_heads)
        v = _split_heads(self.v_proj(x), self.n_heads)

        # Klasyczny pełny attention score.
        content_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        valid_mask = torch.ones(bsz, 1, time, time, device=x.device, dtype=torch.bool)
        if attention_mask is not None:
            key_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
            valid_mask = valid_mask & key_mask
        if causal:
            causal_mask = torch.tril(torch.ones(time, time, device=x.device, dtype=torch.bool))
            valid_mask = valid_mask & causal_mask[None, None, :, :]

        content_scale = torch.exp(self.content_log_scale).to(dtype=dtype)
        resonance_scale = torch.exp(self.resonance_log_scale).to(dtype=dtype)

        if (not self.use_resonance_attention) or self.attention_mode == "content_only":
            scores = content_scale * content_scores
        else:
            # Rezonansowy score z falowej pamięci.
            mem_phase, mem_amp, mem_freq = self._wave_features(
                memory=memory,
                base_freq=base_freq.to(device=x.device, dtype=dtype),
            )

            q_phase = self.q_to_phase(q)
            q_freq = torch.sigmoid(self.q_to_freq(q)) * torch.pi

            # Klucz może modulować odczytaną fazę/częstotliwość pamięci.
            # To daje pełniejsze K w rezonansie, a nie tylko surową pamięć falową.
            k_phase = mem_phase + 0.25 * torch.tanh(self.k_to_phase_bias(k))
            k_freq = (mem_freq + 0.25 * torch.tanh(self.k_to_freq_bias(k))).clamp(1e-4, torch.pi - 1e-4)

            # [B, H, query_T, key_T, Wh]
            phase_match = torch.cos(q_phase[:, :, :, None, :] - k_phase[:, :, None, :, :])
            temperature = F.softplus(self.freq_temperature).to(dtype=dtype) + 1e-4
            freq_match = torch.exp(-torch.abs(q_freq[:, :, :, None, :] - k_freq[:, :, None, :, :]) / temperature)
            amp_weight = torch.log1p(mem_amp)[:, :, None, :, :]

            resonance_scores = (phase_match * freq_match * amp_weight).mean(dim=-1)
            resonance_scores = resonance_scores / (self.waves_per_head ** 0.5)
            if self.normalize_resonance_scores:
                resonance_scores = _masked_standardize(resonance_scores, valid_mask)

            if self.attention_mode == "resonance_only":
                scores = resonance_scale * resonance_scores
            else:
                scores = content_scale * content_scores + resonance_scale * resonance_scores

        weights = _masked_softmax(scores, valid_mask, dim=-1)
        weights = self.attn_dropout(weights)

        context = torch.matmul(weights, v)
        y = _merge_heads(context)
        y = self.out_dropout(self.out_proj(y))
        if attention_mask is not None:
            y = y * attention_mask[:, :, None].to(dtype=y.dtype)

        if return_weights:
            return y, weights
        return y


# Alias, żeby stary import `ResonanceSelection` nadal działał.
ResonanceSelection = FullResonantAttention


class ResonantBlock(nn.Module):
    """Jeden blok: pamięć falowa + pełna atencja rezonansowa + MLP."""

    def __init__(
        self,
        d_model: int,
        n_waves: int,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_global_melody: bool = True,
        use_resonance_attention: bool = True,
        use_memory_decay: bool = True,
        use_slow_waves: bool = True,
        wave_core: str = "full",
        attention_mode: str = "mixed",
        init_content_scale: float = 1.0,
        init_resonance_scale: float = 1.0,
        normalize_resonance_scores: bool = True,
    ):
        super().__init__()
        self.norm_wave = nn.LayerNorm(d_model)
        self.wave = ResonantWaveMemory(
            d_model,
            n_waves,
            dropout,
            use_global_melody=use_global_melody,
            use_memory_decay=use_memory_decay,
            use_slow_waves=use_slow_waves,
            wave_core=wave_core,
        )

        self.norm_attn = nn.LayerNorm(d_model)
        self.attn = FullResonantAttention(
            d_model,
            n_waves,
            n_heads,
            dropout,
            use_resonance_attention=use_resonance_attention,
            attention_mode=attention_mode,
            init_content_scale=init_content_scale,
            init_resonance_scale=init_resonance_scale,
            normalize_resonance_scores=normalize_resonance_scores,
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
        state: Optional[Tuple[torch.Tensor, ...]] = None,
        causal: bool = False,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], Optional[torch.Tensor], torch.Tensor]:
        wave_y, memory, new_state = self.wave(self.norm_wave(x), state=state, attention_mask=attention_mask)
        x = x + wave_y

        if return_weights:
            attn_y, weights = self.attn(
                self.norm_attn(x),
                memory=memory,
                base_freq=self.wave.frequencies(),
                attention_mask=attention_mask,
                causal=causal,
                return_weights=True,
            )
        else:
            attn_y = self.attn(
                self.norm_attn(x),
                memory=memory,
                base_freq=self.wave.frequencies(),
                attention_mask=attention_mask,
                causal=causal,
                return_weights=False,
            )
            weights = None

        x = x + attn_y
        x = x + self.ff(self.norm_ff(x))
        if attention_mask is not None:
            x = x * attention_mask[:, :, None].to(dtype=x.dtype)
        return x, new_state, weights, memory


class ResonantBackbone(nn.Module):
    def __init__(self, config: ResonantConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_len, config.d_model)
        self.dropout = nn.Dropout(config.dropout)

        self.layers = nn.ModuleList([
            ResonantBlock(
                d_model=config.d_model,
                n_waves=config.n_waves,
                n_heads=config.n_heads,
                dropout=config.dropout,
                use_global_melody=config.use_global_melody,
                use_resonance_attention=config.use_resonance_attention,
                use_memory_decay=config.use_memory_decay,
                use_slow_waves=config.use_slow_waves,
                wave_core=config.wave_core,
                attention_mode=config.attention_mode,
                init_content_scale=config.init_content_scale,
                init_resonance_scale=config.init_resonance_scale,
                normalize_resonance_scores=config.normalize_resonance_scores,
            )
            for _ in range(config.n_layers)
        ])
        self.norm = nn.LayerNorm(config.d_model)

        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
        return_memory: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, List[torch.Tensor]] | Tuple[torch.Tensor, List[torch.Tensor], torch.Tensor]:
        bsz, time = input_ids.shape
        if time > self.config.max_len:
            raise ValueError(f"Sequence length {time} > max_len {self.config.max_len}")

        pos = torch.arange(time, device=input_ids.device).unsqueeze(0).expand(bsz, time)
        x = self.token_emb(input_ids) + self.pos_emb(pos)
        x = self.dropout(x)

        all_weights: List[torch.Tensor] = []
        wave_memory: Optional[torch.Tensor] = None
        for layer in self.layers:
            x, _, weights, memory = layer(
                x,
                attention_mask=attention_mask,
                causal=self.config.causal,
                return_weights=return_weights,
            )
            wave_memory = memory
            if return_weights and weights is not None:
                all_weights.append(weights)

        x = self.norm(x)
        if return_weights and return_memory:
            if wave_memory is None:
                raise RuntimeError("Backbone has no wave memory because it has no layers")
            return x, all_weights, wave_memory
        if return_weights:
            return x, all_weights
        if return_memory:
            if wave_memory is None:
                raise RuntimeError("Backbone has no wave memory because it has no layers")
            return x, [], wave_memory
        return x


class ResonantReasoningReadout(nn.Module):
    """
    Wielokrotny odczyt: stan hipotezy rezonuje z falową pamięcią tokenów.

    Każdy krok wraca do wave_memory [B, T, 2W], wybiera pasujące tokeny przez
    zgodność fazy/częstotliwości/amplitudy, czyta context z sequence_states
    i aktualizuje thought.
    """

    def __init__(
        self,
        d_model: int,
        n_waves: int,
        dropout: float = 0.1,
        normalize_scores: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_waves = n_waves
        self.normalize_scores = normalize_scores

        self.reason_query = nn.Parameter(torch.zeros(d_model))
        self.to_phase = nn.Linear(d_model, n_waves)
        self.to_freq = nn.Linear(d_model, n_waves)
        self.context_gate = nn.Linear(2 * d_model, d_model)
        self.reason_cell = nn.GRUCell(d_model, d_model)
        self.reason_ff = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )
        self.reason_norm = nn.LayerNorm(d_model)
        self.score_scale = nn.Parameter(torch.tensor(1.0))

    def _resonance_scores(
        self,
        thought: torch.Tensor,
        wave_memory: torch.Tensor,
        base_freq: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dtype = thought.dtype
        real, imag = wave_memory.chunk(2, dim=-1)
        phase = torch.atan2(imag, real)
        amp = torch.sqrt(real.pow(2) + imag.pow(2) + 1e-8)

        query_phase = self.to_phase(thought)
        query_freq = torch.sigmoid(self.to_freq(thought)) * torch.pi
        memory_freq = base_freq.to(device=thought.device, dtype=dtype)[None, None, :]

        phase_match = torch.cos(query_phase[:, None, :] - phase)
        temperature = F.softplus(self.score_scale).to(dtype=dtype) + 1e-4
        freq_match = torch.exp(-torch.abs(query_freq[:, None, :] - memory_freq) / temperature)
        amp_weight = torch.log1p(amp)

        scores = (phase_match * freq_match * amp_weight).mean(dim=-1)
        scores = scores / (self.n_waves ** 0.5)

        if attention_mask is not None and self.normalize_scores:
            valid_mask = attention_mask[:, None, None, :].to(dtype=torch.bool)
            scores = _masked_standardize(scores[:, None, None, :], valid_mask)[:, 0, 0, :]
        return scores

    def forward(
        self,
        initial_thought: torch.Tensor,
        sequence_states: torch.Tensor,
        wave_memory: torch.Tensor,
        base_freq: torch.Tensor,
        steps: int,
        attention_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        thought = initial_thought + self.reason_query.unsqueeze(0)
        all_weights: List[torch.Tensor] = []

        for _ in range(steps):
            scores = self._resonance_scores(
                thought=thought,
                wave_memory=wave_memory,
                base_freq=base_freq,
                attention_mask=attention_mask,
            )
            if attention_mask is None:
                valid_mask = torch.ones_like(scores, dtype=torch.bool)
            else:
                valid_mask = attention_mask.to(dtype=torch.bool)
            weights = _masked_softmax(scores, valid_mask, dim=-1)
            context = torch.bmm(weights.unsqueeze(1), sequence_states).squeeze(1)

            gate = torch.sigmoid(self.context_gate(torch.cat([thought, context], dim=-1)))
            context = gate * context + (1.0 - gate) * thought
            thought = self.reason_cell(context, thought)
            thought = thought + self.reason_ff(thought)

            if return_weights:
                all_weights.append(weights)

        thought = self.reason_norm(thought)
        if return_weights:
            if all_weights:
                return thought, torch.stack(all_weights, dim=1)
            empty = thought.new_zeros(thought.size(0), 0, sequence_states.size(1))
            return thought, empty
        return thought


class ResonantClassifier(nn.Module):
    """Klasyfikator sekwencji / tekstu."""

    def __init__(self, config: ResonantConfig):
        super().__init__()
        self.config = config
        self.backbone = ResonantBackbone(config)
        self.reason_readout = ResonantReasoningReadout(
            d_model=config.d_model,
            n_waves=config.n_waves,
            dropout=config.dropout,
            normalize_scores=config.normalize_resonance_scores,
        )
        self.head = nn.Linear(config.d_model, config.num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ) -> Dict[str, Any]:
        if return_weights:
            x, weights, wave_memory = self.backbone(
                input_ids,
                attention_mask,
                return_weights=True,
                return_memory=True,
            )
        else:
            x, _, wave_memory = self.backbone(
                input_ids,
                attention_mask,
                return_weights=False,
                return_memory=True,
            )
            weights = None

        if self.config.pooling == "last" and attention_mask is not None:
            last_idx = attention_mask.long().sum(dim=1).clamp_min(1) - 1
            pooled = x[torch.arange(x.size(0), device=x.device), last_idx]
        elif self.config.pooling == "last":
            pooled = x[:, -1]
        elif attention_mask is None:
            pooled = x.mean(dim=1)
        else:
            mask = attention_mask.unsqueeze(-1).to(dtype=x.dtype)
            pooled = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)

        if self.config.reasoning_steps > 0:
            base_freq = self.backbone.layers[-1].wave.frequencies()
            if return_weights:
                hidden, reasoning_weights = self.reason_readout(
                    initial_thought=pooled,
                    sequence_states=x,
                    wave_memory=wave_memory,
                    base_freq=base_freq,
                    steps=self.config.reasoning_steps,
                    attention_mask=attention_mask,
                    return_weights=True,
                )
            else:
                hidden = self.reason_readout(
                    initial_thought=pooled,
                    sequence_states=x,
                    wave_memory=wave_memory,
                    base_freq=base_freq,
                    steps=self.config.reasoning_steps,
                    attention_mask=attention_mask,
                    return_weights=False,
                )
                reasoning_weights = None
        else:
            hidden = self.reason_readout.reason_norm(pooled)
            reasoning_weights = None

        logits = self.head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits, labels)

        out: Dict[str, Any] = {"loss": loss, "logits": logits}
        if return_weights:
            out["weights"] = weights
            out["reasoning_weights"] = reasoning_weights
        return out


class ResonantLanguageModel(nn.Module):
    """Minimalny causal language model."""

    def __init__(self, config: ResonantConfig):
        super().__init__()
        config = replace(config, causal=True)
        self.config = config
        self.backbone = ResonantBackbone(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.backbone.token_emb.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ) -> Dict[str, Any]:
        if return_weights:
            x, weights = self.backbone(input_ids, attention_mask, return_weights=True)
        else:
            x = self.backbone(input_ids, attention_mask, return_weights=False)
            weights = None

        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            target_labels = labels
            if attention_mask is not None:
                target_labels = target_labels.masked_fill(attention_mask == 0, -100)
            loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                target_labels[:, 1:].contiguous().view(-1),
                ignore_index=-100,
            )

        out: Dict[str, Any] = {"loss": loss, "logits": logits}
        if return_weights:
            out["weights"] = weights
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        eos_token_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Proste autoregresywne generowanie.

        Na razie recomputuje pełny kontekst przy każdym tokenie; to jest wolniejsze
        od KV-cache, ale dobre jako poprawny punkt startowy do treningu/prototypu.
        """
        if max_new_tokens <= 0:
            return input_ids

        was_training = self.training
        self.eval()

        generated = input_ids
        if attention_mask is None:
            attention_mask = torch.ones_like(generated)

        finished = torch.zeros(generated.size(0), device=generated.device, dtype=torch.bool)
        for _ in range(max_new_tokens):
            if generated.size(1) > self.config.max_len:
                model_input = generated[:, -self.config.max_len :]
                model_mask = attention_mask[:, -self.config.max_len :]
            else:
                model_input = generated
                model_mask = attention_mask

            logits = self(model_input, attention_mask=model_mask)["logits"][:, -1, :]
            if temperature <= 0:
                next_token = logits.argmax(dim=-1)
            else:
                logits = logits / max(temperature, 1e-6)
                if top_k is not None and top_k > 0:
                    values, _ = torch.topk(logits, min(top_k, logits.size(-1)), dim=-1)
                    logits = logits.masked_fill(logits < values[:, -1, None], torch.finfo(logits.dtype).min)
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)

            if eos_token_id is not None:
                eos = torch.full_like(next_token, eos_token_id)
                next_token = torch.where(finished, eos, next_token)
                finished = finished | (next_token == eos_token_id)

            generated = torch.cat([generated, next_token[:, None]], dim=1)
            next_mask = (~finished).to(dtype=attention_mask.dtype)
            attention_mask = torch.cat([attention_mask, next_mask[:, None]], dim=1)

            if eos_token_id is not None and bool(finished.all()):
                break

        if was_training:
            self.train()
        return generated


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(0)

    cfg = ResonantConfig(
        vocab_size=1000,
        num_classes=3,
        d_model=64,
        n_waves=32,
        n_heads=4,
        n_layers=2,
        max_len=128,
        dropout=0.1,
    )

    model = ResonantClassifier(cfg)
    input_ids = torch.randint(0, cfg.vocab_size, (4, 40))
    attention_mask = torch.ones_like(input_ids)
    labels = torch.randint(0, cfg.num_classes, (4,))

    out = model(input_ids, attention_mask, labels=labels, return_weights=True)
    assert out["loss"] is not None
    out["loss"].backward()

    n_params = sum(p.numel() for p in model.parameters())
    print("logits:", tuple(out["logits"].shape))
    print("loss:", float(out["loss"].detach()))
    print("layers of weights:", len(out["weights"]))
    print("weights[0]:", tuple(out["weights"][0].shape))
    print("params:", n_params)

    lm_cfg = ResonantConfig(
        vocab_size=1000,
        d_model=64,
        n_waves=32,
        n_heads=4,
        n_layers=1,
        max_len=128,
        causal=True,
    )
    lm = ResonantLanguageModel(lm_cfg)
    lm_out = lm(input_ids, attention_mask, labels=input_ids, return_weights=True)
    assert lm_out["loss"] is not None
    lm_out["loss"].backward()
    print("lm logits:", tuple(lm_out["logits"].shape))
    print("lm loss:", float(lm_out["loss"].detach()))
    generated = lm.generate(input_ids[:1, :8], max_new_tokens=4, temperature=0.0)
    print("generated:", tuple(generated.shape))
