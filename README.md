# Dynamic Wave Network

Suggested repository name: `dynamic-wave-network`

`model_wave.py` contains a compact PyTorch implementation of an attention-free sequence model based on complex-valued dynamic waves. Each token creates an input impulse that updates a bank of learned real/imaginary wave states. The model then reads those wave states into a standard hidden representation for classification or causal language modeling.

## What This Project Contains

- `model_wave.py` - the Dynamic Wave model implementation.
- `train_babi.py` - supervised training script for bAbI question-answering experiments.
- `configs/babi_qa1_wave_10k.yml` - example configuration for training the wave model on bAbI QA1.
- `requirements.txt` - Python dependencies.
- `model.py` - implementation of the resonant Transformer variant with resonance attention.
- `baselines.py` - recurrent and standard Transformer baselines used for comparison.

## Model Idea

The core update treats every input as an impulse into a complex-valued wave state:

```text
z_t = decay * exp(i * freq) * z_{t-1} + impulse_t
```

where `z_t = real + i * imag`. The learned wave bank has a continuous spectrum of frequencies and decay rates, so different channels naturally carry different memory scales. The implementation intentionally avoids attention, resonance readout, and re-injection so the basic dynamic-wave mechanism stays easy to inspect.

For the attention-based variant, see `model.py`. That file contains the resonant Transformer implementation, including resonance attention that augments token interactions with wave-derived resonance signals.

## `model_wave.py` Step By Step

This file implements the minimal Dynamic Wave model. It is intentionally simpler than the resonant Transformer in `model.py`: it does not use self-attention, resonance attention, or iterative reasoning readout. Its job is to test whether a sequence can be represented by evolving wave states alone.

### 1. Configuration

`DynamicWaveConfig` stores the model hyperparameters:

- `vocab_size` - number of input tokens.
- `num_classes` - number of output classes for classification.
- `d_model` - hidden representation width.
- `n_waves` - number of complex wave channels.
- `n_layers` - number of stacked wave blocks.
- `max_len` - maximum supported sequence length.
- `dropout` - dropout probability.
- `pooling` - either `mean` or `last` for sequence classification.

The config validates these values immediately, so invalid model sizes fail early with clear errors.

### 2. Wave Initialization

The helper functions `_init_frequencies` and `_init_decays` create a continuous wave spectrum:

- `_init_frequencies(n_waves)` initializes channels from slow phase rotation to fast phase rotation.
- `_init_decays(n_waves)` initializes channels from longer memory to shorter memory.

These values are only starting points. The model stores them as learnable parameters:

- `raw_freq` is transformed with `sigmoid` into the range `(0, pi)`.
- `raw_decay` is transformed with `sigmoid` into the range `(0.50, 0.999)`.

This gives the model many memory scales without manually separating waves into fixed slow and fast groups.

### 3. Pooling Helpers

Two helper functions prepare sequence representations for classification:

- `_masked_mean(x, mask)` averages only real tokens and ignores padding.
- `_last_valid_token(x, mask)` selects the last non-padding token.

The classifier chooses between them through `config.pooling`.

### 4. DynamicWaveCore

`DynamicWaveCore` is the main mechanism. It receives hidden states shaped `[B, T, d_input]` and maintains two wave tensors:

```text
real: [B, n_waves]
imag: [B, n_waves]
```

Together they represent a complex state:

```text
z = real + i * imag
```

For every token position `t`, the core performs five steps.

First, it computes token-dependent dynamics:

- `to_impulse(x)` produces real and imaginary input impulses.
- `to_gate(x)` decides how strongly the current token enters each wave.
- `to_phase_shift(x)` lets the token slightly change wave frequency.
- `to_decay_shift(x)` lets the token slightly change memory decay.

Second, it rotates and decays the previous wave state:

```text
next_real = decay * (real * cos(freq) - imag * sin(freq))
next_imag = decay * (real * sin(freq) + imag * cos(freq))
```

This is the complex multiplication equivalent of:

```text
z_t = decay * exp(i * freq) * z_{t-1}
```

Third, it adds the current input impulse:

```text
real = next_real + gate * impulse_real
imag = next_imag + gate * impulse_imag
```

Fourth, it applies low-rank interference between waves. The concatenated wave state `[real, imag]` is projected down, passed through `tanh`, projected back up, and added with a small learned strength. This lets wave channels exchange information without using a full expensive `Linear(2W -> 2W)` matrix.

Fifth, it applies soft amplitude competition. The model computes each wave amplitude:

```text
amp = sqrt(real^2 + imag^2)
```

Then it compares each amplitude against the mean amplitude and uses a bounded gain. Stronger waves can be slightly emphasized and weaker waves slightly reduced, while the update stays stable.

If `attention_mask` is provided, padding tokens are prevented from changing the wave state. This is important because padded positions should not create memory.

The core returns:

- `y: [B, T, d_model]` - wave states projected back into hidden model space.
- `memory: [B, T, 2W]` - the full real/imag wave memory for every token.
- `new_state` - the final `(real, imag)` state, useful for streaming or continuation.

### 5. DynamicWaveBlock

`DynamicWaveBlock` wraps the core in a Transformer-like residual block, but without attention:

1. Normalize input with `LayerNorm`.
2. Run `DynamicWaveCore`.
3. Add the wave output as a residual connection.
4. Run a local feed-forward MLP.
5. Add the MLP output as another residual connection.
6. Reapply the padding mask if needed.

So each block has the familiar shape:

```text
x = x + wave(LayerNorm(x))
x = x + mlp(LayerNorm(x))
```

The difference is that `wave(...)` replaces self-attention.

### 6. DynamicWaveBackbone

`DynamicWaveBackbone` turns token ids into contextual sequence states:

1. Look up token embeddings with `token_emb`.
2. Add learned positional embeddings with `pos_emb`.
3. Apply dropout.
4. Pass the sequence through `n_layers` wave blocks.
5. Apply final `LayerNorm`.
6. Optionally return wave memories and final states from every layer.

Although the wave state already evolves over time, positional embeddings are still included because they help small models learn faster and distinguish early positions from later positions.

### 7. DynamicWaveClassifier

`DynamicWaveClassifier` uses the backbone for supervised sequence classification:

1. Run `DynamicWaveBackbone`.
2. Pool the sequence with either `last` or `mean`.
3. Project the pooled vector through a linear classification head.
4. If labels are provided, compute cross-entropy loss.

The output dictionary contains:

- `loss` when labels are provided,
- `logits` always,
- `memories` and `states` when `return_memory=True`.

This is the model used by `train_babi.py` when the config has:

```yaml
model:
  kind: wave
```

### 8. DynamicWaveLanguageModel

`DynamicWaveLanguageModel` reuses the same backbone for causal language modeling:

1. Run the wave backbone over input tokens from left to right.
2. Project every hidden state to vocabulary logits.
3. Tie the LM head weights to the token embedding matrix.
4. Compute next-token loss by shifting logits and labels.

Because there is no attention, the model has no direct path to future tokens. `logits[t]` depends only on the wave state after processing positions up to `t`.

### 9. Wave Memory Diagnostics

`inspect_wave_memory(memory)` checks whether the waves are active and numerically stable. It reports:

- mean amplitude,
- amplitude standard deviation,
- maximum amplitude,
- number of nearly dead waves,
- number of active waves.

This is useful after a smoke test or training run because it quickly shows whether the wave bank is doing something meaningful or collapsing.

### 10. Smoke Test

The `if __name__ == "__main__"` block creates:

- a small `DynamicWaveClassifier`,
- a small `DynamicWaveLanguageModel`,
- random input tensors,
- forward and backward passes,
- printed losses, logits shapes, parameter counts, and wave-memory stats.

That makes `python model_wave.py` a quick sanity check for the implementation.

## Main Components

- `DynamicWaveConfig` defines model size, number of waves, number of layers, maximum sequence length, dropout, and pooling mode.
- `DynamicWaveCore` updates the real/imaginary wave state over time.
- `DynamicWaveBlock` combines the wave core with residual connections and a local MLP.
- `DynamicWaveBackbone` stacks wave blocks over token and position embeddings.
- `DynamicWaveClassifier` adds a classification head for supervised sequence tasks.
- `DynamicWaveLanguageModel` adds a tied language-modeling head for causal LM experiments.
- `inspect_wave_memory` reports simple amplitude statistics for debugging active and dead waves.

## Installation

Use Python 3.10 or newer. A virtual environment is recommended:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Quick Sanity Check

Run the standalone model smoke test:

```bash
python model_wave.py
```

This creates a small classifier and language model, runs forward and backward passes, and prints tensor shapes, losses, parameter counts, and wave-memory diagnostics.

## Train on bAbI QA1

The included wave-model config is:

```bash
python train_babi.py --config configs/babi_qa1_wave_10k.yml
```

The script loads the bAbI dataset, builds a vocabulary, trains the selected model, evaluates it, and writes artifacts under `runs/babi_qa1_wave_10k/`.

## Configuration Notes

The most important options in `configs/babi_qa1_wave_10k.yml` are:

- `model.kind: wave` selects `DynamicWaveClassifier`.
- `model.d_model` controls hidden width.
- `model.n_waves` controls the number of complex wave channels.
- `model.n_layers` controls the number of stacked wave blocks.
- `dataset.max_len` sets the sequence limit used by the model.
- `model.pooling: last` uses the final valid token representation for classification.

## Outputs

Training writes:

- `best.pt` - best checkpoint by test accuracy.
- `vocab.json` - token vocabulary.
- `answers.json` - answer label mapping.
- `resolved_config.json` - full resolved training and model metadata.

These artifacts are ignored by Git because they can become large and are generated locally.

## Future Work

`model_wave.py` includes implementation notes for three possible extensions:

- resonance readout over stored wave memory,
- re-injection of dominant wave patterns back into the state,
- wave-based or hybrid attention over previous positions.

Those ideas are deliberately left out of the minimal version so the current model remains small, stable, and easy to compare against baselines.
