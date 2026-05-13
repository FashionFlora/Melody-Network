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
