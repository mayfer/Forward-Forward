# Forward-Forward MNIST with Harmonicity and Audio Activations

This repository implements a Forward-Forward (FF) model on MNIST and includes:
- A harmonicity-based goodness signal in the FF objective.
- Epoch-by-epoch checkpoint saving during training.
- A standalone tool to synthesize and play audio directly from hidden-layer activations for any input image.

## Setup

Create a conda environment and install dependencies:

```
conda env create -f environment.yml
conda activate ff-audio
```

Alternatively, install via pip (CPU only example):

```
pip install torch torchvision hydra-core omegaconf numpy pillow simpleaudio
```

## Data

MNIST is automatically downloaded to `datasets/` by torchvision.

## Train

```
python main.py
```

The training run directory is managed by Hydra (default: `logs/`). Checkpoints are saved after every epoch into `logs/checkpoints/` for that run, e.g.:

```
logs/checkpoints/epoch_000.pt
logs/checkpoints/epoch_001.pt
...
```

You can adjust configuration via `config.yaml` (e.g., device, learning rates, etc.).

## Validate / Test

Validation is invoked during training based on `training.val_idx`. You can also test after training via:

```
python main.py training.final_test=True
```

## Audio from Activations

The `activations.py` script loads a checkpoint and an image, runs it through the model to obtain hidden-layer activations, and synthesizes audio where:
- Weight index 0 -> 20 Hz, 1 -> 21 Hz, etc.
- ReLU activation at each index is the amplitude at that frequency.
- Output audio is amplitude-compressed and normalized to avoid clipping.

Usage:

```
python activations.py \
  --checkpoint logs/checkpoints/epoch_099.pt \
  --image path/to/your_image.png \
  --layer 2 \
  --duration 2.0 \
  --samplerate 44100
```

Notes:
- The image will be converted to grayscale and resized to 28x28.
- The script embeds a uniform label in the top-left 10 pixels of the first row, mirroring the model’s neutral input convention.
- A WAV file is saved next to the checkpoint under `logs/checkpoints/audio/`, with a filename indicating the image, checkpoint, and layer used.
- Audio is played automatically using `simpleaudio`. Disable playback with `--no-play`.

## Acknowledgments

This project uses PyTorch, Hydra, and torchvision. See LICENSE for details.