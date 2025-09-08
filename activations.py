"""
Play (and save) the sound implied by layer activations as a sum of sines.

Usage:
    python activations.py --image path/to/image.png --checkpoint checkpoints/model_epoch_0099.pt \
        --layer 1 --topk 40 --duration 2.0 --sr 22050 --device cpu

Notes:
- Uses the model's harmonic frequency grid (same as training).
- Builds a neutral sample (uniform label encoding) from the provided image.
- Saves a WAV file 'activations.wav' in the current directory and attempts playback via simpleaudio.
"""

import argparse
import os
import math
import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

import simpleaudio as sa  # playback

from src.ff_model import FF_model
from src import utils


def load_image_as_tensor(path, device):
    img = Image.open(path).convert("L").resize((28, 28))
    arr = np.asarray(img, dtype=np.float32) / 255.0  # (28,28)
    t = torch.from_numpy(arr)[None, None, :, :]  # (1,1,28,28)
    t = t.to(device)
    return t


def build_neutral_sample(x, num_classes=10):
    """
    Set first 10 pixels of first row to uniform label, mirroring training.
    x: (B=1,1,28,28)
    """
    x = x.clone()
    uniform = torch.ones(num_classes, device=x.device, dtype=x.dtype) / num_classes
    x[:, :, 0, :num_classes] = uniform.view(1, 1, -1)
    return x


def get_layer_activation(model: FF_model, x: torch.Tensor, layer_idx: int):
    """
    Run a neutral sample through the network and capture post-activation at the chosen layer,
    with the same per-layer normalization as during training.
    Returns: (N,) activation vector and the per-layer log2 frequency grid as a numpy array of Hz.
    """
    z = x.reshape(x.shape[0], -1)
    z = model._layer_norm(z)

    log2_fmin = model.log2_fmin
    log2_fmax = model.log2_fmax

    # Reconstruct the same log-frequency grid used in that layer
    width = model.num_channels[layer_idx]
    log2_grid = torch.linspace(log2_fmin, log2_fmax, steps=width, device=z.device)
    freq_hz = (2.0 ** log2_grid).detach().cpu().numpy()

    with torch.no_grad():
        for idx, layer in enumerate(model.model):
            z = layer(z)
            z = model.act_fn.apply(z)
            z = model._layer_norm(z)
            if idx == layer_idx:
                # Use post-activation amplitudes directly
                a = z[0].detach().cpu().numpy()  # (width,)
                return a, freq_hz

    raise ValueError(f"Layer index {layer_idx} out of range.")


def synthesize_sines(freqs_hz, amps, sr=22050, duration=2.0, topk=40):
    """
    Synthesize a sum of sines with given frequencies (Hz) and amplitudes.
    To avoid CPU overload, keep only top-K amplitudes by magnitude.
    Returns float32 waveform in [-1,1].
    """
    assert len(freqs_hz) == len(amps)
    N = len(amps)

    # pick top-k amplitudes
    if topk > 0 and topk < N:
        idx = np.argsort(-amps)[:topk]
        freqs_hz = freqs_hz[idx]
        amps = amps[idx]

    # normalize amplitudes
    if np.max(amps) > 0:
        amps = amps / (np.max(amps) + 1e-8)

    t = np.linspace(0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    # Sum sines
    phase = 2.0 * np.pi * freqs_hz[:, None] * t[None, :]
    waves = np.sin(phase) * amps[:, None]
    y = waves.sum(axis=0)

    # safe normalization
    y = y / (np.max(np.abs(y)) + 1e-8)
    return y.astype(np.float32)


def save_and_play(y, sr=22050, out_path="activations.wav"):
    # Save to WAV (16-bit PCM)
    try:
        import soundfile as sf  # if available
        sf.write(out_path, y, sr)
    except Exception:
        # Fallback: simple manual WAV write via wave module
        import wave
        y16 = (y * 32767.0).astype(np.int16)
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(y16.tobytes())

    print(f"Saved: {out_path}")

    # Attempt playback with simpleaudio
    y16 = (y * 32767.0).astype(np.int16)
    try:
        play_obj = sa.play_buffer(y16.tobytes(), 1, 2, sr)
        play_obj.wait_done()
    except Exception as e:
        print(f"(Playback skipped: {e})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model .pt")
    parser.add_argument("--image", type=str, required=True, help="Path to 28x28-like PNG")
    parser.add_argument("--layer", type=int, default=1, help="Layer index to sonify (0-based)")
    parser.add_argument("--topk", type=int, default=40, help="Use top-K bins for synthesis")
    parser.add_argument("--duration", type=float, default=2.0, help="Seconds")
    parser.add_argument("--sr", type=int, default=22050, help="Sample rate")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = parser.parse_args()

    # Load config and instantiate model
    opt = OmegaConf.load(args.config)
    # Make sure device matches CLI
    opt.device = args.device

    model = FF_model(opt)
    if "cuda" in args.device:
        model = model.cuda()

    # Load checkpoint
    state = torch.load(args.checkpoint, map_location=args.device)
    model.load_state_dict(state, strict=True)
    model.eval()

    # Load image and build neutral sample
    x = load_image_as_tensor(args.image, device=args.device)
    x_neutral = build_neutral_sample(x)

    # Get activation at the requested layer and corresponding frequencies
    amps, freqs_hz = get_layer_activation(model, x_neutral, args.layer)

    # Synthesize audio and play
    y = synthesize_sines(freqs_hz, amps, sr=args.sr, duration=args.duration, topk=args.topk)
    save_and_play(y, sr=args.sr, out_path="activations.wav")


if __name__ == "__main__":
    main()
