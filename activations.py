#!/usr/bin/env python3
"""
activations.py

Run a single-example forward pass and export layer activations to JSON.
Optionally render the harmonic-layer activations as additive sine audio.

If the model has a learned harmonic axis (Phase 1++), we export both:
- RAW unit activations (post-ReLU)
- PROJECTED histogram on the learned axis (this is what the harmonic loss optimizes)
Audio defaults to the PROJECTED histogram when available.
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from omegaconf import OmegaConf

# Local imports from repo
from src.ff_model import FF_model
from src.ff_mnist import FF_MNIST


# --------------------------- Utility helpers ---------------------------

def ensure_dirs(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def save_png_tensor(img_tensor: torch.Tensor, path: Path):
    ensure_dirs(path)
    from PIL import Image
    arr = (img_tensor.squeeze(0).cpu().numpy() * 255.0).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)


def synth_additive_sines(freqs_hz: np.ndarray, amps: np.ndarray, samplerate: int, duration_sec: float,
                         normalize: str = "peak", amp_map: str = "sqrt") -> np.ndarray:
    t = np.arange(int(duration_sec * samplerate), dtype=np.float32) / float(samplerate)
    if amps.size == 0:
        return np.zeros_like(t, dtype=np.float32)

    a = amps.astype(np.float32).copy()
    a = np.maximum(a, 0.0)
    a_max = np.max(a) if np.max(a) > 0 else 1.0
    if amp_map == "sqrt":
        a = np.sqrt(a / a_max + 1e-12)
    elif amp_map == "log":
        a = np.log1p(9.0 * a / a_max) / np.log(10.0)
    else:
        a = a / a_max

    phases = 2.0 * np.pi * freqs_hz[:, None] * t[None, :]
    sig = (a[:, None] * np.sin(phases)).sum(axis=0)

    fade_len = int(0.01 * samplerate)
    if fade_len > 0 and fade_len * 2 < sig.size:
        fade = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, fade_len, dtype=np.float32))
        sig[:fade_len] *= fade
        sig[-fade_len:] *= fade[::-1]

    if normalize == "rms":
        rms = np.sqrt(np.mean(sig ** 2) + 1e-12)
        sig = sig / (rms * 3.0)
    else:
        peak = np.max(np.abs(sig)) + 1e-12
        sig = 0.9 * sig / peak
    return sig.astype(np.float32)


def write_wav(path: Path, signal: np.ndarray, samplerate: int):
    ensure_dirs(path)
    x = np.clip(signal, -1.0, 1.0)
    x_i16 = (x * 32767.0).astype(np.int16)
    import wave
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(x_i16.tobytes())


def try_play_wav(path: Path):
    try:
        import simpleaudio as sa
    except Exception:
        print("[info] `simpleaudio` not found; skipping playback.")
        return
    wave_obj = sa.WaveObject.from_wave_file(str(path))
    play_obj = wave_obj.play()
    play_obj.wait_done()


# --------------------------- Model & data ---------------------------

def build_model(opt):
    model = FF_model(opt)
    if "cuda" in opt.device and torch.cuda.is_available():
        model = model.cuda()
    return model


def load_checkpoint_if_any(model: torch.nn.Module, checkpoint_path: Path):
    if not checkpoint_path:
        print("[info] No checkpoint path provided; using current model weights.")
        return
    if not checkpoint_path.exists():
        print(f"[warn] Checkpoint not found at {checkpoint_path}. Continuing with current weights.")
        return

    ckpt = torch.load(str(checkpoint_path), map_location="cpu")
    state_dict = None
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif all(isinstance(k, str) for k in ckpt.keys()):
            state_dict = ckpt
    if state_dict is None:
        print("[warn] Unrecognized checkpoint format; skipping load.")
        return

    cleaned = {}
    for k, v in state_dict.items():
        cleaned[k[7:]] = v if k.startswith("module.") else v
    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"[info] Loaded checkpoint with {len(missing)} missing and {len(unexpected)} unexpected keys.")


def get_single_test_item(opt, index: int = None):
    dataset = FF_MNIST(opt, "test")
    n = len(dataset)
    if index is None:
        import numpy as np
        index = int(np.random.randint(0, n))
    inputs, labels = dataset[index]
    return inputs, labels, index


def compute_layerwise_activations(model: FF_model, neutral_sample: torch.Tensor) -> List[torch.Tensor]:
    device = next(model.parameters()).device
    z = neutral_sample.reshape(1, -1).to(device)
    z = model._layer_norm(z)
    acts = []
    for idx, layer in enumerate(model.model):
        z = layer(z)
        z = model.act_fn.apply(z)  # ReLU forward
        acts.append(z.detach().squeeze(0).cpu())  # post-ReLU, pre-norm
        z = model._layer_norm(z)
    return acts


# --------------------------- Frequency mapping ---------------------------

def bin_index_to_freq_hz(indices: np.ndarray, bins_per_octave: float, base_freq_hz: float, transpose_semitones: float = 0.0) -> np.ndarray:
    transpo = 2.0 ** (transpose_semitones / 12.0)
    return base_freq_hz * (2.0 ** (indices / float(bins_per_octave))) * transpo


def choose_auto_transposition(freqs_hz: np.ndarray, target_median_hz: float = 220.0) -> float:
    finite = freqs_hz[np.isfinite(freqs_hz) & (freqs_hz > 0)]
    if finite.size == 0:
        return 0.0
    med = np.median(finite)
    shift = 12.0 * math.log2(max(1e-8, target_median_hz / med))
    return float(np.round(shift))


# --------------------------- Main CLI ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Export layer activations and (optionally) synthesize audio from harmonic layer.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, default="")
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--image-path", type=str, default="")
    parser.add_argument("--save-json", type=str, default="outputs/activations.json")
    parser.add_argument("--save-image", type=str, default="outputs/activations_sample.png")
    parser.add_argument("--save-wav", type=str, default="outputs/activations_audio.wav")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--layer-for-audio", type=int, default=None)
    parser.add_argument("--bins-per-octave", type=float, default=None)
    parser.add_argument("--base-freq-hz", type=float, default=55.0)
    parser.add_argument("--transpose-semitones", type=float, default=None)
    parser.add_argument("--auto-transpose", action="store_true")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--samplerate", type=int, default=44100)
    parser.add_argument("--duration", type=float, default=2.0)
    parser.add_argument("--normalize", type=str, default="peak", choices=["peak", "rms"])
    parser.add_argument("--amp-map", type=str, default="sqrt", choices=["linear", "sqrt", "log"])
    args = parser.parse_args()

    # Load config
    opt = OmegaConf.load(args.config)

    # Device
    if "cuda" in opt.device and not torch.cuda.is_available():
        print("[warn] CUDA not available; falling back to CPU.")
        opt.device = "cpu"

    # Build model & (optionally) load checkpoint
    model = build_model(opt)
    load_checkpoint_if_any(model, Path(args.checkpoint) if args.checkpoint else None)
    model.eval()

    # Select input
    save_img_path = Path(args.save_image).absolute()
    if args.image_path:
        from PIL import Image
        img = Image.open(args.image_path).convert("L").resize((28, 28))
        img_t = torch.from_numpy(np.array(img, dtype=np.float32) / 255.0)[None, :, :]
        neutral = img_t.clone()
        uniform = torch.ones(10, dtype=torch.float32) / 10.0
        neutral[:, 0, :10] = uniform
        inputs = {"neutral_sample": neutral}
        labels = {"class_labels": torch.tensor(0, dtype=torch.long)}
        chosen_index = -1
        save_png_tensor(img_t, save_img_path)
        image_ref = str(Path(args.image_path).absolute())
    else:
        inputs, labels, chosen_index = get_single_test_item(opt, index=args.index)
        save_png_tensor(inputs["neutral_sample"], save_img_path)
        image_ref = str(save_img_path)

    # Forward through layers
    device = next(model.parameters()).device
    neutral = inputs["neutral_sample"].unsqueeze(0).to(device)
    with torch.no_grad():
        layer_acts = compute_layerwise_activations(model, neutral)

    # Choose layer to sonify
    if args.layer_for_audio is not None:
        target_layer = int(args.layer_for_audio)
    else:
        harm = getattr(opt.model, "harmonic", None)
        target_layer = int(harm.layer_idx) if (harm and getattr(harm, "enabled", False)) else 1

    if not (0 <= target_layer < len(layer_acts)):
        raise ValueError(f"Invalid target layer {target_layer}; there are {len(layer_acts)} layers.")

    # Bins-per-octave
    harm = getattr(opt.model, "harmonic", None)
    default_bpo = int(harm.coarse_bins) if (harm and getattr(harm, "enabled", False)) else 125
    bins_per_octave = float(args.bins_per_octave) if args.bins_per_octave is not None else float(default_bpo)
    base_freq_hz = float(args.base_freq_hz)

    # JSON structure
    json_out: Dict = {
        "input": {"source": "dataset" if not args.image_path else "file", "index": chosen_index, "image_path_or_url": image_ref},
        "model": {
            "hidden_dim": int(opt.model.hidden_dim),
            "num_layers": int(opt.model.num_layers),
            "harmonic": dict(harm) if harm is not None else None,
        },
        "layers": {},
    }

    # Dump RAW per-layer activations
    for li, act in enumerate(layer_acts):
        json_out["layers"][f"layer_{li}"] = {"size": int(act.numel()), "activations_raw": act.tolist()}

    # If the model has a learned harmonic axis, project to that axis for the chosen layer
    has_proj = getattr(model, "harmonic_enabled", False) and getattr(model, "harm_project_enabled", False) and target_layer == getattr(model, "harm_layer_idx", -1)
    if has_proj:
        # Re-run just the target layer to access the projection pieces
        z = neutral.reshape(1, -1).to(device)
        z = model._layer_norm(z)
        for idx, layer in enumerate(model.model):
            z = layer(z)
            z = model.act_fn.apply(z)
            if idx == model.harm_layer_idx:
                # Extract projection
                with torch.no_grad():
                    u = model._harm_positions(device)  # [N]
                    a_units = z.detach()
                    a_proj = model._project_to_axis(a_units, u).detach().squeeze(0).cpu().numpy()  # [F]
                    u_np = u.cpu().numpy()
                json_out["layers"][f"layer_{idx}"]["harm_axis_bins"] = int(model.harm_axis_bins)
                json_out["layers"][f"layer_{idx}"]["unit_positions_u"] = u_np.tolist()
                json_out["layers"][f"layer_{idx}"]["activations_projected"] = a_proj.tolist()
                target_vector = a_proj  # use projected histogram for audio
                axis_bins = int(model.harm_axis_bins)
            # Normalize for next layer
            z = model._layer_norm(z)
    else:
        # Fall back to RAW activations for audio
        target_vector = layer_acts[target_layer].cpu().numpy()
        axis_bins = int(opt.model.hidden_dim)

    # Frequency mapping indices:
    # - If projected: indices are harmonic axis bins [0..axis_bins-1]
    # - Else: indices are raw unit indices [0..hidden_dim-1]
    indices = np.arange(len(target_vector), dtype=np.float32)

    # Transposition
    transpose_semitones = args.transpose_semitones
    if transpose_semitones is None and args.auto_transpose:
        freqs_no_trans = bin_index_to_freq_hz(indices, bins_per_octave, base_freq_hz, 0.0)
        active_mask = target_vector > (target_vector.max() * 1e-4)
        transpose_semitones = choose_auto_transposition(freqs_no_trans[active_mask], target_median_hz=220.0)
    if transpose_semitones is None:
        transpose_semitones = 0.0

    # Build freqs & select top-K
    freqs_hz = bin_index_to_freq_hz(indices, bins_per_octave, base_freq_hz, transpose_semitones)
    sr = int(args.samplerate)
    nyquist = 0.5 * sr
    audible = (freqs_hz >= 20.0) & (freqs_hz <= nyquist - 100.0)
    amps = target_vector.copy()
    amps[~audible] = 0.0
    K = max(0, int(args.topk))
    if K > 0 and K < amps.size:
        topk_idx = np.argpartition(-amps, K)[:K]
    else:
        topk_idx = np.arange(amps.size)
    topk_idx = topk_idx[np.argsort(-amps[topk_idx])]
    top_freqs = freqs_hz[topk_idx]
    top_amps = amps[topk_idx]

    # Audio
    signal = synth_additive_sines(top_freqs, top_amps, samplerate=sr, duration_sec=float(args.duration),
                                  normalize=args.normalize, amp_map=args.amp_map)
    wav_path = Path(args.save_wav).absolute()
    write_wav(wav_path, signal, samplerate=sr)
    if args.play:
        try_play_wav(wav_path)

    # Save JSON with audio metadata + partials
    json_out["audio"] = {
        "used_layer": int(target_layer),
        "used_projected_axis": bool(has_proj),
        "bins_per_octave": float(bins_per_octave),
        "base_frequency_hz": float(base_freq_hz),
        "transpose_semitones": float(transpose_semitones),
        "topk": int(args.topk),
        "samplerate": int(args.samplerate),
        "duration_sec": float(args.duration),
        "wav_path": str(wav_path),
        "partials": [
            {"bin_index": int(i), "freq_hz": float(f), "amplitude": float(a)}
            for i, f, a in zip(topk_idx.tolist(), top_freqs.tolist(), top_amps.tolist())
        ],
    }

    json_path = Path(args.save_json).absolute()
    ensure_dirs(json_path)
    with open(json_path, "w") as f:
        json.dump(json_out, f, indent=2)

    # Summary
    print("\n=== Single-example activation export ===")
    print(f"Image: {image_ref}")
    print(f"Saved reference PNG: {save_img_path}")
    print(f"JSON: {json_path}")
    print(f"WAV:  {wav_path}")
    print(f"Layer for audio: {target_layer}  | projected_axis={has_proj}  | topK={K}  | transpose={transpose_semitones:+.1f} st")


if __name__ == "__main__":
    main()