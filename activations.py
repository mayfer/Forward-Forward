import argparse
import os
import wave
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from src.ff_model import FF_model


@dataclass
class AudioConfig:
    sample_rate: int = 44100
    duration_sec: float = 2.0
    base_freq_hz: float = 20.0  # weight index 0 -> 20 Hz, 1 -> 21 Hz, etc.
    fade_ms: float = 10.0  # fade-in/out to avoid clicks
    dynamic_compression_gamma: float = 0.6  # compress amplitude range
    top_k: int = 64  # synthesize only the top-K amplitude frequencies to reduce cacophony; set <=0 to disable


def load_checkpoint(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    opt = OmegaConf.create(ckpt["opt"])
    opt.device = "cpu"  # ensure CPU for analysis/playback
    return ckpt, opt


def build_model_from_ckpt(opt, state_dict):
    model = FF_model(opt)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def load_and_preprocess_image(img_path: str) -> torch.Tensor:
    """
    Load an image file and convert to a MNIST-like tensor [1, 28, 28] normalized to [0, 1].
    """
    img = Image.open(img_path).convert("L")
    img = img.resize((28, 28), Image.BILINEAR)
    arr = np.asarray(img).astype(np.float32) / 255.0
    tensor = torch.from_numpy(arr).unsqueeze(0)  # [1, 28, 28]
    return tensor


def to_neutral_sample(img_tensor: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    """
    Clone the input image tensor [1, 28, 28], and write a uniform label
    into the first row and first num_classes columns, consistent with training 'neutral_sample'.
    """
    z = img_tensor.clone()
    uniform_label = torch.ones(num_classes) / num_classes
    z[:, 0, :num_classes] = uniform_label
    return z


def to_labeled_sample(
    img_tensor: torch.Tensor, label: int, num_classes: int = 10, wrong: bool = False
) -> torch.Tensor:
    """
    Embed a one-hot label into the first row and first num_classes columns.
    If wrong=True, move the label to another class (cyclic) to emulate a 'negative' label.
    """
    z = img_tensor.clone()
    true_label = int(label)
    if wrong:
        label = (true_label + 1) % num_classes
    one_hot = torch.nn.functional.one_hot(torch.tensor(label), num_classes=num_classes).to(z.dtype)
    z[:, 0, :num_classes] = one_hot
    return z


def compute_layer_activations(
    model: FF_model,
    input_sample: torch.Tensor,
    target_layer: Optional[int] = None
) -> Tuple[np.ndarray, List[torch.Tensor], int]:
    """
    Run the model's hidden layers in eval mode, returning:
      - last_z_pre_norm: the post-activation, pre-layernorm activation at target_layer (or last layer)
      - all_z_pre_norm: list of pre-norm activations per layer
      - tl: the target layer index chosen
    This matches what the FF loss "listens to" (pre-norm activations), avoiding the
    per-sample RMS normalization that suppresses loudness differences.
    """
    z = input_sample.reshape(1, -1)  # [B=1, 784]
    z = model._layer_norm(z)
    all_z_pre_norm: List[torch.Tensor] = []

    for idx, layer in enumerate(model.model):
        z = layer(z)
        z = model.act_fn.apply(z)
        z_pre_norm = z.detach().clone()
        all_z_pre_norm.append(z_pre_norm)
        z = model._layer_norm(z)  # normalize only for next layer's input

    if target_layer is None:
        last_z = all_z_pre_norm[-1]
        tl = len(all_z_pre_norm) - 1
    else:
        tl = int(target_layer)
        if tl < 0 or tl >= len(all_z_pre_norm):
            raise ValueError(f"target_layer {tl} out of range [0, {len(all_z_pre_norm)-1}]")
        last_z = all_z_pre_norm[tl]

    return last_z.squeeze(0).cpu().numpy(), all_z_pre_norm, tl


def synthesize_audio_from_activations(amps: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """
    Given amplitudes per frequency bin (index -> base_freq + index Hz),
    synthesize a mono waveform with simple dynamic compression and anti-clipping.

    To reduce cacophony and emphasize "pitched" structure, we optionally keep only the top-K amplitudes.
    """
    sr = cfg.sample_rate
    n_samples = int(cfg.duration_sec * sr)
    t = np.linspace(0.0, cfg.duration_sec, n_samples, endpoint=False, dtype=np.float64)

    # Ensure non-negative amplitudes, then optionally keep top-K bins.
    a = np.maximum(amps.astype(np.float64), 0.0)

    if cfg.top_k is not None and cfg.top_k > 0 and a.size > cfg.top_k:
        kth = np.partition(a, -cfg.top_k)[-cfg.top_k]
        a = np.where(a >= kth, a, 0.0)

    # Normalize and compress dynamic range for audibility.
    if a.max() > 0:
        a = a / a.max()
        a = np.power(a, cfg.dynamic_compression_gamma)

    # Synthesize sum of sinusoids
    y = np.zeros_like(t, dtype=np.float64)
    base = cfg.base_freq_hz

    # To reduce computation, ignore very small amplitudes
    thresh = 1e-6
    idxs = np.where(a > thresh)[0]

    for i in idxs:
        f = base + i
        y += a[i] * np.sin(2.0 * np.pi * f * t)

    # Apply short fade-in / fade-out to avoid clicks
    fade_len = int((cfg.fade_ms / 1000.0) * sr)
    if fade_len > 0 and fade_len * 2 < y.size:
        fade_in = np.linspace(0.0, 1.0, fade_len, endpoint=True)
        fade_out = fade_in[::-1]
        y[:fade_len] *= fade_in
        y[-fade_len:] *= fade_out

    # Normalize to avoid clipping (account for potential constructive interference)
    max_abs = np.max(np.abs(y)) if y.size > 0 else 0.0
    if max_abs > 0:
        y = 0.95 * (y / max_abs)

    return y.astype(np.float32)


def save_wav_int16(path: str, y: np.ndarray, sample_rate: int):
    """
    Save mono float32 waveform y in [-1, 1] to 16-bit PCM WAV using the stdlib wave module.
    """
    y = np.clip(y, -1.0, 1.0)
    y_int16 = (y * 32767.0).astype(np.int16)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(y_int16.tobytes())
    return y_int16


def play_audio_simpleaudio(y_int16: np.ndarray, sample_rate: int):
    """
    Play int16 mono audio via simpleaudio.
    """
    try:
        import simpleaudio as sa
    except ImportError:
        print("simpleaudio is not installed. Skipping playback.")
        return
    play_obj = sa.play_buffer(y_int16, 1, 2, sample_rate)
    play_obj.wait_done()


def main():
    parser = argparse.ArgumentParser(description="Synthesize and play audio from model activations for an image.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint .pt file")
    parser.add_argument("--image", type=str, required=True, help="Path to input image (will be resized to 28x28)")
    parser.add_argument("--layer", type=int, default=None, help="Which hidden layer to sonify (default: last)")
    parser.add_argument("--duration", type=float, default=2.0, help="Audio duration in seconds")
    parser.add_argument("--samplerate", type=int, default=44100, help="Sample rate (Hz)")
    parser.add_argument("--topk", type=int, default=64, help="Keep only top-K frequencies for synthesis (<=0 to disable)")
    parser.add_argument("--mode", type=str, choices=["neutral", "pos", "neg"], default="neutral",
                        help="Which label embedding to use: neutral (uniform), pos (one-hot label), neg (wrong label)")
    parser.add_argument("--label", type=int, default=None, help="Required for mode=pos/neg: the true label (0-9)")
    parser.add_argument("--no-play", action="store_true", help="If set, do not play, only save WAV")
    args = parser.parse_args()

    # Load model/checkpoint
    ckpt, opt = load_checkpoint(args.checkpoint)
    model = build_model_from_ckpt(opt, ckpt["model_state_dict"])

    # Load and preprocess image
    img_tensor = load_and_preprocess_image(args.image)

    # Build input sample based on mode
    if args.mode == "neutral":
        sample = to_neutral_sample(img_tensor)
        mode_suffix = "neutral"
    else:
        if args.label is None:
            raise ValueError("You must provide --label when mode is 'pos' or 'neg'.")
        if args.mode == "pos":
            sample = to_labeled_sample(img_tensor, label=args.label, num_classes=10, wrong=False)
            mode_suffix = f"pos_label{args.label}"
        else:
            sample = to_labeled_sample(img_tensor, label=args.label, num_classes=10, wrong=True)
            mode_suffix = f"neg_from{args.label}"

    # Compute pre-norm activations (match FF goodness computation)
    amps, _, layer_idx = compute_layer_activations(model, sample, args.layer)

    # Build audio config and synthesize
    acfg = AudioConfig(sample_rate=args.samplerate, duration_sec=args.duration, top_k=args.topk)
    acfg.base_freq_hz = float(getattr(model.opt.model, "base_freq_hz", 20))
    y = synthesize_audio_from_activations(amps, acfg)

    # Save WAV (filename indicates image, mode and layer)
    img_base = os.path.splitext(os.path.basename(args.image))[0]
    ckpt_base = os.path.splitext(os.path.basename(args.checkpoint))[0]
    out_dir = os.path.join(os.path.dirname(args.checkpoint), "audio")
    wav_path = os.path.join(out_dir, f"{img_base}_{mode_suffix}_from_{ckpt_base}_layer{layer_idx}.wav")
    y_int16 = save_wav_int16(wav_path, y, acfg.sample_rate)
    print(f"Saved audio to: {wav_path}")

    # Play audio if requested
    if not args.no_play:
        play_audio_simpleaudio(y_int16, acfg.sample_rate)


if __name__ == "__main__":
    main()