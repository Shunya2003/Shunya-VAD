"""
ShunyaVAD v1 — 0.90 MB Streaming Neural VAD + End-of-Turn Detector (Apache 2.0)

Zero PyTorch required at inference — runs on pure NumPy + ONNX Runtime CPU:
  - Batch mode:     ~1,990x real-time (60s audio in 30 ms on 1 CPU thread)
  - Streaming mode: 0.05 ms per 20 ms frame (~400x real-time), bit-exact with batch

Outputs two probabilities every 20 ms (320 samples @ 16 kHz):
  1. p_speech: active human speech probability
  2. p_eot:    end-of-turn probability (distinguishes finished turns from mid-sentence pauses)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

DEFAULT_HF_REPO = "ShUnYA200/ShunyaVAD-v1"
MODEL_REL_PATH = "export/shunya_vad_v1.onnx"

SR = 16000
HOP = 320     # 20 ms
N_FFT = 512   # 32 ms window
N_MELS = 64


def _build_mel_fb(sr: int = SR, n_fft: int = N_FFT, n_mels: int = N_MELS, fmin: float = 60.0, fmax: float = 7600.0) -> np.ndarray:
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    bins = np.floor((n_fft + 1) * mel2hz(mels) / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(1, c - l)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(1, r - c)
    return fb


def _hann_window(n: int = N_FFT) -> np.ndarray:
    # Matches torch.hann_window(n, periodic=True)
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n, dtype=np.float32) / n)).astype(np.float32)


def _resolve_model(model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO) -> Path:
    if model_path:
        p = Path(model_path)
        if p.is_dir():
            cand = p / MODEL_REL_PATH
            if cand.exists():
                return cand
            cand2 = p / "shunya_vad_v1.onnx"
            if cand2.exists():
                return cand2
        if p.exists():
            return p
        raise FileNotFoundError(f"Model not found at: {model_path}")

    local_default = Path(__file__).resolve().parent / MODEL_REL_PATH
    if local_default.exists():
        return local_default

    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id=repo_id, filename=MODEL_REL_PATH))


def load_audio_16k(path: str) -> np.ndarray:
    """Load any audio file (WAV natively; MP3/M4A/OGG/FLAC via soundfile or ffmpeg) as 16 kHz mono float32."""
    p = str(path)
    if p.lower().endswith(".wav"):
        try:
            with wave.open(p, "rb") as wf:
                ch = wf.getnchannels()
                sr = wf.getframerate()
                sw = wf.getsampwidth()
                raw = wf.readframes(wf.getnframes())
            if sw == 2:
                wav = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if ch > 1:
                    wav = wav.reshape(-1, ch).mean(axis=1)
                if sr == SR:
                    return wav
        except Exception:
            pass

    try:
        import soundfile as sf

        wav, sr = sf.read(p, dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != SR:
            n_out = max(1, int(round(len(wav) * SR / sr)))
            wav = np.interp(
                np.linspace(0.0, len(wav) - 1, n_out, dtype=np.float32),
                np.arange(len(wav), dtype=np.float32),
                wav,
            ).astype(np.float32)
        return wav.astype(np.float32)
    except Exception:
        pass

    cmd = ["ffmpeg", "-y", "-i", p, "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


class ShunyaVAD:
    """Streaming and batch Voice Activity + End-of-Turn detector."""

    def __init__(self, model_path: Optional[str] = None, repo_id: str = DEFAULT_HF_REPO, num_threads: int = 1):
        self.model_path = _resolve_model(model_path=model_path, repo_id=repo_id)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.mel_fb = _build_mel_fb()
        self.win = _hann_window(N_FFT)

    def extract_mel(self, wav: np.ndarray) -> np.ndarray:
        """Convert 16 kHz mono float32 waveform -> (1, T, 64) causal log-Mel frames."""
        wav = np.asarray(wav, dtype=np.float32).reshape(-1)
        n_frames = len(wav) // HOP
        if n_frames == 0:
            return np.zeros((1, 0, N_MELS), dtype=np.float32)
        wav_pad = np.pad(wav[: n_frames * HOP], (N_FFT - HOP, 0))
        # Build strided (n_frames, N_FFT) view with zero copy
        stride = wav_pad.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            wav_pad, shape=(n_frames, N_FFT), strides=(HOP * stride, stride)
        )
        spec = np.fft.rfft(frames * self.win, n=N_FFT, axis=1)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.log(np.maximum(power @ self.mel_fb.T, 1e-7)).astype(np.float32)
        return mel[None, :, :]

    def frame_probs(self, wav: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (p_speech, p_eot) arrays of shape (T,) at 20 ms resolution."""
        mel = self.extract_mel(wav)
        if mel.shape[1] == 0:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        h0 = np.zeros((2, 1, 128), dtype=np.float32)
        logits, _ = self.sess.run(None, {"mel": mel, "h_in": h0})
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0], -30.0, 30.0)))
        return probs[:, 0].astype(np.float32), probs[:, 1].astype(np.float32)

    def get_speech_timestamps(
        self,
        wav: np.ndarray,
        threshold: float = 0.5,
        min_speech_ms: int = 160,
        min_silence_ms: int = 240,
        pad_ms: int = 60,
    ) -> List[Dict[str, float]]:
        """Return list of {'start': sec, 'end': sec} speech segments."""
        p_sp, _ = self.frame_probs(wav)
        if len(p_sp) == 0:
            return []
        active = p_sp >= threshold
        min_sp_f = max(1, min_speech_ms // 20)
        min_sil_f = max(1, min_silence_ms // 20)
        pad_f = pad_ms // 20

        # Merge short silences inside speech
        merged = active.copy()
        sil_run = 0
        in_sp = False
        for i, v in enumerate(merged):
            if v:
                if in_sp and 0 < sil_run < min_sil_f:
                    merged[i - sil_run : i] = True
                in_sp = True
                sil_run = 0
            else:
                sil_run += 1

        # Extract contiguous segments >= min_sp_f
        segs: List[Dict[str, float]] = []
        n = len(merged)
        i = 0
        while i < n:
            if merged[i]:
                j = i
                while j < n and merged[j]:
                    j += 1
                if j - i >= min_sp_f:
                    s = max(0, i - pad_f) * 0.02
                    e = min(n, j + pad_f) * 0.02
                    if segs and s <= segs[-1]["end"]:
                        segs[-1]["end"] = round(e, 3)
                    else:
                        segs.append({"start": round(s, 3), "end": round(e, 3)})
                i = j
            else:
                i += 1
        return segs

    def trim_silence(self, wav: np.ndarray, threshold: float = 0.5, pad_ms: int = 100) -> np.ndarray:
        """Trim leading and trailing non-speech using neural VAD (returns original if no speech)."""
        segs = self.get_speech_timestamps(wav, threshold=threshold, pad_ms=pad_ms)
        if not segs:
            return wav
        s = max(0, int(segs[0]["start"] * SR))
        e = min(len(wav), int(segs[-1]["end"] * SR))
        return wav[s:e]

    def create_stream(self) -> "VADStream":
        """Create a stateful 20 ms streaming session for live microphones / WebSockets."""
        return VADStream(self)


class VADStream:
    """Stateful 20 ms frame-by-frame streamer (bit-exact with batch mode)."""

    def __init__(self, vad: ShunyaVAD):
        self.vad = vad
        self.reset()

    def reset(self):
        self.h = np.zeros((2, 1, 128), dtype=np.float32)
        self.ring = np.zeros(N_FFT - HOP, dtype=np.float32)  # 192-sample overlap history

    def step(self, chunk_320: np.ndarray) -> Tuple[float, float]:
        """Process one 20 ms chunk (320 float32 samples @ 16 kHz) -> (p_speech, p_eot)."""
        chunk = np.asarray(chunk_320, dtype=np.float32).reshape(-1)
        if len(chunk) != HOP:
            raise ValueError(f"Expected {HOP} samples (20 ms @ 16 kHz), got {len(chunk)}")
        frame = np.concatenate([self.ring, chunk])
        self.ring = frame[HOP:].copy()
        spec = np.fft.rfft(frame * self.vad.win, n=N_FFT)
        power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
        mel = np.log(np.maximum(power @ self.vad.mel_fb.T, 1e-7)).astype(np.float32)[None, None, :]
        logits, self.h = self.vad.sess.run(None, {"mel": mel, "h_in": self.h})
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0, 0], -30.0, 30.0)))
        return float(probs[0]), float(probs[1])


def main():
    ap = argparse.ArgumentParser(description="ShunyaVAD v1 — Streaming Neural VAD + End-of-Turn")
    ap.add_argument("audio", help="Path to audio file (wav/mp3/ogg/flac/m4a)")
    ap.add_argument("--model", default=None, help="Optional local path to shunya_vad_v1.onnx")
    ap.add_argument("--threshold", type=float, default=0.5, help="Speech probability threshold (default: 0.5)")
    ap.add_argument("--json", action="store_true", help="Output JSON")
    args = ap.parse_args()

    vad = ShunyaVAD(model_path=args.model)
    wav = load_audio_16k(args.audio)
    t0 = time.perf_counter()
    segs = vad.get_speech_timestamps(wav, threshold=args.threshold)
    elapsed = time.perf_counter() - t0
    dur = len(wav) / SR
    rtf = elapsed / max(dur, 1e-6)

    if args.json:
        print(json.dumps({"duration": round(dur, 3), "elapsed_ms": round(elapsed * 1000, 2), "segments": segs}, indent=2))
    else:
        print(f"Audio: {dur:.2f}s | Processed in {elapsed*1000:.2f} ms ({1.0/max(rtf, 1e-6):.0f}x real-time)")
        if not segs:
            print("No speech detected.")
        for i, s in enumerate(segs, 1):
            print(f"  [{i}] {s['start']:6.2f}s -> {s['end']:6.2f}s  ({s['end'] - s['start']:.2f}s)")


if __name__ == "__main__":
    main()
