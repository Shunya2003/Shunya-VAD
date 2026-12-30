# ShunyaVAD v1

Part of the **Shunya Studio** audio stack alongside [ShunyaVoice](https://github.com/Shunya2003/Shunya-audio) (TTS) and [ShunyaSTT](https://github.com/Shunya2003/Shunya-STT) (ASR).

I wanted a tiny, zero-PyTorch voice activity detector that works cleanly on **English, Hindi, and Marathi** in noisy environments — and also predicts **End-of-Turn (EoT)** so a voice assistant can tell the difference between a finished sentence and a mid-sentence pause.

The whole model is **0.90 MB** (`223K` parameters), runs on pure NumPy + ONNX Runtime CPU, and is **bit-exact (`0.00e+00` diff)** between full-file batch mode and live 20 ms streaming mode.

— Shunya Studio

Weights: [Hugging Face](https://huggingface.co/ShUnYA200/ShunyaVAD-v1) · Try it free: [Open in Colab](https://colab.research.google.com/github/Shunya2003/Shunya-VAD/blob/main/demo_colab.ipynb)

## Quick start

```bash
git clone https://github.com/Shunya2003/Shunya-VAD.git
cd Shunya-VAD
pip install -r requirements.txt
python3 shunya_vad.py your_audio.wav
```

The `0.90 MB` ONNX model downloads automatically from Hugging Face on the first run. No PyTorch or GPU needed.

### Batch mode (speech timestamps)

```python
from shunya_vad import ShunyaVAD, load_audio_16k

vad = ShunyaVAD()
wav = load_audio_16k("recording.wav")
segments = vad.get_speech_timestamps(wav)
print(segments)  # [{'start': 0.42, 'end': 3.18}, ...]
```

### Live 20 ms streaming mode (speech + End-of-Turn)

```python
from shunya_vad import ShunyaVAD

vad = ShunyaVAD()
stream = vad.create_stream()

# Feed 320 float32 samples (20 ms @ 16 kHz) at a time from your mic
p_speech, p_eot = stream.step(chunk_320)
if p_eot > 0.7:
    print("Speaker finished their turn!")
```

## Honest numbers

Evaluated on held-out English, Hindi, and Marathi clips mixed with unseen real-world environmental noise (`ESC-50`: traffic, fans, rain, keyboards, sirens, coughing, clapping):

| Condition | Speech F1 | Frame Accuracy |
| :--- | :---: | :---: |
| Clean (EN / HI / MR) | **97.27%** | **97.42%** |
| 15 dB SNR (real noise) | **96.38%** | **96.58%** |
| 5 dB SNR (loud background noise) | **94.99%** | **95.29%** |
| 0 dB SNR (noise as loud as speaker) | **93.02%** | **93.52%** |
| Pure ESC-50 Noise (200 clips) | **1.08% False-Positive Rate** | — |
| End-of-Turn (EoT) Detection | **94.42% F1** | — |

### Speed on MacBook Air M4 (1 CPU thread)
- **Batch mode (60s audio):** `30.1 ms` (**1,991× real-time**)
- **Streaming mode (20 ms chunk):** `0.050 ms/frame` (**402× real-time**, <0.25% of one CPU core)
- **Batch vs 20 ms Streaming max diff:** `0.00e+00`

## What's inside

- **Architecture:** 64-bin causal log-Mel frontend (20 ms hop, 32 ms window) → 2-layer LayerNorm+SiLU frame encoder → 2-layer unidirectional GRU (128 hidden) → dual head (`p_speech`, `p_eot`).
- **Size:** `223,746` parameters (`0.90 MB` FP32 ONNX).
- **Trained on:** Open EN / HI / MR speech (`LibriSpeech`, `AI4Bharat IndicVoices`, `Rasa`, `Kathbath`) + `ESC-50` environmental noise + synthetic room reverb, 50/60 Hz AC hum, and mid-utterance hesitation pauses.

## Limitations

- **EoT is acoustic, not semantic:** It relies on pitch/energy contours and pause timing rather than understanding words. A long 1.5-second mid-sentence pause can still trigger EoT (which is normal for an acoustic-only 0.9 MB model).
- **Overlapping speech / TV in the background:** Like any VAD, another human voice in the background still counts as human speech.

## License

Apache 2.0 — code and weights.
