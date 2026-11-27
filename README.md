<img width="2400" height="1120" alt="image" src="https://github.com/user-attachments/assets/c7fbccea-b1cd-45f7-bd50-b1175c396cad" />


### A learning-assisted, software-based Active Noise Control (ANC) research project for macOS

`softANC` is an experimental ANC system intended to work with conventional **wired headphones that do not contain built-in ANC electronics**. Its primary implementation is the `swanc/` package: a feedforward ANC controller based on normalized Filtered-x LMS (FxLMS), assisted by a project-specific causal Temporal Convolutional Network (TCN), and guarded by a runtime safety layer.

The project is designed around an important distinction: **the neural network does not currently generate the anti-noise waveform**. The FxLMS controller generates the control signal. The TCN predicts the near-future reference-microphone waveform and supplies validated control parameters to the DSP controller. The prediction output is not currently connected to the headphone output path.

> [!IMPORTANT]
> This is not a software-only solution in the literal hardware sense. Physical acoustic cancellation still requires a headphone speaker, a reference microphone, and an error microphone placed near the listener's ear. A conventional headphone can provide the output transducer, but it does not replace the microphones required by this implementation. Without a usable error-microphone signal, the current real-time FxLMS implementation cannot operate as designed.

## Project at a glance

| Area | Current implementation |
|---|---|
| Primary platform | macOS-oriented; uses `sounddevice` through PortAudio/CoreAudio |
| Audio topology | One full-duplex device exposing reference-mic input, error-mic input, and headphone output channels |
| Audio format | 48 kHz, float32 stream, 64-frame default block size |
| ANC controller | Feedforward ANC with normalized FxLMS and a finite-length FIR control filter |
| Acoustic model | Measured secondary path from headphone output to the error microphone |
| Learning model | Project-specific causal TCN (`ANCNet`), trained with PyTorch and exported to ONNX |
| Inference | ONNX Runtime CPU provider, in a thread separate from the audio callback |
| Model inputs | Reference microphone, error microphone, and controller output |
| Model outputs | Future-reference prediction, confidence, `mu_scale`, and `gain_limit` |
| Safety | Input-health checks, output limiter, stability monitor, callback watchdog, and latched bypass |
| Validation | Offline tests and simulated-plant tests; real acoustic performance requires separate hardware measurements |

## How the system is organized

```mermaid
flowchart TB
    subgraph Physical[Physical audio path]
        NOISE[External noise source]
        REF[Reference microphone]
        EAR[Noise at the ear]
        ERR[Error microphone near the ear]
        HP[Wired headphone speaker]
        NOISE --> REF
        NOISE --> EAR --> ERR
        HP -->|Secondary acoustic path| ERR
    end

    subgraph Runtime[Real-time runtime]
        IO[sounddevice full-duplex stream]
        CB[ANCRuntime audio callback]
        HEALTH[Input-health checks]
        CTRL[FeedforwardANC controller]
        FX[Normalized FxLMS]
        LIMIT[Output limiter]
        BYPASS[Fade / bypass controller]
        IO --> CB --> HEALTH --> CTRL --> FX --> LIMIT --> BYPASS --> IO
    end

    subgraph Model[Asynchronous model path]
        HIST[HistoryRing: ref / error / control]
        PRE[ Causal preprocessing<br/>48 kHz to 8 kHz ]
        TCN[Project causal TCN<br/>ONNX Runtime]
        CHECK[Output validator<br/>confidence + OOD + range checks]
        PARAM[ControlParams<br/>mu_scale + gain_limit]
        PRED[Auxiliary future-reference prediction]
        HIST --> PRE --> TCN --> CHECK --> PARAM --> CTRL
        TCN -. not used for waveform synthesis .-> PRED
    end

    subgraph Recording[Optional recording path]
        BR[Non-blocking BlockRing]
        WR[Background SessionWriter]
        WAV[WAV files + metadata.json]
        CB --> BR --> WR --> WAV
    end

    REF --> IO
    ERR --> IO
    IO --> HP
```

For the complete component map, callback sequence, controller flow, training pipeline, calibration flow, and safety state machine, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Current signal model

The current `swanc` implementation uses three principal signals:

| Signal | Meaning | Role |
|---|---|---|
| `x` | Reference-microphone signal | Feedforward reference input for FxLMS and the TCN |
| `e` | Error-microphone signal | Residual acoustic error at or near the ear; used for FxLMS adaptation and stability monitoring |
| `u` | Controller output | Signal sent to the headphone output channels |
| `ŝ` | Estimated secondary path | Approximation of the path from the headphone speaker to the error microphone |

The controller uses the convention `e[n] = d[n] + (s * u)[n]`, where `d` is the primary noise at the error microphone and `s` is the secondary acoustic path. FxLMS uses the estimated secondary path to filter the reference signal before adapting its FIR coefficients.

## The learning model

The project-specific model is `ANCNet`, implemented in `swanc/ml/model.py`.

### Model configuration in the current source

| Parameter | Current value |
|---|---:|
| Original audio sample rate | 48,000 Hz |
| Model sample rate | 8,000 Hz |
| Decimation | 6:1, using causal low-pass filtering before downsampling |
| Input channels | 3: reference mic, error mic, controller output |
| Input window | 1,024 samples (128 ms at 8 kHz) |
| Prediction horizon | 32 samples (4 ms at 8 kHz) |
| TCN hidden width | 32 channels |
| Kernel size | 3 |
| Dilations | 1, 2, 4, 8, 16, 32, 64, 128, 256 |
| Inference cadence | Approximately every 50 ms |
| Inference backend | ONNX Runtime CPU provider |

All three input channels are normalized by the reference-channel RMS. The inference validator also receives a seven-band log-energy feature vector derived from the reference channel for its out-of-distribution (OOD) check.

### Model output heads

| Output | Meaning | Current use |
|---|---|---|
| `pred` | Prediction of the next 32 reference-microphone samples | Auxiliary output; not currently used to synthesize headphone output |
| `conf` | Prediction-confidence estimate in `[0, 1]` | Gates the model-suggested control gain |
| `mu_scale` | Multiplier applied to the FxLMS adaptation step size | Passed to FxLMS after validation and clamping |
| `gain_limit` | Upper bound applied to controller output gain | Passed to the controller after validation and confidence/OOD gating |

### Important training limitation

The current training objective directly supervises the future-reference prediction head. Confidence is trained from prediction error. The `mu_scale` and `gain_limit` heads **do not yet have labels derived from measured ANC performance**; their current loss regularizes them toward the prior value `1.0`.

Accordingly, the present implementation should be described as a **TCN-assisted FxLMS ANC system**, not as a neural network that has already learned an optimal ANC policy or directly generates anti-noise. Whether model assistance improves cancellation over FxLMS alone must be established through controlled A/B experiments on real hardware.

## Hardware and audio routing

The current real-time path expects the following:

1. **Reference microphone** — positioned so that it receives the relevant noise before, or with sufficient time margin ahead of, the noise reaching the ear.
2. **Error microphone** — positioned near the ear or inside the headphone ear cup to measure the residual sound, including the headphone speaker's contribution.
3. **Wired headphones** — used as the secondary sound source. Wired output is preferred because Bluetooth buffering and transport latency can consume the available causality margin.
4. **Full-duplex audio device** — the selected device must expose both microphone input channels and headphone output channels to the same `sounddevice.Stream`.

On macOS, the built-in microphone and a separate headphone output may appear as different devices. An Audio MIDI Setup **Aggregate Device** may be needed to present them as one full-duplex device. Match sample rates and configure drift correction where appropriate. Confirm the channel mapping with `python3 -m swanc devices` before calibration.

The reference microphone must provide enough acoustic lead to compensate for capture, processing, and playback latency. The `feasibility` command provides an estimate, not a guarantee. Actual results depend on placement, headphone fit, acoustic response, and timing measurements.

> [!WARNING]
> Start with the operating-system output volume and headphone volume at a low level. The limiter operates on digital sample values; it is **not calibrated in dB SPL** and does not guarantee hearing safety. Stop immediately if the output becomes unexpectedly loud, unstable, or tonal.

## Installation

Python 3.10–3.12 is the recommended range in the project documentation. Compatibility also depends on the installed versions of PortAudio, `sounddevice`, NumPy, SciPy, Numba, and ONNX Runtime.

```bash
git clone <YOUR_REPOSITORY_URL>
cd soft_anc_mac

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install the additional training/export dependencies only when training or exporting the model:

```bash
pip install -r requirements-train.txt
```

`requirements.txt` contains the runtime dependencies. `requirements-train.txt` adds PyTorch and ONNX.

## Quick start: offline verification

No audio hardware is needed for the offline test suite:

```bash
python3 -m swanc selftest
```

The following commands are also useful during development:

```bash
# List audio devices and their available channel counts / reported latencies
python3 -m swanc devices

# Estimate the timing / causality budget from measured system latency
python3 -m swanc feasibility --latency-ms 10 --lead-cm 30

# Compare ANC OFF, simple phase inversion, and FxLMS in the simulated plant
python3 -m swanc sim --latency-ms 5 --lead-ms 1

# Generate synthetic sessions to check the data pipeline only
python3 -m swanc synth --out sessions_synth --n 12
python3 -m swanc validate --root sessions_synth
```

Synthetic sessions are for pipeline and software tests. They are not evidence of real-world ANC performance and should not be treated as a substitute for recordings from the target hardware.

## Hardware workflow

The examples below use placeholders. Replace the device index, channel numbers, and file paths with values from the target setup.

### 1. Identify the full-duplex device

```bash
python3 -m swanc devices
```

Select a device that exposes the reference-microphone input, error-microphone input, and headphone output channels. In the examples below, `0` is used as the reference input channel, `1` as the error input channel, and output channels `0` and `1` as the headphone outputs. These values are examples only.

### 2. Check the timing budget

```bash
python3 -m swanc feasibility --latency-ms <MEASURED_LATENCY_MS> --lead-cm <REFERENCE_MIC_LEAD_CM>
```

`--latency-ms` should be replaced with a measured or otherwise justified end-to-end system latency estimate. `--lead-cm` is the distance by which the reference microphone is ahead of the ear in the direction of sound propagation. This calculation is a feasibility guide, not a substitute for an acoustic measurement.

### 3. Calibrate the secondary path

Wear the headphones and place the error microphone in its intended measurement position. Keep the output level low and the environment as quiet as practical.

```bash
python3 -m swanc calibrate \
  --dev <FULL_DUPLEX_DEVICE> \
  --err-ch 1 \
  --out-ch 0 1 \
  --amp 0.03 \
  --out-file calibration.json
```

The calibration routine plays a low-level band-limited excitation (40–3,000 Hz by default), records the error-microphone response, estimates the impulse response, separates the delay from a short FIR response, and calculates coherence. By default, calibration is rejected when mean coherence is below `0.8`. The excitation amplitude is capped in code at `0.05`.

Recalibrate after changing the audio device, sample rate, output channel routing, headphone position, or error-microphone position. The runtime rejects a calibration file whose sample rate does not match the configured runtime sample rate.

### 4. Record an ANC-OFF session

```bash
python3 -m swanc record \
  --dev <FULL_DUPLEX_DEVICE> \
  --ref-ch 0 \
  --err-ch 1 \
  --seconds 60 \
  --root sessions \
  --condition steady_low_frequency \
  --note "Describe the recording setup"
```

Record multiple sessions across the noise conditions, microphone placements, and wearing conditions that the model is expected to encounter. The session metadata is part of the training and evaluation record.

### 5. Run FxLMS without a learned model first

```bash
python3 -m swanc anc \
  --dev <FULL_DUPLEX_DEVICE> \
  --ref-ch 0 \
  --err-ch 1 \
  --out-ch 0 1 \
  --calibration calibration.json \
  --gain 0.2
```

The controller starts with a default three-second ANC-OFF baseline measurement. It then ramps the controller output in. Begin with a low `--gain` setting and verify the channel routing, residual level, limiter activity, and watchdog load before increasing anything.

### 6. Validate data and train the TCN

```bash
python3 -m swanc validate --root sessions
python3 -m swanc train \
  --data sessions \
  --out models/anc_tcn.onnx \
  --epochs 30
```

The training code requires at least three sessions to create train/validation/test splits, but **six or more valid sessions are recommended** so that all three splits are non-empty with the current split logic. The split is performed by session ID before windows are generated, reducing leakage between recordings from the same session.

The training run compares the model's future-reference prediction error with an AR(32) predictor and a zero-prediction baseline on held-out sessions. It exports:

- `models/anc_tcn.onnx` — model weights for runtime inference
- `models/anc_tcn.onnx.stats.json` — feature statistics used by the OOD validator
- `models/anc_tcn.onnx.meta.json` — training split, evaluation metrics, and provenance metadata

### 7. Run model-assisted FxLMS

```bash
python3 -m swanc anc \
  --dev <FULL_DUPLEX_DEVICE> \
  --ref-ch 0 \
  --err-ch 1 \
  --out-ch 0 1 \
  --calibration calibration.json \
  --model models/anc_tcn.onnx \
  --record-root sessions \
  --condition steady_low_frequency \
  --gain 0.2
```

Model inference is optional. Without `--model`, the runtime uses FxLMS alone. With a model, inference runs outside the audio callback at approximately 50 ms intervals. The model output is validated and converted to bounded `ControlParams` before it reaches the controller.

### Runtime keyboard commands

| Input | Action |
|---|---|
| `b` | Toggle ANC manually on/off |
| `r` | Rearm after a latched trip, reset controller state, and measure a new baseline |
| `g 0.2` | Set master output gain, clamped to the range `0.0–1.0` |
| `Ctrl+C` | Stop the runtime and flush the optional recording session |

A safety trip is latched. The controller does not automatically reactivate after a trip; use `r` only after investigating and correcting the cause.

## Training data format

Each recording is stored as a separate session directory:

```text
sessions/
└── <session_id>/
    ├── metadata.json
    ├── reference_mic.wav
    ├── error_mic.wav
    ├── control_output.wav
    ├── labels.json          # optional
    └── calibration.json     # optional
```

The WAV files store float32 mono streams at the session sample rate. `metadata.json` records the session ID, sample rate, device profile, microphone positions, ANC state, noise condition, block size, latency fields, wearing condition, notes, and dropped-block count.

The `record` command captures an ANC-OFF reference/error pair and records a zero control channel. The `anc --record-root ...` option records the reference, error, and actual controller-output signals while ANC is running. Synthetic sessions can also be generated with `synth`, but they must remain clearly separated from real recordings during evaluation.

Only collect audio with appropriate consent. Avoid recording private conversations or other personal content. Define a retention and deletion policy for session recordings before collecting data from other people.

## Safety mechanisms

The current `swanc` implementation includes:

- **Input health checks:** detects NaN/Inf, excessive clipping, and sustained input dropout on both microphone channels.
- **Output limiting:** applies RMS, sample-to-sample slew-rate, and peak limits to the control signal.
- **Stability monitoring:** compares the error/reference power ratio against the ANC-OFF baseline and trips on sustained divergence.
- **No-improvement monitoring:** after warm-up, trips if the residual ratio remains worse than the baseline threshold for the configured duration.
- **Watchdog:** monitors callback execution time against the audio-block deadline and observes device xrun indicators.
- **Latched bypass:** fades the output down and records the trip reason; manual rearming and a new baseline are required before restarting.
- **Model output validation:** clamps model outputs, gates gain by confidence, reduces control under OOD conditions, and falls back when inference output is invalid or stale.

Default safety values are experimental starting points, not certified limits. The digital peak/RMS thresholds do not represent calibrated acoustic pressure and do not establish a safe listening level.

## Testing and validation status

Run the offline test suite with:

```bash
python3 -m swanc selftest
```

For the uploaded source snapshot used to prepare this documentation, the test command completed with `ALL OK`. The suite exercises secondary-path estimation, FxLMS behavior at several simulated delays, controller baseline handling, output limiting, divergence/no-improvement/dropout trips, watchdog behavior, model-output validation, a fake-device runtime callback, session storage, window alignment, and session-level splitting.

This result is **software-level validation only**. It does not demonstrate that the system reduces sound pressure at a listener's ear on real hardware. Before making a performance claim, perform repeated measurements under matched conditions for at least:

1. ANC OFF baseline
2. FxLMS-only ANC
3. TCN-assisted FxLMS ANC

Keep the headphone, fit, microphone positions, audio routing, noise source, and measurement procedure fixed. Report frequency-dependent residual levels and repeatability, not just subjective impressions or simulated dB values.

The runtime is a Python/NumPy prototype. Its callback cannot guarantee zero dynamic allocation, and passing offline tests does not guarantee real-time deadlines on every Mac or audio device. Monitor callback load and xrun events. If deadline misses persist, move the time-critical audio/DSP path to a real-time-capable native implementation, for example C or C++.

## Repository layout

```text
soft_anc_mac/
├── swanc/                         # Current primary learning-assisted FxLMS implementation
│   ├── __main__.py                 # CLI entry point
│   ├── audio.py                    # Device access, secondary-path calibration, recording
│   ├── runtime.py                  # Audio callback and background loops
│   ├── model_runtime.py             # ONNX inference and output validation
│   ├── config.py                   # DSP and safety defaults
│   ├── anc/                        # FxLMS, controller, FIR and secondary-path tools
│   ├── ml/                         # Causal TCN, windows, dataset, losses and training
│   ├── safety/                     # Input/stability/watchdog monitors, limiter and bypass
│   ├── data/                       # Session format and ring buffers
│   └── sim/                        # Simulated acoustic plant and comparison baselines
├── docs/
│   └── ARCHITECTURE.md             # Detailed Mermaid architecture
├── tests/
│   └── test_swanc.py               # Offline tests for the current implementation
├── anc/                            # Earlier prototype (separate implementation path)
├── run.py                          # Earlier prototype CLI
├── training/                       # Earlier prototype's noise-classifier training
├── README.md
├── README_SWANC.md
├── README_LEGACY.md
├── requirements.txt
└── requirements-train.txt
```

The current implementation is launched with `python3 -m swanc ...`. The older `anc/`, `run.py`, and `training/train_classifier.py` path is separate and is documented in [README_LEGACY.md](README_LEGACY.md).

## Technical foundations and project-specific contributions

The project uses established techniques including Active Noise Control, feedforward control, FIR adaptive filtering, FxLMS, causal temporal convolutional networks, and ONNX Runtime. The project does not claim to have invented these underlying methods.

The project-specific work in this repository is the implementation and integration of the `swanc` system: its ANC-oriented recording/session format, causal preprocessing shared by training and inference, project-specific TCN implementation and training/export pipeline, bounded model-output interface to the FxLMS controller, secondary-path calibration workflow, runtime safety layer, simulation harness, and offline test coverage. Claims about originality or performance should be limited to what the source code and repeatable experiments demonstrate.

## License

No repository license file is present in the supplied project snapshot. Add a `LICENSE` file before public distribution and check the licenses of datasets, dependencies, and any third-party assets used by the project.
