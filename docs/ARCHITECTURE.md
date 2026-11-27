# SWANC Architecture

This document describes the implementation found in the supplied `softANC` source snapshot. The Mermaid diagrams are intended to render in GitHub Markdown. This document describes the current code, not an aspirational design.

## 1. Implementation boundaries

The repository contains two separate implementation paths:

| Path | Entry point | Purpose |
|---|---|---|
| Current primary implementation | `python3 -m swanc ...` | Feedforward ANC using reference/error microphones, FxLMS, an optional TCN assistance path, and safety controls |
| Earlier prototype | `python3 run.py ...` | Earlier single-microphone predictive anti-noise experiments and adaptive audio masking |

The `swanc` package does not call the root-level `anc/` package as its real-time controller. The current controller is in `swanc/anc/`. The root-level `anc/`, `run.py`, and `training/train_classifier.py` belong to the older prototype.

## 2. System overview and data flow

```mermaid
flowchart TB
    subgraph Physical[Physical acoustic system]
        NOISE[External noise source]
        REF[Reference microphone]
        D[Primary noise at the ear]
        ERR[Error microphone near the ear]
        HP[Wired headphone transducer]
        SEC[Secondary acoustic path<br/>speaker + ear cup + microphone placement]
        NOISE --> REF
        NOISE --> D --> ERR
        HP --> SEC --> ERR
    end

    subgraph AudioIO[Audio I/O boundary]
        STREAM[sounddevice.Stream<br/>PortAudio / CoreAudio]
        CALLBACK[ANCRuntime.process<br/>one callback per audio block]
        STREAM --> CALLBACK
    end

    subgraph Fast[Fast control loop]
        HEALTH[InputHealthMonitor<br/>reference and error channels]
        CTRL[FeedforwardANC.process_block]
        BASE[ANC-OFF baseline measurement]
        FX[FxLMS.process<br/>FIR control filter + filtered reference]
        GAIN[Master gain x model gain limit]
        LIMIT[OutputLimiter<br/>RMS + slew + peak]
        RAMP[BypassController.ramp<br/>fade in / fade out]
        STAB[StabilityMonitor<br/>baseline error/reference power ratio]
        WD[Watchdog<br/>callback deadline + xrun]
        CALLBACK --> HEALTH --> CTRL --> BASE
        BASE -->|baseline complete| FX
        BASE -->|baseline still running| ZERO[Zero control output]
        CTRL -->|run phase| FX
        FX --> GAIN --> LIMIT --> RAMP
        CTRL --> STAB
        CALLBACK --> WD
        WD -. safety trip .-> RAMP
        HEALTH -. fatal input fault .-> RAMP
        STAB -. divergence / no improvement .-> RAMP
    end

    subgraph Async[Asynchronous model loop]
        HIST[HistoryRing<br/>reference / error / control]
        PRE[build_input_from_history<br/>causal filter + decimation + normalization]
        TCN[ANCNet<br/>causal TCN in ONNX Runtime]
        VALID[ModelOutputValidator<br/>range + confidence + OOD + stale fallback]
        PARAM[ControlParams<br/>mu_scale + gain_limit + confidence + OOD]
        PRED[Future-reference prediction head]
        CALLBACK --> HIST --> PRE --> TCN --> VALID --> PARAM --> CTRL
        TCN -. prediction head is not wired to output synthesis .-> PRED
    end

    subgraph Logging[Optional recording loop]
        BR[BlockRing<br/>non-blocking handoff]
        WR[SessionWriter<br/>background writer thread]
        FILES[reference_mic.wav<br/>error_mic.wav<br/>control_output.wav<br/>metadata.json]
        CALLBACK --> BR --> WR --> FILES
    end

    REF --> STREAM
    ERR --> STREAM
    RAMP --> STREAM --> HP
```

### 2.1 Signal definitions

| Signal / parameter | Source | Purpose |
|---|---|---|
| `x` / reference | Reference microphone channel | Reference input for FxLMS and the TCN |
| `e` / error | Error microphone channel | Residual acoustic error; used for FxLMS adaptation and stability monitoring |
| `u` / control | FxLMS controller output | Signal routed to the headphone output channels |
| `ŝ` / secondary path | Calibration measurement | Estimated path from the headphone transducer to the error microphone |
| `mu_scale` | TCN output after validation | Multiplier on the FxLMS adaptation step size |
| `gain_limit` | TCN output after validation | Upper bound multiplied into the controller output gain |
| `pred` | TCN prediction head | Near-future reference waveform estimate; currently not connected to output synthesis |

The sign convention in `swanc/anc/fxlms.py` is:

\[
 e[n] = d[n] + (s * u)[n]
\]

where `d` is the primary noise at the error microphone, `s` is the physical secondary path, and `u` is the headphone control signal.

## 3. Runtime threads and callback sequence

```mermaid
sequenceDiagram
    autonumber
    participant CLI as swanc CLI
    participant RT as ANCRuntime
    participant DEV as Full-duplex audio device
    participant CTRL as FeedforwardANC
    participant FX as FxLMS
    participant SAFE as Safety layer
    participant HIST as HistoryRing
    participant ML as Model thread
    participant TCN as ONNX TCN
    participant VAL as ModelOutputValidator
    participant REC as Recording thread
    participant HP as Headphone output

    CLI->>RT: calibration file + optional model path + config
    RT->>RT: load secondary path and initialize controller
    RT->>RT: warm up Numba/DSP code before stream start
    RT->>DEV: open sounddevice.Stream

    par Fast audio callback
        loop Every audio block
            DEV->>RT: input block (reference, error)
            RT->>CTRL: process_block(x, e)
            alt baseline phase (default 3 seconds)
                CTRL->>CTRL: update baseline power statistics
                CTRL-->>RT: zero control output
            else run phase
                CTRL->>FX: process(x, e, adapt, mu_scale)
                FX-->>CTRL: control block u
                CTRL->>SAFE: output gain, limiter and stability checks
                SAFE-->>CTRL: bounded / faded output
                CTRL-->>RT: output block
            end
            RT->>HIST: push [reference, error, control]
            opt recording enabled
                RT->>REC: push block into BlockRing
            end
            RT->>DEV: write control signal to selected output channels
            DEV->>HP: play control signal
        end
    and Model adaptation loop
        loop Approximately every 50 ms
            ML->>HIST: read latest history window
            ML->>ML: causal preprocessing and feature extraction
            ML->>TCN: infer 3-channel model window
            TCN-->>ML: pred, confidence, mu_scale, gain_limit
            ML->>VAL: validate outputs and calculate OOD score
            VAL-->>ML: bounded ControlParams or fallback values
            ML->>CTRL: set_params(ControlParams)
        end
    and Optional recording loop
        loop Approximately every 100 ms
            REC->>REC: drain queued blocks
            REC->>REC: write float32 WAV streams
        end
    end

    Note over SAFE,HP: A safety trip sets the bypass target to zero; the output fades down and the trip reason remains latched.
    CLI->>RT: Ctrl+C
    RT->>REC: flush ring buffer and close session files
    RT->>DEV: close stream
```

### 3.1 Work performed by the audio callback

`ANCRuntime.process()` performs the time-critical block work:

1. Extract the configured reference and error input channels.
2. Call `FeedforwardANC.process_block()`.
3. Clear the output buffer and copy the mono control block to the selected output channel(s).
4. Push `[reference, error, control]` into the history ring.
5. Optionally push the same block into the recording ring.
6. Report processing duration and input/output xrun status to the watchdog.

Model inference, WAV writing, and terminal input run outside the audio callback. The Python/NumPy callback can still allocate temporary arrays; the implementation does not guarantee allocation-free or hard real-time behavior. Passing offline tests does not prove that a target audio device will meet every callback deadline.

## 4. Fast controller block flow

```mermaid
flowchart TD
    START([process_block x, e]) --> HEALTH[Update reference and error InputHealthMonitor]
    HEALTH --> VALID{Input status}
    VALID -->|NaN / sustained dropout| TRIP[Latch safety trip]
    VALID -->|Clipping| FREEZE[Freeze adaptation for this block]
    VALID -->|Healthy| PHASE{Controller phase}

    FREEZE --> PHASE
    PHASE -->|baseline| BASE[Output zero; update baseline statistics when healthy]
    BASE --> HIST[Call FxLMS without adaptation to maintain input history]
    HIST --> DONE{Baseline timer finished?}
    DONE -->|No| ZERO[Return zero output]
    DONE -->|Yes, valid baseline| ACTIVE[Set phase to run and request activation]
    DONE -->|Yes, no valid baseline| FAIL[Latch baseline failure]

    PHASE -->|run| RAMP[Get current bypass fade gain]
    ACTIVE --> RAMP
    RAMP --> ADAPT[Adapt only when healthy, fully on,<br/>limiter inactive, and gain_limit >= 0.999]
    ADAPT --> FX[FxLMS block processing<br/>secondary-path filtered reference]
    FX --> GAIN[Multiply by master gain and model gain_limit]
    GAIN --> FINITE{Output finite?}
    FINITE -->|No| RESET[Trip, reset FxLMS, replace with zero]
    FINITE -->|Yes| LIMIT[Apply RMS / slew / peak limiter]
    RESET --> LIMIT
    LIMIT --> MON[Update stability monitor]
    MON --> CHECK[Check residual trend and coefficient energy]
    CHECK --> OUT[Multiply by bypass fade gain]

    TRIP --> OUT
    FAIL --> OUT
    ZERO --> OUT
    OUT --> END([Return output block])
```

During the baseline phase, the controller emits zero output and does not adapt FxLMS; it calls the filter with adaptation disabled so the input history is maintained. During the run phase, adaptation is frozen when the microphones are unhealthy, the bypass is not fully on, the output limiter is active, or `gain_limit` is below `0.999`.

## 5. FxLMS control loop

The controller is a normalized FxLMS implementation with a finite-length FIR control filter. The code approximates the secondary path as a pure delay plus a short FIR response.

The reference signal is filtered by the secondary-path estimate:

\[
 x_f[n] = \sum_k \hat{s}[k] x[n - D - k]
\]

The control signal is generated by the adaptive FIR filter:

\[
 u[n] = \sum_k w[k] x[n-k]
\]

The implementation updates each coefficient using the filtered reference and measured error, with leakage, normalization, and coefficient clipping:

\[
 w_k \leftarrow (1-\lambda)w_k -
 \frac{\mu\,e[n]x_f[n-k]}{\epsilon + \sum_j x_f[n-j]^2}
\]

The actual step size is limited by the configured `mu`, a delay-dependent `mu_cap`, and the model-provided `mu_scale`:

\[
 \mu_{effective} = \min(\mu, \mu_{cap})\,\mu_{scale}
\]

Current default configuration in `swanc/config.py`:

| Parameter | Default | Meaning |
|---|---:|---|
| Sample rate | 48,000 Hz | Audio stream sample rate |
| Block size | 64 frames | Audio callback block size |
| Control FIR taps | 256 | FxLMS control filter length |
| Base `mu` | 0.004 | Configured adaptation step size before the delay cap and model scale |
| Leakage | `1e-5` | Coefficient leakage |
| Coefficient limit | 2.0 | Absolute coefficient bound |
| Secondary-path FIR taps | 128 | Short secondary-path model length, excluding extracted pure delay |
| Maximum extracted delay | 8,192 samples | Calibration delay clamp |

These are experimental starting values, not universal tuning recommendations.

## 6. Safety state machine

```mermaid
stateDiagram-v2
    [*] --> Baseline: runtime starts
    Baseline --> Active: baseline complete and valid inputs
    Baseline --> LatchedBypass: invalid baseline or fatal input fault

    Active --> ManualBypass: user command b / OFF
    ManualBypass --> Active: user command b / ON, no latched trip

    Active --> LatchedBypass: divergence or sustained no improvement
    Active --> LatchedBypass: input dropout / NaN / invalid output
    Active --> LatchedBypass: repeated deadline miss or device xrun
    ManualBypass --> LatchedBypass: safety trip

    Active --> Baseline: user command r / reset and remeasure
    LatchedBypass --> Baseline: user command r / rearm and remeasure

    Active --> [*]: shutdown
    ManualBypass --> [*]: shutdown
    LatchedBypass --> [*]: shutdown
```

A latched trip is not cleared by the normal `b` toggle. The `r` command rearms the bypass, resets the FxLMS filter and limiter, clears selected counters, and starts a new baseline measurement. There is no automatic reactivation after a safety trip.

### 6.1 Safety defaults

Values below are from `swanc/config.py` and are experimental defaults.

| Setting | Default | Behavior |
|---|---:|---|
| Baseline duration | 3.0 s | ANC-OFF reference/error power ratio measurement |
| Peak limit | 0.25 | Absolute digital control-sample limit |
| RMS limit | 0.08 | Smoothed output RMS limit |
| RMS window | 50 ms | RMS estimation time constant/window setting |
| Slew limit | 0.05 | Maximum sample-to-sample control change |
| Bypass fade | 50 ms | Fade time for activation and bypass |
| Divergence threshold | +6 dB for 300 ms | Trips when the residual/reference ratio exceeds the baseline threshold |
| No-improvement threshold | +0.7 dB for 3 s | Trips after warm-up if the residual ratio remains worse than baseline |
| Warm-up | 8 s | Time allowed for the controller to settle before no-improvement evaluation |
| Input dropout | 200 ms | Sustained near-silence detection threshold |
| Watchdog | 5 misses in a 100-block window | Repeated deadline misses or xrun detection |

The limiter values are digital full-scale sample thresholds. They are not SPL measurements and do not guarantee hearing safety.

## 7. Secondary-path calibration

The secondary path is the acoustic/electroacoustic path from the headphone output to the error microphone. FxLMS needs an estimate of this path to calculate the filtered reference signal.

```mermaid
flowchart TD
    START([swanc calibrate]) --> CHECK[Check device and input/output channel indices]
    CHECK --> EX[Generate low-level band-limited excitation<br/>default: 40-3,000 Hz, 8 s, amplitude 0.03]
    EX --> PLAY[Play excitation on selected headphone output channels]
    PLAY --> CAP[Capture the error-microphone response]
    CAP --> EST[Frequency-domain regularized transfer estimate]
    EST --> COH[Calculate mean coherence over 40-3,000 Hz]
    COH --> PASS{Coherence >= 0.8?}
    PASS -->|No| REJECT[Reject save by default<br/>check mic placement, channel mapping, and noise]
    PASS -->|Yes| SPLIT[Separate estimated pure delay<br/>from a short FIR response]
    SPLIT --> SAVE[Write calibration.json<br/>sample rate, delay, h, coherence]
    SAVE --> LOAD[Load during ANCRuntime initialization]
    LOAD --> FX[FxLMS.set_secondary_path]
```

The code defaults to an 8-second excitation with amplitude `0.03`, band-limited to 40–3,000 Hz. The amplitude is capped at `0.05`. The mean coherence acceptance threshold is `0.8` unless `--force` is used. `split_delay()` extracts a pure delay and a 128-tap response by default.

The runtime stops if the calibration sample rate does not match the configured sample rate. Recalibrate whenever the audio device, sample rate, output routing, headphone fit, or error-microphone placement changes.

## 8. TCN input, inference, and validation

### 8.1 Input preprocessing

```mermaid
flowchart LR
    HIST[HistoryRing: latest ref / error / control samples]
    --> LP[Causal low-pass filter]
    --> DEC[Decimate by 6<br/>48 kHz to 8 kHz]
    --> WIN[Latest 1,024 model samples<br/>128 ms]
    --> NORM[Normalize all channels<br/>by reference-channel RMS]
    --> TCN[Causal TCN<br/>hidden 32 / kernel 3 / dilations 1..256]

    TCN --> PRED[pred: next 32 reference samples]
    TCN --> CONF[conf: 0..1]
    TCN --> MU[mu_scale: 0.25..2.0]
    TCN --> GAIN[gain_limit: 0..1]
    CONF --> VAL[ModelOutputValidator]
    MU --> VAL
    GAIN --> VAL
    FEAT[Seven-band log-energy features] --> VAL
    VAL --> PARAM[ControlParams]
    PARAM --> CTRL[FeedforwardANC.set_params]
```

`swanc/ml/windows.py` is shared by training and inference. Its current constants are:

| Constant | Value | Meaning |
|---|---:|---|
| `SR` | 48,000 Hz | Source sample rate |
| `DECIM` | 6 | Decimation factor |
| `MODEL_SR` | 8,000 Hz | Model sample rate |
| `WIN` | 1,024 | Model input length (128 ms) |
| `HORIZON` | 32 | Prediction length (4 ms) |
| `HOP` | 256 | Training-window stride at model rate (32 ms) |
| `MARGIN` | 512 source samples | Extra history for filter transient handling |

A causal eighth-order low-pass filter is applied before decimation. The three channels are normalized using the reference-channel RMS, preserving their relative channel levels. The OOD feature vector contains seven log-energy bands centered at 31, 62, 125, 250, 500, 1,000, and 2,000 Hz, with its mean removed to emphasize spectral shape.

### 8.2 Current TCN structure

`ANCNet` uses:

- a causal 1-D convolution input projection from 3 channels to 32 hidden channels;
- nine residual TCN blocks with dilations `1, 2, 4, 8, 16, 32, 64, 128, 256`;
- kernel size 3 in the dilated convolution;
- per-time-step channel LayerNorm and GELU activation;
- four output heads: `pred`, `conf`, `mu_scale`, and `gain_limit`.

The receptive field reported by the model is 1,023 model samples, approximately 127.9 ms at 8 kHz. The model outputs 32 future-reference samples, i.e. a 4 ms prediction horizon.

### 8.3 Output validation and fallback

`ModelOutputValidator` does not pass raw model values directly to the DSP controller.

- `conf` is clamped to `[0, 1]`.
- `mu_scale` is clamped to `[0.25, 2.0]`.
- `gain_limit` is clamped to `[0, 1]`.
- Confidence applies a smoothstep gain gate between confidence values `0.3` and `0.6`.
- OOD score is the mean absolute feature z-score relative to the training feature statistics. The default OOD threshold is `3.5`.
- When OOD exceeds the threshold, the gain is halved and `mu_scale` is capped at `0.5`. Ten consecutive OOD windows set a recalibration-request flag.
- Missing or invalid outputs fall back to the last valid parameters. If the last valid result becomes older than `0.5` seconds, the fallback caps gain at `0.5` and `mu_scale` at `1.0`.

The current runtime records a recalibration-request event; it does not automatically perform a new acoustic calibration.

### 8.4 The prediction head is auxiliary in the current runtime

The TCN's `pred` head estimates the next 32 reference-microphone samples. The current `ModelOutputValidator` and controller do not use this predicted waveform to synthesize or add to the headphone output. The output waveform is generated by FxLMS. The model-assisted path currently influences the controller through `mu_scale` and `gain_limit`, after validation.

## 9. Data collection and training pipeline

```mermaid
flowchart TD
    subgraph Sources[Session sources]
        OFF[swanc record<br/>ANC-OFF baseline]
        RUN[swanc anc --record-root<br/>FxLMS or model-assisted run]
        SYN[swanc synth<br/>simulation-only sessions]
    end

    OFF --> STORE[Session directory]
    RUN --> STORE
    SYN --> STORE
    STORE --> VALIDATE[validate_session<br/>length / sample rate / finite values / clipping<br/>silence / dropped blocks]
    VALIDATE --> SPLIT[Split by session ID<br/>train / validation / test]
    SPLIT --> INDEX[index_windows]
    INDEX --> PREP[Shared causal preprocessing<br/>make_input + make_target]
    PREP --> DATASET[SessionWindowDataset]
    DATASET --> TRAIN[Train ANCNet]

    TRAIN --> LPRED[Prediction MSE]
    TRAIN --> LCONF[Confidence BCE<br/>target derived from prediction error]
    TRAIN --> LREG[Regularize mu and gain<br/>toward 1.0]
    LPRED --> LOSS[Weighted total loss<br/>1.0 prediction + 0.2 confidence + 0.01 regularization]
    LCONF --> LOSS
    LREG --> LOSS
    LOSS --> VAL[Validation each epoch<br/>select lowest validation prediction MSE]
    VAL --> TEST[Held-out test sessions<br/>compare model vs AR(32) vs zero predictor]
    TEST --> EXPORT[Export ONNX + statistics + metadata]
    EXPORT --> ARTIFACTS[.onnx / .stats.json / .meta.json]
    ARTIFACTS --> INFER[ModelRuntime CPU inference]
```

### 9.1 Session schema

A session directory contains:

```text
<session_id>/
├── metadata.json
├── reference_mic.wav
├── error_mic.wav
├── control_output.wav
├── labels.json          # optional
└── calibration.json     # optional
```

The WAV files are mono float32 signals. The metadata includes sample rate, device profile, microphone positions, headphone connection, ANC state, noise condition, block size, latency fields, wearing condition, notes, schema version, and dropped-block count.

### 9.2 Current loss and label status

| Head | Current target / loss | Status |
|---|---|---|
| `pred` | Future reference samples, trained with MSE | Directly supervised |
| `conf` | Soft target derived from prediction error, trained with binary cross-entropy | Supervised indirectly from prediction accuracy |
| `mu_scale` | Regularized toward `1.0` | No measured optimal-step-size labels yet |
| `gain_limit` | Regularized toward `1.0` | No measured optimal-output-gain labels yet |

The current learning objective directly teaches future-reference prediction. It does not yet teach the controller heads an experimentally validated optimal ANC policy. To make that claim, the project needs measured controller targets or a validated optimization/reward objective and separate evaluation.

### 9.3 Split policy and synthetic data

The current split ratio is 70% train, 15% validation, and 15% test by session ID. Windows are generated only after the session split, which avoids placing windows from the same recording in multiple splits. The training script checks for at least three sessions; with the current split rounding, six or more valid sessions are recommended to ensure that train, validation, and test are all populated.

Synthetic sessions are useful for checking file formats and the training/export pipeline. Results from synthetic-only training are not evidence of performance on real headphones or real acoustic environments. The export metadata records whether all training sessions are synthetic.

## 10. Module map

| Path | Responsibility | Main symbols |
|---|---|---|
| `swanc/__main__.py` | CLI routing | `main()` |
| `swanc/runtime.py` | Audio callback, model loop, recording loop | `ANCRuntime`, `HistoryRing` |
| `swanc/audio.py` | Device inspection, calibration, ANC-OFF recording | `device_info`, `run_calibration`, `run_record` |
| `swanc/config.py` | DSP and safety defaults | `ANCConfig`, `SafetyConfig` |
| `swanc/anc/controller.py` | Block-level controller and safety integration | `FeedforwardANC` |
| `swanc/anc/fxlms.py` | Normalized FxLMS FIR adaptation | `FxLMS` |
| `swanc/anc/fir.py` | FIR helper | `FIRFilter` |
| `swanc/anc/secondary_path.py` | Secondary-path identification, delay split, calibration file I/O | `identify`, `split_delay`, `save_calibration`, `load_calibration` |
| `swanc/anc/params.py` | Model-to-controller parameter container | `ControlParams` |
| `swanc/model_runtime.py` | ONNX session, inference input, output validation | `ModelRuntime`, `ModelOutputValidator` |
| `swanc/ml/model.py` | Project causal TCN | `ANCNet` |
| `swanc/ml/windows.py` | Causal preprocessing, windows, targets, splits, baselines | `make_input`, `make_target`, `split_sessions` |
| `swanc/ml/dataset.py` | Session-window dataset | `SessionWindowDataset` |
| `swanc/ml/losses.py` | Multi-head training objective | `total_loss` |
| `swanc/ml/train.py` | Training, evaluation, ONNX export | `run` |
| `swanc/ml/synth.py` | Synthetic session generator | `make_synthetic_sessions` |
| `swanc/safety/monitors.py` | Input, stability, and deadline monitoring | `InputHealthMonitor`, `StabilityMonitor`, `Watchdog` |
| `swanc/safety/limiter.py` | RMS, slew, and peak output limits | `OutputLimiter` |
| `swanc/safety/bypass.py` | Fade control and trip latch | `BypassController` |
| `swanc/data/session.py` | Session storage, loading, validation | `SessionWriter`, `validate_session` |
| `swanc/data/ring.py` | Callback-to-writer ring buffer | `BlockRing` |
| `swanc/sim/` | Simulated plant and comparison baselines | `Plant`, `compare` |

## 11. CLI reference

| Command | Purpose |
|---|---|
| `python3 -m swanc devices` | List audio devices, channel counts, sample rate, and reported latencies |
| `python3 -m swanc feasibility` | Estimate timing/causality budget from system latency and reference-mic lead distance |
| `python3 -m swanc sim` | Compare ANC OFF, simple inversion, and FxLMS on the simulated plant |
| `python3 -m swanc synth` | Generate synthetic sessions for pipeline tests |
| `python3 -m swanc validate` | Validate recorded session files |
| `python3 -m swanc train` | Train/evaluate the TCN and export ONNX |
| `python3 -m swanc calibrate` | Estimate the headphone-to-error-microphone secondary path |
| `python3 -m swanc record` | Record an ANC-OFF reference/error session |
| `python3 -m swanc anc` | Run FxLMS with optional TCN assistance |
| `python3 -m swanc selftest` | Run offline integration tests |

## 12. Verification status and known limitations

The supplied source snapshot was tested with `python3 -m swanc selftest`; it completed with `ALL OK`. The tests cover:

- simulated secondary-path estimation and coherence;
- FxLMS sign convention and convergence under several simulated system delays;
- controller baseline handling and safety integration;
- output limiting under aggressive adaptation;
- divergence, no-improvement, and microphone-dropout bypass behavior;
- watchdog and input-health monitoring;
- model-output range, confidence, OOD, and fallback behavior;
- a fake-device `ANCRuntime.process` callback path and ring-buffer recording;
- session storage, session-level splitting, and input/target window alignment.

These tests do not validate real hardware, sound-pressure reduction at the ear, headphone fit, or acoustic stability across users. Real-device evaluation should compare ANC OFF, FxLMS only, and TCN-assisted FxLMS under matched conditions. Measure residual spectra and repeat the tests across sessions and microphone placements.

The runtime is a Python prototype. The callback uses NumPy operations and temporary arrays, so hard real-time behavior is not guaranteed. The test output can show callback load approaching or exceeding the block deadline on a given machine. Monitor `status_line()` load and audio xruns on the target Mac. If deadline misses persist, port the time-critical audio/DSP path to native real-time code.

Additional current limitations:

- The primary runtime expects reference and error microphone inputs, plus headphone outputs, from one full-duplex device.
- The software does not currently mix system music or other playback audio with the anti-noise signal; selected output channels carry the controller signal.
- Bluetooth is not the target path because its additional buffering/latency can make the timing budget unfavorable.
- OOD detection can reduce gain and request recalibration, but the runtime does not perform automatic recalibration.
- The model's `mu_scale` and `gain_limit` heads lack direct labels from measured ANC performance.
- The TCN `pred` output is not currently used in the real-time anti-noise waveform path.

## 13. Suggested next engineering steps

1. Validate the full-duplex audio device, channel mapping, clock drift, and end-to-end latency on the target Mac.
2. Repeat secondary-path calibration with the headphones worn and quantify sensitivity to error-microphone placement.
3. Collect real sessions across multiple noise conditions and physical setups; keep train/validation/test split by session.
4. Evaluate TCN prediction against the AR(32) and zero predictors on held-out real sessions.
5. Develop measured, safety-constrained targets or a validated objective for `mu_scale` and `gain_limit`.
6. Run matched A/B tests to determine whether TCN assistance improves on FxLMS alone.
7. Profile worst-case callback execution time and move the fast path to C/C++ if necessary.
8. Add GUI controls, playback mixing, or more advanced feedback features only after the measured acoustic performance is repeatable.

## 14. Technical foundations and project-specific work

The implementation builds on established ANC, FxLMS, FIR adaptive filtering, causal TCN, and ONNX Runtime techniques. The project-specific engineering lies in the way these components are implemented and integrated in this repository: session-oriented data collection, shared causal training/inference preprocessing, the project TCN and export pipeline, bounded model-to-controller parameter transfer, secondary-path calibration, safety supervision, simulation code, and offline testing. The project does not claim invention of the underlying ANC principles or algorithm families.
