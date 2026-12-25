> **This repository is archived as the development history.** The maintained version is **[Aniruddha-Ray/deepfake-voice-guard](https://github.com/Aniruddha-Ray/deepfake-voice-guard)**: a clean layout with the final model, model card, demo guide, CI/CD and all later fixes. This repository keeps the full experiment history (runs 1-9, `audit.md`, `new_plan.md`) and is not updated any more.

# Real-Time Deepfake Voice Detection

A detector that listens to a phone call and tells a bank's security flow how likely the caller's voice is synthetic, within the first seconds of speech. It returns a score and one of three actions: **allow**, **verify** (ask for an extra check) or **escalate** (send to a human analyst). It never rejects a call by itself.

**Event:** PSB Hackathon Series 2026 · **Team:** BEing Techies · **Institution:** Indian Institute of Engineering Science and Technology, Shibpur
**Team members:** Antarikshya Mitra, Aniruddha Ray, Subhadip Bhunia

## Contents
- [What the system does](#what-the-system-does)
- [Final model and results](#final-model-and-results)
- [How it works](#how-it-works)
- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [Training and evaluation](#training-and-evaluation)
- [Deployment](#deployment)
- [Project history](#project-history)
- [Limits](#limits)
- [Where to read more](#where-to-read-more)
- [References](#references)

## What the system does
Voice cloning needs only seconds of sample audio, which threatens voice authentication and enables impersonation fraud on calls. This project turns an offline detector into a deployable, call-shaped service:

| Action | Score | Meaning |
|---|---|---|
| `allow` | below 0.0060 | nothing unusual |
| `verify` | 0.0060 or more | cheap step-up check (OTP, knowledge question) |
| `escalate` | 0.90 or more | strongest check, e.g. an agent call-back. **Never an automatic reject**: at 1 deepfake per 1,000 calls, about 96% of calls at this level would still be genuine people |

The score is a ranking value, not a probability. Levels are set for a banking policy: a missed fake costs far more than a verification, so about 1 in 10 genuine phone-line callers is asked to verify.

Around the detector there are two optional helpers, neither of which decides alone:
- **Explanation agent** (`audiodf explain`): SHAP attribution over 2 s x 4-band regions, a faithfulness check, and a plain-language reason from a template or an optional cloud LLM.
- **Scam-intent module** (`audiodf intent`): local Whisper transcript plus rules for credential requests, payment redirection and urgency. Intent can only raise the check, never lower it.

## Final model and results
**WavLM-Base+ alone (run 7, seed 0).** Top 4 transformer layers fine-tuned, attentive-statistics pooling, small classifier head. It scores 2 s windows (1 s hop); the call score is the mean over windows in the last 10 s, and the first verdict comes after 2 s of speech. Trained on ASVspoof 5 and ASVspoof 2019 LA (train + dev, 22 attack systems) with simulated phone impairments: noise, room echo, bursty packet loss, real codecs (Opus, MP3, Vorbis, G.711, narrowband) rendered with ffmpeg. Thresholds were tuned on attacks and speakers the model never trained on.

The deciding measure is **fakes missed at the verify level** (each set's verify level flags 10% of genuine ASVspoof 2021 callers). EER is reported but never decides.

| Test set | EER at 10 s | Fakes missed per 1,000 |
|---|---|---|
| ASVspoof 2021 LA eval (real phone channels) | 9.14% | 83 |
| Simulated calls v1 | 3.06% | 9 |
| Simulated calls + babble noise | 7.00% | 8 |
| Simulated calls v2 (held-out noise, real echo, unseen loss) | 10.78% | 6 |
| In-the-Wild (real-world deepfakes, never trained on) | 4.47% | 16 |
| ASVspoof 5 eval | 5.74% | n/a |
| ASVspoof 2019 LA eval | 5.33% | n/a |

Serving cost: about 53-63 ms per 10 s call on a laptop GPU (float16), roughly 235 simultaneous calls per GPU; a CPU handles about 5. Details, limits and licences: [MODEL_CARD.md](MODEL_CARD.md).

> The first prototype (`AudioDeepfakeModel.ipynb`, SVM + CNN-LSTM on ASVspoof 2019, 99.59% accuracy / 0.43% EER) used an easier benchmark and an older feature version. It is not reproducible with the current code and **not comparable** to the numbers above.

## How it works
```
audio chunks (0.5 s, 16 kHz PCM16)
   |  Kafka topic keyed by call_id      or      FastAPI  POST /predict | WS /stream/{call_id}
   v
CallSession (per call): skip silence before speech -> rolling 10 s buffer
   v
2 s windows, 1 s hop -> WavLM-Base+ -> P(fake) per window -> mean over the last 10 s
   v
risk engine: allow / verify / escalate   (thresholds stored in the model bundle)
   v
verdict JSON  (+ Prometheus metrics, optional explanation, optional scam-intent)
```
Key design points:
- **Identical preprocessing for both classes, mirrored in serving:** load, fill digital silence, VAD trim (-45 dBFS), then features. Training removes shortcuts such as bonafide clips having far more edge silence than spoofs. Codec augmentation never sees the label.
- **Honest evaluation:** attacks, speakers and test sets used for tuning are held out; test sets are scored once. `python -m audiodf audit` refuses training on hard data errors (duplicate IDs, speakers shared across splits, wrong format).
- **Earlier branches kept in code:** an SVM on MFCC/LFCC/MGDCC statistics and an RCNN (Log-Mel CNN + BiLSTM) can still be trained and fused (`--branches svm rcnn wavlm`), as can an experimental Whisper-encoder branch. Once WavLM was present they added nothing on eval, so the served model is WavLM alone.
- **Experimental, not served:** a channel-quality gate (`audiodf/gating`), a classical denoising front end (tested and rejected: it made every call set worse).

## Repository layout
```
src/
  audiodf/
    config.py            settings (defaults + YAML + AUDIODF_* env overrides)
    data/                audio, protocols (ASV5/2019/2021), VAD, augmentation, impairments (noise, echo, packet loss),
                         ffmpeg codecs, call simulation, integrity audit, noise bank
    features/            SVM and RCNN features
    models/              wavlm.py (final), whisper.py, svm.py, rcnn.py, ensemble.py
    training/            pipeline.py and per-branch trainers
    evaluation/          metrics, benchmark, channel report, call thresholds, live check, serving cost, stream eval
    inference/           engine.py (scoring + fusion), session.py (per-call streaming state)
    serving/api.py       FastAPI: /predict, /explain, /health, /metrics, WS /stream/{call_id}
    streaming/           Kafka producer/consumer and processor
    explain/             SHAP attribution, faithfulness check, LLM wording, plots
    intent/              Whisper ASR, scam-intent rules, optional LLM, action policy
    gating/              channel-quality gate (experiment)
    monitoring/          Prometheus metrics
    risk.py, calibrate.py, artifacts.py, cli.py
  configs/               default.yaml and run6-run9 recipes
  deploy/                Dockerfile (CPU/GPU), compose, Prometheus, Grafana, k8s manifest, smoke_test.py
  tests/                 204 tests, no dataset or GPU needed
  run.py                 one-command training
experiments/             segmented SVM + CNN-LSTM baseline
results/                 every training report, evaluation JSON/CSV and log
ARTIFACT/                model bundles (not in git; DVC pointer files only)
DATASET/                 simulated call sets and scam-dialogue sets (not in git)
MODEL_CARD.md  DEMO_GUIDE.md  audit.md  new_plan.md  AudioDeepfakeModel.ipynb
```
`ARTIFACT/artifacts` is the final model (run 7, seed 0); `artifacts_run1_asv5` ... `artifacts_run9` are earlier runs. The public datasets (`dataset5`, `dataset19`, `dataset21`, `dataset_itw`, `dataset_noise`) were removed after the project and go in `DATASET/` when re-downloaded. Paths are set in `src/audiodf/config.py` and `src/configs/*.yaml`.

## Quick start
Needs Python 3.11, `ffmpeg` is bundled via `imageio-ffmpeg`, and the final model bundle in `ARTIFACT/artifacts` (model weights are not in git; the DVC remote is not set up yet, so they exist only on the original machine).

```bash
cd src
pip install torch torchaudio                  # pick the build you want first
pip install -r requirements-dev.txt
python -m pytest                              # 204 tests, no dataset or GPU needed

python -m audiodf predict call.flac           # one file -> verdict JSON (action, score, latency)
python -m audiodf explain call.wav --plot out.png        # why: SHAP regions + plain-language reason
python -m audiodf intent --audio call.wav     # local transcript -> scam intent + voice verdict -> one action
python -m audiodf serve --port 8000           # API docs at http://localhost:8000/docs
python -m audiodf benchmark                   # per-stage latency
```
Optional cloud wording for explanations: set `AUDIODF_LLM_API_KEY` in your own terminal and add `--provider groq` (also `gemini`, `openrouter`). Without a key a built-in template is used.

**Live streaming.** Over WebSocket `/stream/<call-id>`, send binary frames of 16 kHz mono PCM16; a JSON verdict returns each time a 2 s window completes (from 2 s of speech on, then every 1 s). Send the text frame `end` for the final verdict. Over Kafka: `python -m audiodf consume` (worker) and `python -m audiodf produce call.wav --realtime`.

A step-by-step walkthrough for presenting it is in [DEMO_GUIDE.md](DEMO_GUIDE.md).

## Training and evaluation
```bash
cd src
export AUDIODF_ASV5=../DATASET/dataset5                # ASVspoof 5
export AUDIODF_DATA=../DATASET/dataset19/LA/LA         # ASVspoof 2019 LA (cross-dataset test)

python run.py                                          # audit -> index -> train -> tune -> test -> bundle
python run.py --config configs/run7.yaml --eval-utts 30000   # the final recipe (needs DATASET/dataset_noise/)
python run.py --limit 800                              # smoke test

python -m audiodf audit --dataset asv5                 # integrity audit
python -m audiodf evaluate --dataset asv21 --eval-utts 30000 --save-scores
python -m audiodf render-calls                         # simulated VoIP calls from clean ASV5 eval clips
python -m audiodf calibrate --scores S.csv --protocol P.tsv --tag T --repeat 20   # thresholds on speaker halves
python -m audiodf live-check --scores S.csv --bundle DIR --tag T   # streaming path vs batched scores
```
Reports include EER at the 10 s decision, EER versus seconds of speech (2/4/6/8/10 s), and per-attack and per-codec breakdowns. Every run's training report is in `results/`.

## Deployment
```bash
cd src
docker compose -f deploy/docker-compose.yml up -d      # Kafka, API, worker, Prometheus, Grafana (CPU)
# NVIDIA GPU: add  -f deploy/docker-compose.gpu.yml  and  --build
python deploy/smoke_test.py call_fake.flac call_real.flac --kafka    # 12 checks, all should say [ok]
```
Grafana at http://localhost:3000 (dashboard "Deepfake voice detection"), Prometheus at http://localhost:9090. CI (`.github/workflows/ci.yml`) runs the tests and builds the image. The docker stack, Kafka, Prometheus and Grafana were run for real; the **Kubernetes manifest (`deploy/k8s/detector.yaml`) is schema-valid but has never run on a cluster**.

## Project history
The project moved from the hackathon prototype through nine training runs. Most were judged by limits written down beforehand; run 7 narrowly missed two of its limits and was adopted by a recorded override (`audit.md`, phase 18):

| Run | Change | Outcome (ASV5 eval EER) |
|---|---|---|
| 1-3 | SVM + RCNN ensemble; pooled ASV5 + ASVspoof 2019; real-codec augmentation | ~29-33%, a hard benchmark |
| 4 | WavLM-Base+ branch | 5.4% |
| 5 | WavLM alone + EnCodec augmentation | 5.5%, worse on real phone channels |
| 6 | noise, echo, packet loss, G.711 in the training audio | 4.5%, much better on noisy calls |
| **7** | run 6 without EnCodec | **5.7%, best on calls; served** |
| 8 | more echo, measured rooms, low-SNR babble | missed its targets; not served here; an optional second model in [deepfake-voice-guard](https://github.com/Aniruddha-Ray/deepfake-voice-guard) |
| 9 | Whisper-small encoder branch fused with run 7's WavLM | not served (kept as an experiment) |

Full reasoning, mistakes and measurements are in [audit.md](audit.md) and [new_plan.md](new_plan.md).

## Limits
- **No live bank-call validation has been done.** Simulated calls are not real calls; collect labelled production audio before trusting the thresholds.
- Real phone channels are the weakest set (83 of 1,000 fakes missed at the verify level); unseen attacks and codecs can do worse.
- Mostly English read speech; other languages and accents are untested.
- The scam-intent rules flag 37.8% of normal calls at the highest intent level on an independent dialogue set; treat intent as context only. A cloud LLM did not improve this and was not adopted.
- Explanations show where in the audio the score came from; they are not proof that audio is fake.
- Not a substitute for voice-biometric enrolment, call-back procedures or fraud rules.

## Where to read more
- [MODEL_CARD.md](MODEL_CARD.md): what the model is, results, intended use, limits and licences
- [DEMO_GUIDE.md](DEMO_GUIDE.md): runnable demo script
- [src/README.md](src/README.md): code-level documentation, commands and per-run results
- [audit.md](audit.md) / [new_plan.md](new_plan.md): decision log and the plan this work followed

## References
* "Audio Deepfake Detection Using Deep Learning" - Ousama A. Shaaban, Remzi Yildirim.
* "Deepfake Audio Detection Using Spectrogram-based Feature and Ensemble of Deep Learning Models" - Lam Pham, Phat Lam, Truong Nguyen, Huyen Nguyen, Alexander Schindler.
* "Deepfake Audio Detection via MFCC features using Machine Learning" - Ameer Hamza, Abdul Rehman Javed, Farkhund Iqbal, Natalia Kryvinska, Ahmad S. Almadhor, Zunera Jalil, Rouba Borghol.
* "Deep Fake Audio Detection" - Dr Anupama Kumar, Pranathi V, Shreyas R.
* J. Traer and J. H. McDermott, "Statistics of natural reverberation enable perceptual separation of sound and space", PNAS 2016 (MIT Impulse Response Survey, used in run 8).
* Datasets: ASVspoof 5, 2019 LA, 2021 LA, In-the-Wild, MUSAN, RIRS_NOISES, DEMAND, ESC-50, each under its own terms.
