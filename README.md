# Motion Evidence

[![Tests](https://github.com/Yummybiu/motion-evidence/actions/workflows/tests.yml/badge.svg)](https://github.com/Yummybiu/motion-evidence/actions/workflows/tests.yml) · [中文介绍](README.zh-CN.md) · [Experimental protocol](docs/protocol.md) · [Use your own predictions](docs/examples.md)

**Does a video language model use the right pose information to answer a question?** I tested this by keeping the video frames fixed and changing only the motion input to Qwen3-VL. I also measured where short-term pose forecasts go wrong and how much work an adaptive pose pipeline actually saves.

This repository contains the PyTorch pose adapter, paired evaluation code and anonymized statistics from three separate experiments. The CPU replay needs only NumPy. It also demonstrates how to return a source timestamp when a motion cue is visible and abstain when the only support is a forecast.

```bash
git clone https://github.com/Yummybiu/motion-evidence.git
cd motion-evidence
python -m pip install -r requirements.txt
python -m motion_evidence
```

Use Python 3.10 or later. The replay recomputes the tables and paired intervals from saved statistics. It runs offline after installation. Model weights, training videos and original annotations are excluded.

![Left, changing pose tokens shifts answer probabilities most when the tokens are zeroed. Right, anchoring E2D brings the upper-limb error close to holding the last pose at both horizons.](figures/overview.png)

## Video QA with matched frames

I added eight motion embeddings to Qwen3-VL-2B-Instruct. A temporal CNN encodes the positions, velocities, confidence and visibility of 12 body joints together with frame timestamps. Both arms saw identical images. The pilot used 36 caption-training clips, 8 development clips and a separate selection of public MotionBench DEV questions.

| Body-motion questions | Seed A | Seed B |
|---|---:|---:|
| RGB with LoRA | 4/13 | 5/13 |
| RGB with LoRA and observed pose | 4/13 | 4/13 |
| Each of five pose controls | 4/13 | 4/13 |

The pretrained RGB reference scored 6/13. With seed B, zeroing the motion slots changed two answers. One improved and one got worse. **The model responded to pose, but correct pose gave no net accuracy gain in this pilot.** The [other nine questions](docs/protocol.md) are reported separately.

[Pose encoder and interventions](motion_evidence/fusion.py) · [Pairing and answer diagnostics](motion_evidence/qa.py) · [Control statistics](data/qa.json)

## Separating position error from motion error

An E2D forecast can start from a wrist position far from the last measurement. I shifted the entire trajectory to the observed starting point while keeping every predicted displacement intact. Each method used the same 16 history frames to predict 14 future frames.

| Mean upper-limb error in pixels ↓ | 80 ms | 160 ms |
|---|---:|---:|
| E2D | 56.17 | 65.75 |
| E2D with measured origin | 19.02 | 35.51 |
| Hold the last pose | 18.53 | 34.84 |
| DeRPoF, in-domain reference | 12.32 | 22.95 |

The origin shift removed **37.15 px** of error at 80 ms. Holding still remained slightly better. The remaining problem is predicting the direction and size of the next movement. All 306 clips come from the SoMoF 2D PoseTrack training split used here for development. The table reports visible shoulder, elbow and wrist distances, separate from the leaderboard metric.

[Origin correction](motion_evidence/forecast.py) · [Paired bootstrap](motion_evidence/audit.py) · [Per-clip error sums](data/forecast.csv)

## What counts as evidence?

Across 20,161 PoseTrack21 frames, adaptive scheduling reduced full-frame detector calls from 20,161 to 1,829. The pose estimator still processed 60,031 of the original 73,266 person instances by count. Tracking both workloads prevents overstating the end-to-end speedup.

If both wrists appear above the shoulders, a simple [retrieval rule](motion_evidence/evidence.py) can suggest a frame to inspect. Replacing that measurement with a prediction changes the output of the included synthetic example.

```text
Peak observed    review frame at 0.4 s
Peak predicted   insufficient visual support
```

The video QA pilot used observed pose. Integrating the forecaster into the VLM and measuring its effect on frame selection remain open experiments.

## Run the checks

```bash
python -m unittest discover -s tests -v
```

Install [PyTorch](https://pytorch.org/get-started/locally/) to include adapter tests. CI runs them on CPU. To redraw the chart, install Matplotlib and run `python -m figures.overview`. See [protocol, data provenance and references](docs/protocol.md).
