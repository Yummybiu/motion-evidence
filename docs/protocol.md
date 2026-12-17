# Experimental protocol

[Overview](../README.md) · [中文](../README.zh-CN.md) · [Code examples](examples.md)

Each study has its own population and measurement. The public release supports recomputation of the reported means, workload ratios and forecast intervals. It also contains standalone implementations for new predictions. Training checkpoints, raw frames, answer keys and per-person tracks stay outside the repository.

## Same-frame video QA

I used [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) with the visual backbone frozen. The language attention projections used LoRA with rank 8 and alpha 16. The caption set contained 36 training clips and 8 development clips. The weak caption labels had no independent human verification. Training ran for four epochs with 36 optimizer steps per arm. Evaluation used the final checkpoint. The two seeds were 20261016 (A) and 20261017 (B).

Frames were sampled at approximately 2 Hz, with 4 to 16 frames per clip, padded to 384 × 384. The comparison matched the sampled frame indices, presentation times and preprocessed RGB pixels. The pose arm added 12 joints × 6 values (x, y, vx, vy, confidence, validity) and two time channels. Velocity requires a valid joint in both adjacent frames. The two temporal convolutions and adaptive pooling produce eight vectors, projected to the language embedding width. The projection starts at zero. A forward hook replaces only the dedicated placeholders during prefill.

The external evaluation used multiple-choice questions from a selected **public DEV subset** of [MotionBench](https://github.com/zai-org/MotionBench). The answer was the highest-probability allowed option. The rows below refer to the same questions across runs.

| Questions | Count | Pretrained | RGB A | Pose A | RGB B | Pose B |
|---|---:|---:|---:|---:|---:|---:|
| Body motion | 13 | 6 | 4 | 4 | 5 | 4 |
| Outside the 12-joint scope or mixed | 7 | 6 | 7 | 7 | 7 | 6 |
| Translation issues | 2 | 0 | 0 | 0 | 0 | 0 |

The next table changes one aspect of the pose branch at inference with the same fusion checkpoint. Zero and train mean replace the projected embeddings. The other three controls act on the pose tracks before projection. A swapped clip is nearest-sampled onto the recipient frame count. Reversal and swapping retain ascending recipient times and recompute velocities. Static input repeats the valid-joint mean pose with zero velocity.

| Control vs. observed pose | Mean TV A | Mean TV B | Answer flips A / B | Correct A / B out of 13 |
|---|---:|---:|---:|---:|
| Zero vectors | 0.09248 | 0.09976 | 0 / 2 | 4 / 4 |
| Training-set mean vectors | 0.01282 | 0.01964 | 0 / 1 | 4 / 4 |
| Other video | 0.01241 | 0.01900 | 0 / 1 | 4 / 4 |
| Time reversal | 0.01463 | 0.02232 | 0 / 1 | 4 / 4 |
| Mean posture | 0.01321 | 0.01600 | 0 / 1 | 4 / 4 |

For each question, total variation (TV) is half the sum of absolute changes in option probabilities. A change can leave the top option unchanged. Zeroing tokens also changes the input distribution substantially. The more specific controls probe whether matching the correct person and temporal order matters.

[qa.json](../data/qa.json) stores group counts, answer flip counts and sorted TV values for the 13 body questions. The sorted arrays have no shared question ordering. The replay averages TV and displays saved counts. To evaluate paired raw predictions, use [compare_options](../motion_evidence/qa.py). The sample is small, repeated seeds share questions, and the training task was captioning. These figures do not estimate full-benchmark performance or establish that pose information cannot help.

## Short-horizon forecasting

The experiment used [the PoseTrack split distributed with DeRPoF](https://github.com/vita-epfl/decoupled-pose-prediction/tree/40a5ba161161758b0553951c4dc47a6c5d03c4bd/posetrack/somof_data_posetrack). The official training partition served as a development set with 306 source clips and 1,739 person instances. The [DeRPoF training code](https://github.com/vita-epfl/decoupled-pose-prediction/blob/40a5ba161161758b0553951c4dc47a6c5d03c4bd/posetrack/train.py) uses this partition. Its author checkpoint is an in-domain reference. One sample was drawn with seed 20261204.

The original E2D checkpoint was trained on KINECAL. Both E2D conditions used the same weights, coordinate transform and 16 observed frames at 25 Hz. The model predicts 14 steps. Its extra query at the last history instant gives the model origin. Denote this estimate by `p0` and the measurement by `x0`. For each visible joint the adjusted position is `x0 + (p_h - p0)`. If the last observation is missing, its trajectory is left untouched. Only scoring uses the future annotations.

The statistic below is the mean Euclidean distance to the labeled future position, evaluated on joints visible at both the origin and the target time. Each joint instance counts once. The protocol is specific to this upper-limb diagnostic and differs from full-body visibility-aware benchmark scoring.

| Joint | Time | Points | E2D | Anchored | Hold last | DeRPoF |
|---|---:|---:|---:|---:|---:|---:|
| Shoulder | 80 ms | 2,866 | 39.67 | 15.58 | 15.66 | 9.65 |
| Elbow | 80 ms | 2,373 | 66.01 | 19.31 | 18.64 | 12.40 |
| Wrist | 80 ms | 2,208 | 67.01 | 23.19 | 22.13 | 15.68 |
| Shoulder | 160 ms | 2,826 | 50.69 | 30.31 | 30.35 | 18.36 |
| Elbow | 160 ms | 2,312 | 73.78 | 35.54 | 34.73 | 22.98 |
| Wrist | 160 ms | 2,151 | 76.91 | 42.32 | 40.84 | 28.94 |

[forecast.csv](../data/forecast.csv) contains error **sums** in pixels and point counts for each anonymous clip, joint group and horizon. Both sides of the body are pooled. Sum the numerators and denominators before dividing. Every method shares the denominator.

For uncertainty, resample 306 source clips with replacement, preserving all joints, people and methods within each selected clip. The 95% percentile intervals use 10,000 paired draws and NumPy seed 20261204. Positive differences favor the anchored version. Differences are computed before rounding.

| Comparator error minus anchored error | 80 ms | 160 ms |
|---|---:|---:|
| Original E2D | +37.15 [32.73, 42.39] | +30.24 [26.07, 35.20] |
| Hold last | −0.49 [−0.75, −0.25] | −0.68 [−1.08, −0.30] |

The intervals are descriptive and marginal. Different clips can contain the same person. These estimates do not establish generalization to new identities.

## Pose computation and source frames

[Scheduling records](../data/scheduling.json) aggregate three PoseRT-Lab runs over the same 170 [PoseTrack21](https://www.posetrack.net/) sequences. A detector pass covers a frame. A pose batch can contain multiple people.

| Policy | Frames | Detector calls | People processed | Pose batches |
|---|---:|---:|---:|---:|
| Full refresh | 20,161 | 20,161 | 73,266 | 18,406 |
| Fixed stride | 20,161 | 7,241 | 24,963 | 6,339 |
| Adaptive | 20,161 | 1,829 | 60,031 | 18,680 |

The counts measure work only. A deployment decision also needs matched pose quality, identity tracking and end-to-end timing on the target device.

The retrieval example is synthetic. Candidates require one person, six visible in-image shoulder, wrist and ankle joints, and both wrists above their respective shoulders in image coordinates. A returned timestamp identifies a frame to check. It cannot establish that a full jumping jack was completed. An empty candidate list is inconclusive.

## Recreating the figure

Run `python -m figures.overview` with Matplotlib installed. The [figure script](../figures/overview.py) reads the same numeric files as the CLI. The left panel shows mean TV by intervention with seed A in circles and B in diamonds. The right panel shows pooled joint errors with 80 ms in circles and 160 ms in diamonds. The chart was generated with Matplotlib 3.10.0.
