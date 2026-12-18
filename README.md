# ir-restore-lab

With only N clean infrared frames to learn from, how well does a flow matching restorer repair degraded night-time frames, compared with a regression U-Net and with classical filters tuned for each degradation? The answer is judged by image metrics, by a pedestrian detector and by the stability of the restored frames from one frame to the next.

A clean reference of the target sensor is rare and degraded frames are common. The restorers learn from N = 10, 100 or 1000 clean frames, and the degradations are drawn on the fly. Three judges look at the restored frames: PSNR, SSIM and LPIPS; the mean average precision at IoU 0.5 of a pedestrian detector; and the flicker between the restored versions of two consecutive frames of a fixed camera.

## Data

The frames and the pedestrian boxes come from LLVIP [5], a visible and infrared paired dataset for low-light vision. Only the infrared frames are used. A frame name is six digits: the first two give the scene, the last four the frame number.

`ir-restore-prepare` reads the archive, as a zip file or as a folder, and writes one npz cache with every frame resized to 256 x 256 by area averaging, one channel, uint8. Boxes come from the Pascal VOC files and are rescaled to the resized frame. Four sets are cut from the sorted names:

- pool: every sixth training frame (about 2,000 frames), with boxes. The restorers draw their N training frames from it with `numpy.random.default_rng(seed).choice(len(pool), N, replace=False)`, and the detector draws its 1,000 frames the same way with seed 0.
- validation: training frames at sorted positions 3 modulo 60 (about 200 frames), disjoint from the pool. The classical filters are chosen on it.
- test: 1,000 evenly spaced test frames, with boxes.
- clips: 300 evenly spaced pairs of test frames of one scene whose frame numbers differ by one, taken from all sorted test names.

The validation frames come from the same scenes as the pool. They only choose the classical filter, which has no learned weights, and no learned model sees them. `ir-restore-prepare` stops in three cases: a frame name is in both train and test, a pool or validation frame has the same pixels as a test frame, or a planned pool or test frame has no annotation file (the validation frames need no boxes). `--allow-missing-annotations` counts the last case as a frame without a pedestrian and prints a warning. It warns when a scene has frames in both splits, because the test frames are then not all from unseen scenes. The cache meta holds a short digest of every array, the fingerprint. Every command that loads the cache recomputes the digest and stops when it differs from the stored one. The classical files, the detector weights, the model weights and the chunk files record the fingerprint, and the commands that read them refuse a file made from another cache.

`scripts/audit_split.py --source LLVIP.zip --cache data/llvip256.npz` prints the scenes of each split, the names and the pixel sets they share. On the archive of the study it reports that the 12,025 training frames come from 19 scenes (01 to 18 and 25) and the 3,463 test frames from 7 scenes (19 to 24 and 26). No scene and no frame name is in both splits, and the 2,005 pool frames, the 201 validation frames and the 1,000 test frames have pairwise different pixels. The 1,000 test frames of the cache come from the 7 test scenes, 92 to 239 from each one, so the bootstrap intervals below rest on 7 scenes.

The dataset paper's comparison table says that one frame was selected per second, but it does not clearly say that this holds for LLVIP. The time between the two frames of a pair was therefore not verified: the pairs are consecutive frame numbers of a fixed camera.

LLVIP is released for non-commercial research. This repository does not store the dataset: the cache is written under `data/`, which git ignores. `ir-restore-figures` puts small crops of a few test frames into one figure in `results/`, and those crops are the only LLVIP pixels the repository may hold. The dataset terms apply to anyone who reruns the code.

## Degradations

Every degradation is synthetic, parametric and seeded. Frames are single channel in [0, 1] and are clipped to [0, 1] at the end. Training draws a family uniformly for every item of a batch, and the restorer is not told which family it got. The test severities lie inside the training ranges.

| family | test severity | training range |
| --- | --- | --- |
| noise | Gaussian noise, sigma 0.08 | sigma from 0.03 to 0.12 |
| stripe | column offsets from N(0, s^2) drawn once per image, s 0.06, plus noise 0.01 | s from 0.02 to 0.08 |
| blur | Gaussian blur, sigma 2.0 px, plus noise 0.01 | sigma from 1.0 to 3.0 |
| lowres | area downsample by 4, bicubic upsample, plus noise 0.01 | factor 2, 3 or 4 |
| mixed | blur sigma 1.5, then column offsets 0.03, then noise 0.06 | blur 1.0 to 2.0, offsets 0.02 to 0.04, noise 0.04 to 0.08 |

A test frame of family f and index j always gets the same degradation, from a generator seeded by a fixed function of f and j. Every method and every seed therefore sees the same degraded test set, and comparisons are paired.

## Methods

- `degraded`: the degraded frame itself, the floor.
- `classical`: a bank of 15 pipelines. They are the identity; Gaussian filters with sigma 0.7, 1.0 and 1.5; median filters of size 3 and 5; total variation denoising (Chambolle) with weight 0.05, 0.1 and 0.2; column destriping; destriping followed by total variation 0.1; unsharp masks of amount 0.5, 1.0 and 1.5 over a Gaussian blur of sigma 1.0; and total variation 0.05 followed by an unsharp mask of amount 1.0. Destriping subtracts the high-pass part of the per-column median profile, which is the profile minus its Gaussian smoothing with sigma 16 columns. For each family the pipeline with the best mean PSNR on the validation frames, degraded at the test severity, is applied to the test frames, and the choice is written to a JSON file. This baseline knows the family. The learned models do not.
- `unet_l1`: the U-Net as a residual regressor, output = degraded + network(degraded), trained with an L1 loss on frames scaled to [-1, 1]. Its last layer starts at zero, so it starts as the identity on the degraded frame.
- `flow_K`: the same U-Net with two input channels (the noisy state and the degraded frame) and a time input, trained with the flow matching loss and sampled with K Euler steps, K = 1, 2, 4 and 8. One training gives all four. The starting noise comes from a generator seeded by a fixed function of the family and of the position of the frame in the test set, so a frame always gets the same output. The flow model starts from noise and has to learn to use the degraded frame as a condition. It has no skip from the degraded frame to the output and no moving average of the weights, and that asymmetry with the regressor may matter when training is short.

Both learned models use the same backbone class, the same number of optimizer steps, the same batch, the same crops and the same degradation sampler. The crops, flips and degradations of a step come from one seeded generator, and the flow noise and times from a second one, so both models see the same batches at every step; a test compares them. The U-Net has base width 32, multipliers 1, 2 and 4, two residual blocks per level and one in the middle, GroupNorm with 8 groups, SiLU, and a sinusoidal time embedding that goes through an MLP and sets a scale and shift in every block. Upsampling is nearest neighbour followed by a convolution. The last convolution starts at zero. The flow model has 2,809,825 parameters and the regressor 2,809,537, one input channel less.

Training uses random 128 x 128 crops with random horizontal flips, batch 16 and 3,000 steps by default. The optimizer is AdamW with learning rate 3e-4, the PyTorch default weight decay of 0.01 and cosine decay to 10 percent, with gradient clipping at 1.0, mixed precision only on CUDA and fixed seeds. The N training frames are a seeded draw from the pool, N in 10, 100 and 1000, with seeds 0, 1 and 2.

## Judges

**Image metrics** are computed per test frame and averaged. PSNR is on [0, 1] and capped at 100 dB for identical frames. SSIM uses a Gaussian window of 11 x 11 with sigma 1.5, K1 0.01 and K2 0.03 on the valid region; it is written in torch and checked against scikit-image in the tests. LPIPS [6] uses the AlexNet variant of the `lpips` package, with the single channel repeated to three and scaled to [-1, 1]. Two differences get a paired bootstrap interval, with 1,000 seeded resamples: `flow_8` minus `unet_l1`, and `unet_l1` minus `classical`, on PSNR and LPIPS, for each family and for all families together. Neighbouring frames of one scene are not independent, so the bootstrap draws whole test scenes with replacement, weights each scene by its number of frames, and the tables say how many scenes it drew from. For all families together, the five family scores of a frame are averaged first. The per-frame classical scores come from `classical_frames.json`, which `ir-restore-classical` writes. The interval describes the variation between the scenes of this camera set-up. It says nothing about another camera. With so few scenes a percentile interval tends to be too narrow, so the tables give it as a rough guide.

**Detection.** A Faster R-CNN with a MobileNetV3-Large FPN backbone from torchvision and one pedestrian class is the measuring instrument. It starts from ImageNet backbone weights, with the torchvision defaults for them (three of the six backbone stages train and the batch norm statistics stay frozen), and trains on 1,000 clean pool frames for 1,500 iterations with batch 16. The optimizer is SGD with momentum 0.9, weight decay 4e-5 and learning rate 0.02, with a linear warm-up over the first 100 iterations and cosine decay. Random horizontal flips mirror the boxes too. The model rescales the 256 x 256 frames to 384 pixels on the short side, for training and for scoring alike. It runs in eval mode and keeps the detections with a score above 0.05 under every condition. mAP@50 comes from torchmetrics with the `faster_coco_eval` backend, and recall at IoU 0.5 is kept next to it in the JSON files. The tables show the mAP only. `ir-restore-detector` scores the clean test frames, the degraded frames of each family and the classical output of each family. `ir-restore-run` scores the output of `unet_l1`, of the smallest K and of the largest K, for the chunks selected by `--detect-n` (100 by default). The share of the lost mAP that a method recovers is (restored - degraded) / (clean - degraded), and it is not defined when clean minus degraded is below 0.02.

**Stability.** On the clip pairs, the static mask comes from the clean frames only: both are blurred with a Gaussian of sigma 2 and a pixel is static when the blurred values differ by less than 0.03. The flicker of a set of outputs is the mean absolute difference between the output for frame b and the output for frame a over the static pixels. Both frames of a pair are degraded independently, as they would be in a real stream, and for flow sampling the noise is either independent or shared between them. The conditions are the clean pair, which is the floor set by the sensor itself, the degraded frames, the classical output, `unet_l1`, and the largest K (8 by default) with independent noise and with the same noise on both frames. `ir-restore-run` measures them for the chunks selected by `--stability-n` (100 by default). The rows also hold the share of static pixels, which comes from the clean pair alone. A value below the clean floor does not mean a better restoration: a constant output has no flicker at all, and an output that removes real changes of the scene has less than the sensor. Read the flicker next to the image metrics. The pairs are two frames one frame number apart, restored on their own, so this is a pairwise test of the noise. It is not a video model. With `--limit-frames`, the corruption draws of the clip pairs are seeded by the position of the pair among the selected pairs, so a limited run and a full run do not draw the same noise for the same pair. Inside one run every method sees the same draws.

## Results

These numbers come from one run on a free Colab T4 (region us-central1; public code and public data only). The chunk files record commit `00907cf`. The scores use 150 evenly spaced frames of the 1,000 test frames of the cache, which come from the 7 test scenes, and 2,000 training steps instead of the default 3,000, so that the run fits one session. N = 100 has seeds 0, 1 and 2, and N = 10 and N = 1000 have seed 0 only. K runs over 1, 2, 4 and 8 for N = 100 and over 1 and 8 for the other sizes. The detector scores every chunk of N = 100, and the flicker is measured for seed 0 of N = 100 only. `results/` holds the JSON files, `tables.md`, which has every table with the per-family numbers and the intervals, and three figures. The report starts with two notes, that the chunks differ in K and that the sizes have different numbers of seeds. Both come from the design above.

| method | PSNR (dB) | SSIM | LPIPS | mAP@50 | share of the lost mAP | ms per frame |
| --- | --- | --- | --- | --- | --- | --- |
| clean frames | | | | 0.747 | | |
| degraded | 24.36 | 0.535 | 0.560 | 0.399 | 0.00 | none |
| classical | 27.60 | 0.778 | 0.318 | 0.498 | 0.28 | 1.5 to 17.8 (cpu) |
| unet_l1 | 30.25 ± 0.01 | 0.874 | 0.172 | 0.653 | 0.73 | 17.7 |
| flow_1 | 27.44 ± 0.09 | 0.692 | 0.341 | 0.541 | 0.41 | 17.7 |
| flow_2 | 28.81 ± 0.05 | 0.814 | 0.212 | not measured | not measured | 35.4 |
| flow_4 | 28.79 ± 0.01 | 0.831 | 0.177 | not measured | not measured | 70.3 |
| flow_8 | 28.51 ± 0.12 | 0.833 | 0.165 | 0.599 | 0.58 | 139.3 |

Table: N = 100, all five families together. The PSNR spread is the standard deviation over the seeds. The mAP@50 is the mean over the families, and the detector scored the regressor, flow_1 and flow_8 only.

In short, on these degradations and at this training length the regression U-Net is the better restorer by PSNR and SSIM at every size and by detection at N = 100. The flow model with 8 steps comes out ahead on LPIPS only. The margin is small, and the scene interval includes zero at N = 100 for 2 of 3 seeds. Its sampling takes 8 times as long as one pass of the regressor.

What the numbers show. A contrast is a paired difference of the Judges section, and its interval rests on 7 scenes, so it is a rough guide. With several seeds a figure is the mean over the seeds, and a sentence about an interval holds for every seed unless it says otherwise.

- The regression U-Net beats the best classical filter of each family at every size. Over the five families the gain is 2.11, 2.66 and 2.70 dB of PSNR and 0.124, 0.146 and 0.142 of LPIPS for N = 10, 100 and 1000, and none of the scene intervals of these contrasts includes zero. On blur the classical choice has a lower SSIM or a higher LPIPS than the degraded frames, so the baseline is weak there, as the Limits say.
- The flow model with 8 steps is 1.11, 1.74 and 2.17 dB below the regressor in PSNR and also below it in SSIM (0.836 against 0.864 at N = 10, 0.833 against 0.874 at N = 100, 0.824 against 0.874 at N = 1000). Its LPIPS is lower by 0.0075, 0.0071 and 0.0110, and the scene interval includes zero at N = 100 for 2 of 3 seeds. The flow model gains a little in LPIPS and loses fidelity, and its sampling takes 8 times as long as one pass of the regressor.
- One step is the worst setting on both scores at N = 100: 27.44 dB and 0.341 LPIPS, with a PSNR below the classical filters (27.60 dB). From K = 2 to K = 8 the LPIPS keeps falling (0.212, 0.177 and 0.165) while the PSNR peaks at 28.81 dB for K = 2 and 28.79 dB for K = 4 and drops to 28.51 dB for K = 8. This is the trade of fidelity against perceptual quality that the perception-distortion tradeoff [3] describes.
- More clean frames help the regressor a little and the flow model not at all in this run. The regressor goes from 29.70 dB at N = 10 to 30.25 dB at N = 100 and 30.30 dB at N = 1000, and the flow model with 8 steps from 28.59 to 28.51 and 28.13 dB, with one seed at N = 10 and N = 1000. The training loss of the regressor is lower for the smaller sets (mean of the last 100 steps 0.031, 0.041 and 0.043), so they are fitted more closely. The training length and the size of the network may limit the scores more than N does, and this run cannot tell which.
- Per family at N = 100, the regressor has the higher PSNR in all five families, and each of these scene intervals excludes zero. The flow model with 8 steps has the lower LPIPS, with an interval below zero, for blur and lowres, and the higher LPIPS, with an interval above zero, for stripe. For noise and mixed at least one interval includes zero.
- The detector reads 0.747 mAP@50 on the clean frames and 0.399 on the degraded ones, and 0.109 on the mixed family, the lowest of the five. The classical filters recover 28% of the lost mAP, the flow model with 1 and 8 steps 41% and 58%, and the regressor 73%. These are 150 frames and one detector, and the spread over the seeds is in `tables.md`.
- The flicker on static pixels is 0.0170 for the clean pairs, 0.0191 for the regressor, 0.0226 for the classical filters and 0.0522 for the degraded frames. The flow model with 8 steps gives 0.0247 with independent noise on the two frames and 0.0201 with the same noise on both. Averaged over the families every restorer is above the clean floor. Per family, these fall below it: on blur, the degraded frames, the regressor and the flow model with the same noise; on lowres, the degraded frames, the classical filters, the regressor and the flow model with the same noise. Smoothing lowers the flicker, so a value below the floor does not mean a better restoration. This is one seed.
- The regressor takes 17.7 ms per 256 x 256 frame on the T4 and the flow model 17.7, 35.4, 70.3 and 139.3 ms for 1, 2, 4 and 8 steps. Each figure is the median of 20 calls on a batch of 16 frames, and the classical filters run on the CPU.
- The spread over the 3 seeds of N = 100 is small next to the PSNR gaps above: the standard deviation is 0.01 dB for the regressor and 0.12 dB for the flow model with 8 steps. It is not small next to the LPIPS gap between them: the standard deviation is 0.0054 and 0.0038, against a mean gap of 0.0071.

![Restoration grid](results/restoration_grid.png)

Crops around the first pedestrian of two test frames, for the stripe and blur families at N = 100 with seed 0. The columns are the degraded frame, the classical output, `unet_l1`, `flow_1`, `flow_8` and the clean frame.

Everything up to the report ran on the VM, from the archive that the dataset authors share, with `IR_RESTORE_COMMIT` set to the hash of the code that was uploaded. The commands, in the order they ran:

```
ir-restore-prepare --source /content/LLVIP.zip --output data/llvip256.npz
python3 scripts/audit_split.py --source /content/LLVIP.zip --cache data/llvip256.npz
ir-restore-classical --cache data/llvip256.npz --out results --limit-frames 150 --device cuda
ir-restore-detector --cache data/llvip256.npz --classical-choice results/classical_choice.json --out results --model models/detector.pt --iterations 1500 --limit-frames 150
ir-restore-run --cache data/llvip256.npz --out results --ns 100 --seeds 0 --steps 2000 --ks 1 2 4 8 --detector models/detector.pt --model-dir models --limit-frames 150
ir-restore-run --cache data/llvip256.npz --out results --ns 10 --seeds 0 --steps 2000 --ks 1 8 --detector models/detector.pt --model-dir models --limit-frames 150
ir-restore-run --cache data/llvip256.npz --out results --ns 1000 --seeds 0 --steps 2000 --ks 1 8 --detector models/detector.pt --model-dir models --limit-frames 150
ir-restore-run --cache data/llvip256.npz --out results --ns 100 --seeds 1 --steps 2000 --ks 1 2 4 8 --detector models/detector.pt --model-dir models --limit-frames 150 --stability-n 0
ir-restore-run --cache data/llvip256.npz --out results --ns 100 --seeds 2 --steps 2000 --ks 1 2 4 8 --detector models/detector.pt --model-dir models --limit-frames 150 --stability-n 0
```

The result files and the weights of the seed 0 chunks were then downloaded, and the report and the figures were made from them on a laptop, with the code of a later commit:

```
ir-restore-report --results results
ir-restore-figures --cache data/llvip256.npz --models models --out results --device cpu
```

The later commits changed tests, documentation, the report, the figures and the input checks, and not what training and scoring compute. A smoke run gives the same result files at the run commit and at the later one, apart from timings, versions and commit hashes. Loaded with the later code, the cache of the run passes the checks and gives the same fingerprint.

## What is in the repo

```
src/ir_restore/
  degrade.py     degradation families and per-frame seeds
  classical.py   filter bank, choice per family, ir-restore-classical
  metrics.py     PSNR, SSIM, LPIPS wrapper, paired bootstrap, per-frame scores
  models.py      U-Net, flow matching loss, Euler sampler, regression loss
  train.py       training loop for both models
  restore.py     restorers that share one call signature
  data.py        archive reading, boxes, clip pairs, cache, training draw, ir-restore-prepare
  stability.py   static mask and flicker
  detect.py      Faster R-CNN, mAP@50, ir-restore-detector
  run.py         one chunk per N and seed, ir-restore-run
  cost.py        parameters and milliseconds per frame
  report.py      the tables, ir-restore-report
  figures.py     the figures, ir-restore-figures
  records.py     weights files with their settings, loss summaries, code version
scripts/
  run_all.sh     the whole study, or a quick run on a CPU
  smoke_data.py  small synthetic archive in the layout of LLVIP
  audit_split.py scenes of each split, shared names and shared pixels
tests/           one file per module, synthetic frames, no download
                 test_smoke.py runs every command in turn on a small synthetic archive
results/         the result files of the run reported below, tables.md and three figures
.github/workflows/ci.yml   ruff and pytest on Python 3.11 and 3.12
```

## Reproduce

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
```

The tests use small synthetic frames and need no download. They include a run of every command on a small synthetic archive.

**Smoke run on a CPU.** This checks that the commands work together, on a synthetic archive of 64 x 64 frames:

```
scripts/run_all.sh --quick
```

It writes the archive with `scripts/smoke_data.py`, uses a tiny U-Net and a few training steps, and keeps its files in `data/`, `results_quick/` and `models_quick/`. The numbers it produces are not results.

**Full run.** With the LLVIP archive on disk, `scripts/run_all.sh --source path/to/LLVIP.zip` runs the last six commands below in this order. The first one only shows what the archive holds, and the script does not run it.

```
ir-restore-prepare --source path/to/LLVIP.zip --dry-run
ir-restore-prepare --source path/to/LLVIP.zip --output data/llvip256.npz
ir-restore-classical --cache data/llvip256.npz --out results
ir-restore-detector --cache data/llvip256.npz --classical-choice results/classical_choice.json --out results --model models/detector.pt --iterations 1500
ir-restore-run --cache data/llvip256.npz --out results --ns 10 100 1000 --seeds 0 1 2 --steps 3000 --ks 1 2 4 8 --detector models/detector.pt --model-dir models
ir-restore-report --results results
ir-restore-figures --cache data/llvip256.npz --models models --out results
```

The run reported in Results used `--limit-frames 150`, 2,000 steps and fewer seeds and values of K, as listed there.

`--source` takes the zip file or a folder, in the original layout (`infrared/<split>/*.jpg` and a folder whose name contains `annotation`) or as `<split>/thermal` next to `<split>/annotations`. `--dry-run` prints what was found and the planned set sizes, and writes nothing. When frames or annotation files are missing, when a name is in both splits, or when a planned frame has no annotation file, the command prints what it found and exits with status 1; `--allow-missing-annotations` turns the last case into a warning.

`ir-restore-classical` writes `classical_choice.json` (the chosen pipeline per family and the validation PSNR of every pipeline), `classical_rows.json` (mean PSNR, SSIM and LPIPS of the degraded frames and of the classical output) and `classical_frames.json` (per-frame scores for the paired bootstrap). `--limit-frames 50` scores 50 evenly spaced test frames (`--limit` is the same option), `--no-lpips` skips LPIPS, and `--device` sets the device of the LPIPS network (cpu by default). The three files carry the fingerprint of the cache. The AlexNet weights for LPIPS are downloaded by torchvision on first use.

`ir-restore-detector` writes `detector.json`, which holds the settings, the loss summary of the training, the clean mAP@50 and recall, and one row per family for the degraded frames and for the classical output. The weights go to the file named by `--model`, outside `results/`. The ImageNet backbone weights are downloaded by torchvision on first use, and `--no-pretrained` skips them. `--train-frames` sets how many clean frames are drawn from the pool (1,000 by default) and `--limit-frames` scores fewer test frames. A weights file that was trained with the same settings, on the same cache, is loaded instead of trained again. It refuses a classical choice that was made from another cache.

`ir-restore-run` runs one chunk for each pair of N and seed. It prints the device, then one line per phase with its time. A chunk draws the N training frames, trains the regression U-Net and the flow model on them with the same seed and steps, and scores both on the test frames. Its file `results/runs/N{N}_s{seed}.json` is written as soon as the chunk ends. It holds the settings and the code version, the rows, the bootstrap contrasts with the number of scenes drawn, the detection and flicker rows for the chunks that have them, the loss summary of each model, and the seconds spent training and evaluating. A row has the keys `n_train`, `seed`, `method`, `K`, `family`, `n_frames`, `psnr`, `ssim` and `lpips` (only when LPIPS is computed), and the family `all` is the mean over the five families. The degraded and classical rows are copied from `classical_rows.json`, so `ir-restore-classical` has to run first with the same `--limit-frames` and on the same cache, and a file made from another cache is refused. The weights go to `--model-dir`, outside `results/`.

A chunk whose file exists with the same settings, the fingerprint of the cache included, is skipped, and weights trained with the same settings are reused, so a stopped run resumes at the first unfinished chunk. The code version is recorded in each file but is not part of that comparison, so a resumed run can mix code versions. Weights files hold the commit that trained them, the chunk file lists those commits under `trained_commit` next to the commit that evaluated, and `ir-restore-report` counts every code version it finds. Both the chunk file and `detector.json` record the Python and library versions and the GPU under `environment`, and the dependencies are not pinned. The first chunk that runs also writes `cost.json`, with the parameter count and the milliseconds per frame of each method on the device used, for K = 1, 2, 4 and 8 whatever the chunk scores. It is made again when the cache or the pipeline chosen for a family changes.

`--limit-frames` scores fewer test frames and clip pairs. `--no-lpips` skips LPIPS, and a chunk that scores LPIPS refuses classical files that were made with `--no-lpips`. `--quick` uses a tiny U-Net, and `--device` overrides the default, which is cuda when torch sees a GPU. On a machine without a git checkout, set the environment variable `IR_RESTORE_COMMIT` to the commit hash, so that the files record the code version.

`ir-restore-report` reads `results/runs/*.json`, `classical_rows.json`, `detector.json` and `cost.json`, writes `results/tables.md` and prints it. The tables are the image metrics by training size and method, the same per family at one size, the paired bootstrap contrasts, detection with the share of the lost mAP that is recovered, flicker, and cost. A piece that was not run is written as `not run`. `--detail-n` (100 by default) is the training size of the per-family, detection and flicker tables. Chunks made in quick mode, with settings that differ from each other, by several code versions, from different caches, or in different numbers of seeds for the training sizes are flagged at the top. The detection table is not built when the baseline rows of `detector.json` scored other test frames than the chunks, or describe another detector.

`ir-restore-figures` writes three PNG files to `results/`, each under 300 KB: `restoration_grid.png`, `metrics_vs_steps.png` and `flicker.png`. The grid shows two test frames in two families as crops around the first pedestrian box: the degraded frame, the classical output, `unet_l1`, two values of K and the clean frame. It is drawn from the stored weights of the chunk given by `--n` and `--seed` (100 and 0 by default), so it needs `--models` and `--cache`, and it stops when a weights file or the classical choice was made for another cache, size or seed. `--families`, `--frames`, `--crop` and `--ks` change what it shows. The other two figures need only the chunk files: PSNR and LPIPS against K with one curve for each N and dashed lines for `unet_l1`, and the flicker of each method.

## Method notes

The flow model learns a velocity field along straight paths from noise to the clean frame, conditioned on the degraded frame $y$. With $x_0 \sim N(0, I)$, the clean frame $x_1$ and $t$ uniform on $(0, 1)$, the state is $x_t = (1 - t)\,x_0 + t\,x_1$, the target velocity is $x_1 - x_0$, and the loss is $\lVert v_\theta(x_t, y, t) - (x_1 - x_0) \rVert^2$. This is the rectified flow loss of [2], in the flow matching setting of [1]. Sampling takes $K$ Euler steps, $x_{k+1} = x_k + \tfrac{1}{K}\, v_\theta(x_k, y, k/K)$, from $x_0$ to the restored frame.

For a squared-error loss, the ideal velocity field integrated in one Euler step from noise gives the conditional mean of the clean frame given the degraded one. The trained field only approximates it. The regression baseline here uses an L1 loss, whose minimiser is the conditional median, so `flow_1` and `unet_l1` are not the same estimator, and an L2 regressor, which would match the one-step flow more closely, was not trained. More steps are expected to give sharper frames and usually a lower PSNR, the perception-distortion trade-off of [3]. That is a hypothesis, and the study measures it for K = 1, 2, 4 and 8. Related work includes an alternative to denoising diffusion for image restoration [4] and diffusion-based denoising of thermal infrared images [7].

## References

1. Lipman et al., Flow Matching for Generative Modeling, 2022, arXiv:2210.02747.
2. Liu et al., Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow, 2022, arXiv:2209.03003.
3. Blau and Michaeli, The Perception-Distortion Tradeoff, 2017, arXiv:1711.06077.
4. Delbracio and Milanfar, Inversion by Direct Iteration: An Alternative to Denoising Diffusion for Image Restoration, 2023, arXiv:2303.11435.
5. Jia et al., LLVIP: A Visible-infrared Paired Dataset for Low-light Vision, 2021, arXiv:2108.10831.
6. Zhang et al., The Unreasonable Effectiveness of Deep Features as a Perceptual Metric, 2018, arXiv:1801.03924.
7. Rhee et al., TIR-Diffusion: Diffusion-based Thermal Infrared Image Denoising via Latent and Wavelet Domain Optimization, 2025, arXiv:2508.03727.

## Limits

- The degradations are synthetic and parametric, applied to the infrared frames of one camera pair at night in one dataset, at 256 x 256. Real sensor degradations, other sensors and other scenes are not tested.
- The detector is one small Faster R-CNN used as a measuring instrument, with one training seed. The detection numbers carry no spread from the detector itself.
- N = 100 has three restorer seeds, and N = 10 and N = 1000 have one, so the spreads are rough and the trend over N rests on single seeds.
- The classical baseline knows the family of each degradation and is tuned on validation frames degraded at the test severity. The learned models are not told the family. The bank holds local filters only, with no deconvolution and no non-local means, and the choice is made on PSNR alone, which can lower SSIM. It is a modest baseline for blur and low resolution.
- The test frames come from 7 scenes of one camera set-up. The bootstrap intervals rest on these 7 scenes and say nothing about another camera.
- Each test frame has one fixed corruption draw per family and one sampler noise seed. The sensitivity of the ranking to another draw or another seed was not tested.
- The regressor is trained with an L1 loss and no L2 regressor was trained, so the regressor and the one-step flow model estimate different statistics of the clean frame. The regressor starts as the identity while the flow model starts from noise, and no moving average of the weights is used, so a gap between them in a short training may come from that start and not from the loss.
- The regressor keeps the time layers of the shared U-Net, 284,928 of its 2,809,537 parameters, fed with a constant time. They count in its parameters and its latency.
- Stability is measured on static pixels of a fixed camera, for two frames one frame number apart. The time between the frames was not verified. It is not a video model and says nothing about moving content.
- Training is short, 3,000 steps by default and 2,000 in the reported run, with a small U-Net. A longer run or a larger network could change the order of the methods, and the flow model is the one that may gain most.

## License

Apache License 2.0, see `LICENSE`.
