# ir-restore-lab

With only N clean infrared frames to learn from, how well does a flow matching restorer repair degraded night-time frames, compared with a regression U-Net and with classical filters tuned for each degradation? The answer is judged by image metrics, by a pedestrian detector and by the stability of the restored frames from one frame to the next.

A clean reference of the target sensor is rare and degraded frames are common. The restorers learn from N = 10, 100 or 1000 clean frames, and the degradations are drawn on the fly. Three judges look at the restored frames: PSNR, SSIM and LPIPS; the mean average precision at IoU 0.5 of a pedestrian detector; and the flicker between the restored versions of two consecutive frames of a fixed camera.

## Data

The frames and the pedestrian boxes come from LLVIP [5], a visible and infrared paired dataset for low-light vision. Only the infrared frames are used. A frame name is six digits: the first two give the scene, the last four the frame number.

`ir-restore-prepare` reads the archive, as a zip file or as a folder, and writes one npz cache with every frame resized to 256 x 256 by area averaging, one channel, uint8. Boxes come from the Pascal VOC files and are rescaled to the resized frame. Four sets are cut from the sorted names:

- pool: every sixth training frame (about 2,000 frames), with boxes. The restorers draw their N training frames from it, with a seeded draw without replacement for each pair of N and seed.
- validation: training frames at sorted positions 3 modulo 60 (about 200 frames), disjoint from the pool. The classical filters are chosen on it.
- test: 1,000 evenly spaced test frames, with boxes.
- clips: 300 evenly spaced pairs of test frames of one scene whose frame numbers differ by one, taken from all sorted test names.

The dataset paper's comparison table says that one frame was selected per second, but it does not clearly say that this holds for LLVIP. The time between the two frames of a pair was therefore not verified: the pairs are consecutive frame numbers of a fixed camera.

LLVIP is released for non-commercial research. This repository does not store the dataset: the cache is written under `data/`, which git ignores. The few small figure crops kept in `results/` are the only LLVIP pixels in the repository. The dataset terms apply to anyone who reruns the code.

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
- `unet_l1`: the U-Net as a residual regressor, output = degraded + network(degraded), trained with an L1 loss on frames scaled to [-1, 1].
- `flow_K`: the same U-Net with two input channels (the noisy state and the degraded frame) and a time input, trained with the flow matching loss and sampled with K Euler steps, K = 1, 2, 4 and 8. One training gives all four. The starting noise comes from a generator seeded per family and frame, so a frame always gets the same output.

Both learned models use the same backbone class, the same number of optimizer steps, the same batch, the same crops and the same degradation sampler. The U-Net has base width 32, multipliers 1, 2 and 4, two residual blocks per level and one in the middle, GroupNorm with 8 groups, SiLU, and a sinusoidal time embedding that goes through an MLP and sets a scale and shift in every block. Upsampling is nearest neighbour followed by a convolution. The last convolution starts at zero. The flow model has 2,809,825 parameters and the regressor 2,809,537, one input channel less.

Training uses random 128 x 128 crops with random horizontal flips, batch 16, 3,000 steps by default, AdamW with learning rate 3e-4 and cosine decay to 10 percent, gradient clipping at 1.0, mixed precision only on CUDA and fixed seeds. The N training frames are a seeded draw from the pool, N in 10, 100 and 1000, with seeds 0, 1 and 2.

## Judges

**Image metrics** are computed per test frame and averaged. PSNR is on [0, 1] and capped at 100 dB for identical frames. SSIM uses a Gaussian window of 11 x 11 with sigma 1.5, K1 0.01 and K2 0.03 on the valid region; it is written in torch and checked against scikit-image in the tests. LPIPS [6] uses the AlexNet variant of the `lpips` package, with the single channel repeated to three and scaled to [-1, 1]. Differences between methods get a paired bootstrap interval over test frames, with 1,000 seeded resamples.

**Detection.** A Faster R-CNN with a MobileNetV3-Large FPN backbone, one class, trained on 1,000 clean pool frames, scores every condition by mAP@50 on the test frames. The share of the lost mAP that a method recovers is (restored - degraded) / (clean - degraded), and it is not defined when clean minus degraded is below 0.02.

**Stability.** On the clip pairs, the static mask comes from the clean frames only: both are blurred with a Gaussian of sigma 2 and a pixel is static when the blurred values differ by less than 0.03. The flicker of a set of outputs is the mean absolute difference between the output for frame b and the output for frame a over the static pixels. The two frames of a pair are degraded independently, as they would be in a real stream, and for flow sampling the noise is either independent or shared between them. This measures stability on static pixels of a fixed camera. It is not a video model.

## What is in the repo

```
src/ir_restore/
  degrade.py     degradation families and per-frame seeds
  classical.py   filter bank, choice per family, ir-restore-classical
  metrics.py     PSNR, SSIM, LPIPS wrapper, paired bootstrap, per-frame scores
  models.py      U-Net, flow matching loss, Euler sampler, regression loss
  train.py       training loop for both models
  restore.py     restorers that share one call signature
  data.py        archive reading, boxes, clip pairs, cache, ir-restore-prepare
  stability.py   static mask and flicker
tests/           one file per module, synthetic frames, no download
.github/workflows/ci.yml   ruff and pytest on Python 3.11 and 3.12
```

## Reproduce

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
pytest -q
```

The tests use small synthetic frames and need no download. With the LLVIP archive on disk:

```
ir-restore-prepare --source path/to/LLVIP.zip --dry-run
ir-restore-prepare --source path/to/LLVIP.zip --output data/llvip256.npz
ir-restore-classical --cache data/llvip256.npz --out results
```

`--source` takes the zip file or a folder, in the original layout (`infrared/<split>/*.jpg` and a folder whose name contains `annotation`) or as `<split>/thermal` next to `<split>/annotations`. `--dry-run` prints what was found and the planned set sizes, and writes nothing. When frames or annotation files are missing, the command prints the counts it found and exits with status 1.

`ir-restore-classical` writes `classical_choice.json` (the chosen pipeline per family and the validation PSNR of every pipeline), `classical_rows.json` (mean PSNR, SSIM and LPIPS of the degraded frames and of the classical output) and `classical_frames.json` (per-frame scores for the paired bootstrap). `--limit 50` scores 50 evenly spaced test frames, and `--no-lpips` skips LPIPS. The AlexNet weights for LPIPS are downloaded by torchvision on first use.

## Method notes

The flow model learns a velocity field along straight paths from noise to the clean frame, conditioned on the degraded frame $y$. With $x_0 \sim N(0, I)$, the clean frame $x_1$ and $t$ uniform on $(0, 1)$, the state is $x_t = (1 - t)\,x_0 + t\,x_1$, the target velocity is $x_1 - x_0$, and the loss is $\lVert v_\theta(x_t, y, t) - (x_1 - x_0) \rVert^2$. This is the rectified flow loss of [2], in the flow matching setting of [1]. Sampling takes $K$ Euler steps, $x_{k+1} = x_k + \tfrac{1}{K}\, v_\theta(x_k, y, k/K)$, from $x_0$ to the restored frame.

With one step the output is close to the conditional mean, which is what a regressor learns. More steps are expected to give sharper frames and usually a lower PSNR, the perception-distortion trade-off of [3]. The study measures this for K = 1, 2, 4 and 8. Related work includes an alternative to denoising diffusion for image restoration [4] and diffusion-based denoising of thermal infrared images [7].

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
- Each training size has three restorer seeds, so the spreads are rough.
- The classical baseline knows the family of each degradation and is tuned on validation frames degraded at the test severity. The learned models are not told the family.
- Stability is measured on static pixels of a fixed camera, for two frames one frame number apart. The time between the frames was not verified. It is not a video model and says nothing about moving content.
- Training is short, 3,000 steps by default, with a small U-Net. A longer run or a larger network could change the order of the methods.

## License

Apache License 2.0, see `LICENSE`.
