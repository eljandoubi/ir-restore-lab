# Results tables

Note: chunks differ in ks.
Note: the training sizes have different numbers of seeds (N=10: 1, N=100: 3, N=1000: 1).

## 1. Image metrics by training size

Mean over the five families, then mean ± sd over seeds, with n - 1 in the sd.

| N | method | seeds | PSNR (dB) | SSIM | LPIPS |
| --- | --- | --- | --- | --- | --- |
| 10 | degraded | 1 | 24.36 | 0.5349 | 0.5601 |
| 10 | classical | 1 | 27.60 | 0.7781 | 0.3181 |
| 10 | unet_l1 | 1 | 29.70 | 0.8635 | 0.1941 |
| 10 | flow_1 | 1 | 27.20 | 0.6809 | 0.3770 |
| 10 | flow_8 | 1 | 28.59 | 0.8365 | 0.1866 |
| 100 | degraded | 3 | 24.36 ± 0.00 | 0.5349 ± 0.0000 | 0.5601 ± 0.0000 |
| 100 | classical | 3 | 27.60 ± 0.00 | 0.7781 ± 0.0000 | 0.3181 ± 0.0000 |
| 100 | unet_l1 | 3 | 30.25 ± 0.01 | 0.8736 ± 0.0013 | 0.1723 ± 0.0054 |
| 100 | flow_1 | 3 | 27.44 ± 0.09 | 0.6924 ± 0.0109 | 0.3410 ± 0.0086 |
| 100 | flow_2 | 3 | 28.81 ± 0.05 | 0.8141 ± 0.0008 | 0.2117 ± 0.0022 |
| 100 | flow_4 | 3 | 28.79 ± 0.01 | 0.8309 ± 0.0016 | 0.1771 ± 0.0032 |
| 100 | flow_8 | 3 | 28.51 ± 0.12 | 0.8332 ± 0.0036 | 0.1652 ± 0.0038 |
| 1000 | degraded | 1 | 24.36 | 0.5349 | 0.5601 |
| 1000 | classical | 1 | 27.60 | 0.7781 | 0.3181 |
| 1000 | unet_l1 | 1 | 30.30 | 0.8737 | 0.1759 |
| 1000 | flow_1 | 1 | 27.27 | 0.6711 | 0.3428 |
| 1000 | flow_8 | 1 | 28.13 | 0.8242 | 0.1649 |

## 2. Image metrics per family, N = 100

Mean ± sd over seeds, with n - 1 in the sd.

| family | method | PSNR (dB) | SSIM | LPIPS |
| --- | --- | --- | --- | --- |
| noise | degraded | 22.25 ± 0.00 | 0.3478 ± 0.0000 | 0.7059 ± 0.0000 |
| noise | classical | 29.90 ± 0.00 | 0.7876 ± 0.0000 | 0.2254 ± 0.0000 |
| noise | unet_l1 | 31.52 ± 0.03 | 0.8782 ± 0.0007 | 0.1264 ± 0.0043 |
| noise | flow_1 | 28.26 ± 0.08 | 0.6768 ± 0.0122 | 0.3066 ± 0.0151 |
| noise | flow_2 | 30.17 ± 0.05 | 0.8129 ± 0.0002 | 0.1770 ± 0.0008 |
| noise | flow_4 | 30.27 ± 0.04 | 0.8374 ± 0.0041 | 0.1399 ± 0.0037 |
| noise | flow_8 | 29.85 ± 0.10 | 0.8396 ± 0.0048 | 0.1329 ± 0.0036 |
| stripe | degraded | 24.58 ± 0.00 | 0.5002 ± 0.0000 | 0.4855 ± 0.0000 |
| stripe | classical | 29.30 ± 0.00 | 0.8636 ± 0.0000 | 0.1198 ± 0.0000 |
| stripe | unet_l1 | 34.66 ± 0.04 | 0.9553 ± 0.0014 | 0.0349 ± 0.0020 |
| stripe | flow_1 | 29.09 ± 0.22 | 0.7586 ± 0.0104 | 0.2291 ± 0.0122 |
| stripe | flow_2 | 31.15 ± 0.24 | 0.8846 ± 0.0053 | 0.0977 ± 0.0067 |
| stripe | flow_4 | 31.44 ± 0.21 | 0.9061 ± 0.0036 | 0.0679 ± 0.0058 |
| stripe | flow_8 | 31.45 ± 0.29 | 0.9169 ± 0.0044 | 0.0571 ± 0.0087 |
| blur | degraded | 26.19 ± 0.00 | 0.7560 ± 0.0000 | 0.4269 ± 0.0000 |
| blur | classical | 26.23 ± 0.00 | 0.7212 ± 0.0000 | 0.4769 ± 0.0000 |
| blur | unet_l1 | 29.38 ± 0.05 | 0.8730 ± 0.0030 | 0.2125 ± 0.0083 |
| blur | flow_1 | 27.18 ± 0.16 | 0.7050 ± 0.0146 | 0.3737 ± 0.0157 |
| blur | flow_2 | 28.32 ± 0.12 | 0.8209 ± 0.0025 | 0.2370 ± 0.0017 |
| blur | flow_4 | 28.17 ± 0.10 | 0.8344 ± 0.0038 | 0.2008 ± 0.0067 |
| blur | flow_8 | 27.82 ± 0.14 | 0.8341 ± 0.0053 | 0.1880 ± 0.0113 |
| lowres | degraded | 26.57 ± 0.00 | 0.7670 ± 0.0000 | 0.3833 ± 0.0000 |
| lowres | classical | 26.63 ± 0.00 | 0.8022 ± 0.0000 | 0.3645 ± 0.0000 |
| lowres | unet_l1 | 27.69 ± 0.06 | 0.8437 ± 0.0007 | 0.2452 ± 0.0075 |
| lowres | flow_1 | 26.42 ± 0.07 | 0.6929 ± 0.0125 | 0.3839 ± 0.0166 |
| lowres | flow_2 | 27.18 ± 0.02 | 0.7979 ± 0.0022 | 0.2664 ± 0.0022 |
| lowres | flow_4 | 27.10 ± 0.03 | 0.8109 ± 0.0017 | 0.2333 ± 0.0035 |
| lowres | flow_8 | 26.92 ± 0.09 | 0.8154 ± 0.0035 | 0.2169 ± 0.0093 |
| mixed | degraded | 22.19 ± 0.00 | 0.3036 ± 0.0000 | 0.7990 ± 0.0000 |
| mixed | classical | 25.92 ± 0.00 | 0.7160 ± 0.0000 | 0.4039 ± 0.0000 |
| mixed | unet_l1 | 28.00 ± 0.01 | 0.8178 ± 0.0016 | 0.2423 ± 0.0053 |
| mixed | flow_1 | 26.26 ± 0.11 | 0.6286 ± 0.0125 | 0.4116 ± 0.0103 |
| mixed | flow_2 | 27.24 ± 0.02 | 0.7545 ± 0.0009 | 0.2803 ± 0.0073 |
| mixed | flow_4 | 26.97 ± 0.06 | 0.7655 ± 0.0020 | 0.2435 ± 0.0045 |
| mixed | flow_8 | 26.53 ± 0.17 | 0.7599 ± 0.0066 | 0.2310 ± 0.0031 |

## 3. Paired bootstrap contrasts

First method minus second, over test frames. A positive PSNR difference or a negative LPIPS difference favours the first method. The interval ends are the range over seeds of the 95 percent bootstrap interval, which draws whole test scenes with replacement. The scenes column counts the scenes drawn from. With so few scenes a percentile interval tends to be too narrow, so read it as a rough guide.

| N | contrast | metric | family | seeds | scenes | mean difference | low end over seeds | high end over seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | flow_8 - unet_l1 | psnr | all | 1 | 7 | -1.108 | -1.190 | -1.026 |
| 10 | flow_8 - unet_l1 | lpips | all | 1 | 7 | -0.0075 | -0.0146 | -0.0015 |
| 10 | unet_l1 - classical | psnr | all | 1 | 7 | 2.107 | 1.845 | 2.347 |
| 10 | unet_l1 - classical | lpips | all | 1 | 7 | -0.1240 | -0.1649 | -0.0874 |
| 100 | flow_8 - unet_l1 | psnr | all | 3 | 7 | -1.739 | -1.897 to -1.722 | -1.741 to -1.472 |
| 100 | flow_8 - unet_l1 | lpips | all | 3 | 7 | -0.0071 | -0.0228 to -0.0166 | -0.0039 to 0.0078 |
| 100 | unet_l1 - classical | psnr | all | 3 | 7 | 2.655 | 2.393 to 2.419 | 2.865 to 2.897 |
| 100 | unet_l1 - classical | lpips | all | 3 | 7 | -0.1458 | -0.1896 to -0.1802 | -0.1172 to -0.1062 |
| 1000 | flow_8 - unet_l1 | psnr | all | 1 | 7 | -2.165 | -2.347 | -1.975 |
| 1000 | flow_8 - unet_l1 | lpips | all | 1 | 7 | -0.0110 | -0.0233 | -0.0007 |
| 1000 | unet_l1 - classical | psnr | all | 1 | 7 | 2.701 | 2.459 | 2.922 |
| 1000 | unet_l1 - classical | lpips | all | 1 | 7 | -0.1422 | -0.1803 | -0.1073 |

## 3b. Paired bootstrap contrasts per family, N = 100

As table 3.

| N | contrast | metric | family | seeds | scenes | mean difference | low end over seeds | high end over seeds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | flow_8 - unet_l1 | psnr | noise | 3 | 7 | -1.674 | -1.832 to -1.755 | -1.640 to -1.434 |
| 100 | flow_8 - unet_l1 | psnr | stripe | 3 | 7 | -3.208 | -3.896 to -3.187 | -3.258 to -2.701 |
| 100 | flow_8 - unet_l1 | psnr | blur | 3 | 7 | -1.566 | -1.949 to -1.690 | -1.565 to -1.149 |
| 100 | flow_8 - unet_l1 | psnr | lowres | 3 | 7 | -0.778 | -0.882 to -0.859 | -0.731 to -0.627 |
| 100 | flow_8 - unet_l1 | psnr | mixed | 3 | 7 | -1.468 | -1.758 to -1.489 | -1.445 to -1.059 |
| 100 | flow_8 - unet_l1 | lpips | noise | 3 | 7 | 0.0065 | -0.0115 to 0.0070 | 0.0088 to 0.0211 |
| 100 | flow_8 - unet_l1 | lpips | stripe | 3 | 7 | 0.0222 | 0.0110 to 0.0278 | 0.0179 to 0.0389 |
| 100 | flow_8 - unet_l1 | lpips | blur | 3 | 7 | -0.0245 | -0.0496 to -0.0257 | -0.0259 to -0.0067 |
| 100 | flow_8 - unet_l1 | lpips | lowres | 3 | 7 | -0.0282 | -0.0512 to -0.0416 | -0.0289 to -0.0053 |
| 100 | flow_8 - unet_l1 | lpips | mixed | 3 | 7 | -0.0113 | -0.0420 to -0.0262 | 0.0029 to 0.0146 |
| 100 | unet_l1 - classical | psnr | noise | 3 | 7 | 1.625 | 1.216 to 1.270 | 1.899 to 1.964 |
| 100 | unet_l1 - classical | psnr | stripe | 3 | 7 | 5.361 | 4.791 to 4.852 | 5.727 to 5.795 |
| 100 | unet_l1 - classical | psnr | blur | 3 | 7 | 3.150 | 2.537 to 2.704 | 3.572 to 3.647 |
| 100 | unet_l1 - classical | psnr | lowres | 3 | 7 | 1.061 | 0.819 to 0.905 | 1.204 to 1.319 |
| 100 | unet_l1 - classical | psnr | mixed | 3 | 7 | 2.080 | 1.744 to 1.775 | 2.351 to 2.365 |
| 100 | unet_l1 - classical | lpips | noise | 3 | 7 | -0.0990 | -0.1551 to -0.1492 | -0.0546 to -0.0426 |
| 100 | unet_l1 - classical | lpips | stripe | 3 | 7 | -0.0849 | -0.1099 to -0.1059 | -0.0621 to -0.0574 |
| 100 | unet_l1 - classical | lpips | blur | 3 | 7 | -0.2644 | -0.3228 to -0.3100 | -0.2291 to -0.2130 |
| 100 | unet_l1 - classical | lpips | lowres | 3 | 7 | -0.1193 | -0.1548 to -0.1377 | -0.0987 to -0.0843 |
| 100 | unet_l1 - classical | lpips | mixed | 3 | 7 | -0.1615 | -0.2142 to -0.2054 | -0.1234 to -0.1130 |

## 4. Detection, N = 100

mAP@50 of the detector, mean ± sd over seeds for the learned methods. The share is (restored - degraded) / (clean - degraded) and is not defined when clean minus degraded is below 0.02.

| family | clean | degraded | classical | unet_l1 | flow_1 | flow_8 |
| --- | --- | --- | --- | --- | --- | --- |
| noise | 0.747 | 0.485 | 0.620 | 0.696 ± 0.010 | 0.585 ± 0.013 | 0.651 ± 0.006 |
| stripe | 0.747 | 0.558 | 0.661 | 0.734 ± 0.010 | 0.638 ± 0.007 | 0.700 ± 0.004 |
| blur | 0.747 | 0.388 | 0.412 | 0.637 ± 0.015 | 0.513 ± 0.030 | 0.585 ± 0.013 |
| lowres | 0.747 | 0.454 | 0.481 | 0.584 ± 0.004 | 0.508 ± 0.013 | 0.564 ± 0.009 |
| mixed | 0.747 | 0.109 | 0.314 | 0.612 ± 0.025 | 0.460 ± 0.013 | 0.496 ± 0.008 |
| all | 0.747 | 0.399 | 0.498 | 0.653 ± 0.008 | 0.541 ± 0.009 | 0.599 ± 0.001 |

Share of the lost mAP recovered:

| family | classical | unet_l1 | flow_1 | flow_8 |
| --- | --- | --- | --- | --- |
| noise | 0.515 | 0.805 ± 0.037 | 0.380 ± 0.052 | 0.633 ± 0.023 |
| stripe | 0.544 | 0.932 ± 0.053 | 0.420 ± 0.034 | 0.750 ± 0.021 |
| blur | 0.065 | 0.692 ± 0.042 | 0.349 ± 0.084 | 0.548 ± 0.036 |
| lowres | 0.094 | 0.445 ± 0.015 | 0.185 ± 0.045 | 0.377 ± 0.032 |
| mixed | 0.322 | 0.789 ± 0.039 | 0.551 ± 0.020 | 0.607 ± 0.012 |
| all | 0.284 | 0.729 ± 0.022 | 0.408 ± 0.027 | 0.576 ± 0.002 |

## 5. Flicker on static pixels, N = 100

Mean absolute difference between the outputs for two consecutive frames. The static pixels are 55% of each frame. The clean pair sets the floor of the sensor itself. A method below it removes changes that are really there, and a constant output has no flicker at all, so read this table next to table 1. One seed has flicker rows, so there is no spread.

| method | mean over families | noise | stripe | blur | lowres | mixed |
| --- | --- | --- | --- | --- | --- | --- |
| clean frames (floor) | 0.0170 | 0.0170 | 0.0170 | 0.0170 | 0.0170 | 0.0170 |
| degraded | 0.0522 | 0.0872 | 0.0681 | 0.0161 | 0.0168 | 0.0730 |
| classical | 0.0226 | 0.0275 | 0.0283 | 0.0196 | 0.0137 | 0.0240 |
| unet_l1 | 0.0191 | 0.0219 | 0.0229 | 0.0148 | 0.0142 | 0.0216 |
| flow_8, independent noise | 0.0247 | 0.0278 | 0.0288 | 0.0190 | 0.0183 | 0.0295 |
| flow_8, shared noise | 0.0201 | 0.0237 | 0.0248 | 0.0144 | 0.0142 | 0.0234 |

## 6. Cost

Parameters and milliseconds per 256 x 256 frame, on the device of each row. Each time is the median duration of a call on a batch of 16 frames, divided by 16.

| method | device | parameters | ms per frame |
| --- | --- | --- | --- |
| unet_l1 | cuda | 2,809,537 | 17.66 |
| flow_1 | cuda | 2,809,825 | 17.73 |
| flow_2 | cuda | 2,809,825 | 35.39 |
| flow_4 | cuda | 2,809,825 | 70.28 |
| flow_8 | cuda | 2,809,825 | 139.25 |
| classical (tv_0.05), noise | cpu | none | 17.77 |
| classical (destripe), stripe | cpu | none | 1.54 |
| classical (unsharp_0.5), blur | cpu | none | 1.66 |
| classical (median_3), lowres | cpu | none | 9.97 |
| classical (tv_0.05), mixed | cpu | none | 15.78 |
