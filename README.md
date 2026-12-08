# RUMI-SST

RUMI-SST reconstructs nighttime sea surface temperature (SST) on a 0.02° grid from a background field and two nights of VIIRS and adjusted AVHRR observations. A single rectified-flow trajectory produces both SST and pixelwise model uncertainty.

Current-night observations enter the SST model through multiscale residual connections. At ocean pixels missed by both sensors, masked cross-attention selects preceding-night observations within an 8 × 8 window. The SST backbone uses time-conditioned convolutional blocks and linear attention, with separate observation encoders for the two nights. [FCDM](https://arxiv.org/abs/2603.09408) · [MALA](https://github.com/qhfan/MALA) · [ConvNeXt V2](https://github.com/facebookresearch/ConvNeXt-V2)

## Run a reconstruction

Use Python 3.10 or later. For GPU inference, install a CUDA build of PyTorch compatible with your GPU, then run the following from this directory.

```bash
pip install -r requirements.txt
python inference.py --patch-dir data/20230101 --output outputs/20230101.nc
```

The command loads the included weights, samples each patch in 32 Euler steps, and writes a single NetCDF mosaic with `sst` and `sigma_model` in °C, `land_mask`, and latitude and longitude coordinates. The default batch size is one. Use `--batch-size 16` if GPU memory permits. To select a day from a directory containing several dates, add `--date 20230101`.

## Input patches

Supply prepared NetCDF4 patches. Use names such as `20230101_r0000_c00000.nc` or `gulf_20230101_r0000_c00000.nc`. The row and column are the patch offsets in pixels, increasing southward and eastward. For a mosaic, supply a complete rectangular grid of 400 × 400 patches at a 200-pixel stride. A single patch is also valid.

| NetCDF variable | Contents |
| --- | --- |
| `l3s/lat`, `l3s/lon` | One-dimensional patch coordinates in degrees, spaced at 0.02°. Root-level `lat` and `lon` are also accepted. |
| `oisst/curr_background_sst` | Background SST in °C. The study used target-day OISST for training and a one-day damped-persistence OISST forecast for reconstruction. The loader also accepts `oisst/curr_truth_sst`. |
| `oisst/curr_background_mask`, `l3s/curr_mask` | Optional background validity flag (0 = valid) and high-resolution land flag (1 = land). Supply both to reproduce the study masks. |
| `viirs/curr_sst`, `avhrr/curr_sst` | Target-night satellite SST in °C, with evening AVHRR already adjusted to the VIIRS nighttime reference. |
| `viirs/prev_sst`, `avhrr/prev_sst` | Preceding-night SST in °C. A missing sensor field is treated as unavailable. |
| `l3s/curr_sst` | L3S-DY training and validation target in °C. Inference needs no target. |

Missing sensor pixels may be encoded as NaN or −999. The loader interpolates the background to the patch grid and uses its valid temperature bounds to normalize all SST fields. It expands spans below 5 °C to 5 °C and leaves normalized observations unclipped.

## Train

```bash
python train.py --train 'data/train/*.nc' --val 'data/val/*.nc'
```

For three GPUs with Accelerate and PyTorch compilation, as in the study setup, use

```bash
CUDA_VISIBLE_DEVICES=0,1,2 accelerate launch --multi_gpu --num_processes 3 --mixed_precision bf16 \
  train.py --train 'data/train/*.nc' --val 'data/val/*.nc' --compile
```

| Stage | Epochs | Trainable components | Batch per GPU |
| --- | ---: | --- | ---: |
| 1 | 20 | Background-conditioned SST model | 16 |
| 2 | 10 | SST model and current-night observation branch | 8 |
| 3 | 20 | SST model and both observation branches | 8 |
| 4 | 10 | Conditional variance head, with the stage 3 mean model frozen | 8 |

Stages 1–3 fit the SST prediction with a flow-velocity MSE. Stage 4 fits the conditional variance with a Gaussian velocity likelihood. Stages 2–4 apply random masks to the satellite inputs. Validation withholds the central 200 × 200 pixels from the satellite inputs and scores valid target pixels in that area at a reproducible random flow time.

The trainer saves EMA weights for each stage and a resumable `runs/rumi/last.pt`. Add `--resume runs/rumi/last.pt` to the same training command to continue from a completed epoch. To sample your own model, pass `--weights runs/rumi/best_stage4.pt` to `inference.py`.

## Weights and blending

The two files in `weights/` together hold the 39,375,554-parameter study model. They contain the original FP32 exponential moving average (EMA) tensors selected at epoch 52, after fitting the variance head to the frozen epoch 50 SST model. Both files load automatically.

`blending.py` combines overlapping patches with a separable Hann window and normalizes by the sum of valid weights at each pixel. The outer edges retain unit weight in the direction without a neighbouring patch. For uncertainty, it blends the **sum of step variances in °C²** before taking the square root. With $N=32$, $\tau_k=k/N$, per-patch standard deviation $\sigma_{p,k}$ and normalized spatial weights $w_p$, the reported value is

$$
\sigma_{\mathrm{model}} =
\sqrt{\frac{\sum_p w_p \sum_{k=0}^{N-1} \sigma_{p,k}^2}
                 {\sum_{k=0}^{N-1}(1-\tau_k)^2}}.
$$

Each input filename determines its noise seed, so moving the dataset preserves its initial noise. To reproduce an archived run that used absolute paths as seed keys, set `--noise-reference-dir` to the archive's original input directory and use the original seed and batch size.
