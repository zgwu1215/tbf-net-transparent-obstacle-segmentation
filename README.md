# TBF-Net

**TBF-Net: scale-disagreement modulation and spatially gated decoding for transparent obstacle segmentation**

This repository contains the TBF-Net implementation, its three Trans10K-v2 inference checkpoints and the measurements used in the paper.

## Reproduce the reported numbers

Run `python report.py` from the repository root with Python 3.10 and NumPy installed. No GPU or dataset download is needed for this step. The script computes metrics from the recorded counts, then averages over seeds 1572, 1582 and 1592. Standard deviations use the sample convention.

| Record | Contents | Paper |
| --- | --- | --- |
| [test.csv](results/test.csv) | Test pixel and boundary counts for 18 configurations | Tables 1 and 3, Fig. 7 |
| [ablation.csv](results/ablation.csv) | Validation pixel counts for four cumulative changes | Table 2 |
| [occupancy.csv](results/occupancy.csv) | TBF-Net counts by foreground coverage, split at 60% | Sect. 4.8 |
| [timing.csv](results/timing.csv) | 265 completed image-scan updates over 15 s | Table 4, Fig. 12 |

On the 4,428 test images, mean foreground IoU is 90.43%, mIoU is 93.30% and boundary F1 is 79.07%. Counts are pooled over each split before computing ratios. Both sides of a four-neighbour label change form the contour. A match can be up to two pixels away in either coordinate. The windows, glass doors and glass walls subset contains only images whose nonzero labels belong to classes 4, 5 and 8.

## Evaluate the released weights

Install the dependencies with `python -m pip install -r requirements.txt`. Obtain [Trans10K-v2 from its authors](https://github.com/xieenze/Trans2Seg). Set `ROOT` to the directory containing `train`, `validation` and `test`, each with `images` and `masks_12`. The split sizes are 5,000, 1,000 and 4,428. All nonzero labels are foreground.

```bash
ROOT=/path/to/Trans10K_cls12
for SEED in 1572 1582 1592; do
    python run.py evaluate --data "$ROOT" --seed "$SEED"
done
```

The checkpoints contain only the 5,727,290-parameter mask network and its buffers. Evaluation uses 384 x 384 RGB images, batch size 2, a strict probability threshold of 0.5 and no test-time augmentation. Small numerical differences are possible across hardware and library versions.

## Train and validate

The four variants follow Table 2 in order. `reference` uses MobileNetV3-Large and an ASPP decoder. `encoder` changes the sampling grid and adds scale selection. `decoder` adds residual context and spatial gating. `tbfnet` also uses the boundary-weighted objective and the training-only edge branch.

```bash
for MODEL in reference encoder decoder tbfnet; do
    for SEED in 1572 1582 1592; do
        OUT="runs/${MODEL}_${SEED}.pt"
        python run.py train --data "$ROOT" --variant "$MODEL" --seed "$SEED" --checkpoint "$OUT"
        python run.py evaluate --data "$ROOT" --variant "$MODEL" --seed "$SEED" --checkpoint "$OUT" --split validation
    done
done
```

Training starts from ImageNet weights and uses FP32, batch size 4, AdamW (learning rate 0.0003, weight decay 0.0001) and cosine decay over 80 epochs. Validation runs every two epochs. The first checkpoint reaching the highest validation mIoU is retained. The other comparison methods are represented by their recorded test counts, not training implementations.

## Embedded measurements

The Jetson AGX Orin run used a separate TensorRT deployment checkpoint at batch size 1. The 15 s measurement window followed a 6 s warm-up. The system processed 265 distinct pairs (17.67 Hz), with new points in 230 updates (15.33 Hz). The three monitored power rails averaged 20.52 W in total.

In `timing.csv`, `output_ms` is relative to the start of the window. Differences between successive timestamps give 264 output intervals. `camera_to_output_ms` starts at host reception and ends when the geometric result is ready. `new_points` and `frame_solve` flag nonempty updates and fresh window-frame solutions. These records reproduce the timing statistics, not a sensor replay.

## Attribution

The scale-selection block in [scale_selection.py](scale_selection.py) adapts [LSKNet](https://github.com/zcablii/LSKNet/tree/4671650cb38830370d63df81078338c2a3b8eb58) by Li et al. (ICCV 2023), MCG-NKU, under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The changes are documented in the module. The [MIT license](LICENSE) applies to the remaining original code. The dataset is distributed by its authors.
