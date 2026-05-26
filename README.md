# TBF-Net

Code and experiment records for **TBF-Net: lightweight boundary-aware transparent obstacle segmentation**.

The repository focuses on the segmentation front-end used in the paper. It includes the model implementation, training and evaluation scripts, an inference-only checkpoint, and the tabulated results reported for Trans10K-v2, MSD, and TROSD. The original datasets are not redistributed here.

## Repository Layout

```text
.
├── checkpoints/        # Inference-only TBF-Net checkpoint
├── docs/               # Dataset and reproducibility notes
├── results/            # CSV/JSON tables used for the paper
├── src/                # Python package
├── tests/              # Lightweight unit tests
└── tools/              # Training, evaluation, prediction, and export scripts
```

## Environment

The code was developed with Python 3.10 and PyTorch 2.x.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows, activate the environment with:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset Layout

The training code expects a Trans10K-style directory:

```text
data/Trans10K_cls12/
├── train/
│   ├── images/
│   └── masks_12/
├── validation/
│   ├── images/
│   └── masks_12/
└── test/
    ├── images/
    └── masks_12/
```

For the binary transparent-obstacle setting, all non-zero mask labels are treated as foreground. See [docs/DATASETS.md](docs/DATASETS.md) for dataset links and adaptation notes.

## Quick Inference

```bash
python tools/predict_image.py \
  --input path/to/images \
  --checkpoint checkpoints/tbfnet_trans10k_binary_384.pt \
  --model-family auto \
  --model-variant auto \
  --task binary \
  --image-size 384 384
```

Prediction outputs are written to `outputs/predict_image/` by default.

## Train TBF-Net

```bash
python tools/train.py \
  --task binary \
  --model-family mobile_trans_segnet \
  --model-variant fusion_edge_aux \
  --data-root data/Trans10K_cls12 \
  --epochs 20 \
  --batch-size 4 \
  --image-size 384 384 \
  --edge-weight 0.05 \
  --edge-radius 2 \
  --boundary-weight 2.0 \
  --run-name tbfnet_trans10k_binary_20ep
```

The best checkpoint and training log will be saved under `runs/tbfnet_trans10k_binary_20ep/`.

## Evaluation

```bash
python tools/evaluate.py \
  --task binary \
  --checkpoint checkpoints/tbfnet_trans10k_binary_384.pt \
  --model-family auto \
  --model-variant auto \
  --data-root data/Trans10K_cls12 \
  --split validation \
  --batch-size 4 \
  --image-size 384 384
```

The released checkpoint corresponds to the following Trans10K-v2 binary validation result:

| mIoU | Foreground IoU | Pixel Acc. | Params |
| ---: | ---: | ---: | ---: |
| 0.9176 | 0.8827 | 0.9650 | 3.793M |

Additional tables are stored in `results/`.

## Citation

If this repository is useful for your work, please cite the associated paper once it is available. A provisional citation file is provided in [CITATION.cff](CITATION.cff).

## License

The code is released under the MIT License. Dataset licenses remain with the original dataset providers.
