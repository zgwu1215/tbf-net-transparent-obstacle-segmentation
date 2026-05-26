# Reproducibility Notes

## Main Configuration

- Task: binary transparent-obstacle segmentation
- Input size: `384 x 384`
- Backbone: MobileNetV3-Large
- TBF-Net variant: `fusion_edge_aux`
- Optimizer: AdamW
- Initial learning rate: `3e-4`
- Weight decay: `1e-4`
- Random seed: `42`
- Edge supervision weight: `0.05`
- Boundary radius: `2`
- Boundary loss weight: `2.0`

## Running the Main Model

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
  --seed 42 \
  --run-name tbfnet_trans10k_binary_20ep
```

## Batch Benchmark Script

For a fuller comparison against the implemented baselines:

```bash
bash tools/run_binary_paper_benchmark_linux.sh /path/to/Trans10K_cls12
```

The script trains TBF-Net and baseline segmentation models with the same data root and image size. Adjust `SCREEN_EPOCHS`, `FORMAL_EPOCHS`, `BATCH_SIZE`, and `NUM_WORKERS` as environment variables when needed.

## Released Results

The `results/` directory contains:

- `trans10k_ablation_and_baselines.csv`
- `main_results_msd_trosd.csv`
- `complexity_fps.csv`
- `cross_dataset_generalization.csv`
- `dataset_summary.json`

These files are provided to make the reported tables traceable without redistributing the datasets.
