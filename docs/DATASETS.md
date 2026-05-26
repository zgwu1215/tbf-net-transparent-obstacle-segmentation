# Datasets

This repository does not redistribute third-party datasets. Please download them from the original providers and follow their license terms.

## Trans10K-v2

The main experiments use Trans10K-v2 in a binary transparent-obstacle setting. All non-zero mask values are mapped to foreground.

- Project/code page: https://github.com/xieenze/Trans2Seg
- Paper page: https://www.ijcai.org/proceedings/2021/165

Expected local layout:

```text
data/Trans10K_cls12/
├── train/images
├── train/masks_12
├── validation/images
├── validation/masks_12
├── test/images
└── test/masks_12
```

## TROSD

TROSD is used as an external transparent/reflective object segmentation dataset. The paper experiments map all non-zero mask values to foreground for binary segmentation.

- Project page: https://provemj.github.io/trosd.github.io/

The split used in our experiments is:

| Split | Images |
| --- | ---: |
| Train | 6678 |
| Validation | 743 |
| Test | 3639 |

## MSD

MSD is used as an external mirror segmentation dataset. The paper experiments map all non-zero mask values to foreground.

- Project page: https://mhaiyang.github.io/ICCV2019_MirrorNet/index.html

The split used in our experiments is:

| Split | Images |
| --- | ---: |
| Train | 2450 |
| Validation | 613 |
| Test | 955 |

## Notes on Adaptation

For MSD and TROSD, image-mask pairs were reorganized into the same directory structure used by `Trans10KDataset`. No image content is included in this repository. The released CSV files under `results/` contain the aggregate metrics used in the paper.
