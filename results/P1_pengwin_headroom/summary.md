# PENGWIN X-ray headroom run, fold 0

## Labels of the held-out CTs

- Fragments per image: mean 5.17, median 5, max 8
- Images with at least one secondary fragment: 100.0%
- Largest fragment of a bone carries id 1: 95.4%
- Bone pixels in overlap (two or more fragments): 21.1%

## Results

| Measure | Representation ceiling (ground truth through primary + secondary encoding) | ConvNeXt U-Net, primary + secondary |
|---|---|---|
| Fragment IoU (image mean) | 0.937 | 0.685 |
| Fragment IoU (all fragments pooled) | 0.922 | 0.666 |
| Anatomy IoU | 0.994 | 0.889 |
| False fragments per image | 0.226 | 0.404 |
| Fused fragments per image | 0.268 | 0.760 |
| Recall in overlapping pixels | 0.972 | 0.806 |
| Recall outside overlapping pixels | 0.990 | 0.934 |
| Fragment IoU, small (<1,500 px) | 0.711 (n 676) | 0.131 (n 179) |
| Fragment IoU, medium (1,500-10,000 px) | 0.862 (n 3222) | 0.509 (n 784) |
| Fragment IoU, large (>10,000 px) | 0.974 (n 6433) | 0.804 (n 1595) |

## Reading against the rule of Analysis/47 section 5

- Recall outside overlap minus recall inside overlap: 0.128 (at least .10: overlap is a real gap)
- Ceiling of the primary + secondary encoding: fragment IoU 0.937; every network using this encoding is capped there.
- Training: 73.27 min, 35.9 images per second.
