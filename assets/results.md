| Model | Params | Accuracy | Balanced acc. | Macro-F1 | ROC-AUC | Sensitivity (PNEUMONIA) | Specificity (PNEUMONIA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `simple_cnn` | 0.62 M | 93.30% | 92.69% | 0.9205 | 0.9743 | 94.16% | 91.23% |
| `res_se_cnn` | 2.83 M | 95.19% | 94.03% | 0.9418 | 0.9871 | 96.84% | 91.23% |
| `res_se_cnn_ema` | 2.83 M | 93.64% | 93.79% | 0.9255 | 0.9816 | 93.43% | 94.15% |
| `resnet18` | 11.18 M | 96.56% | 96.88% | 0.9594 | 0.9936 | 96.11% | 97.66% |
