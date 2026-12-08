# MD Image Classification: Phát hiện viêm phổi trên ảnh X-quang ngực bằng CNN

🇬🇧 [English version](README.md) (tài liệu đầy đủ, bảng kết quả và hình minh hoạ)

Dự án phân loại ảnh y tế viết bằng **PyTorch**, gồm đủ các bước: tải dữ liệu có nhãn, huấn
luyện trên CPU hoặc GPU, đánh giá bằng các chỉ số lâm sàng, giải thích dự đoán bằng Grad-CAM,
rồi **lượng tử hoá INT8 và xuất ONNX** để triển khai.

![Grad-CAM](assets/gradcam.jpg)

## Demo trực tuyến

**▶ Dùng thử ngay trên trình duyệt: [theluu.github.io/MD-Image-Classfication](https://theluu.github.io/MD-Image-Classfication/)**. Không cần cài đặt gì,
ảnh không bị gửi đi đâu. Model INT8 (ONNX) chạy trực tiếp trong trình duyệt bằng ONNX Runtime Web và có hiển thị Grad-CAM.

## Giao diện web chạy trên máy (Gradio)

![Demo](assets/demo.png)

```bash
pip install gradio
python app.py        # mở http://127.0.0.1:7860   (thêm --share để có link công khai tạm thời)
```

Bạn có thể upload ảnh X-quang ngực hoặc bấm vào ảnh mẫu. Giao diện hiển thị kết luận, xác suất từng lớp,
bản đồ nhiệt Grad-CAM và thời gian suy luận. Có thể chuyển qua lại giữa ResNet-18 và Res-SE-CNN,
bản FP32 hoặc bản INT8. Nếu máy chưa có trọng số, ứng dụng tự tải từ GitHub Release.

## Điểm nổi bật

- **3 mô hình:** `simple_cnn` (baseline), `res_se_cnn` (CNN có residual connection và
  attention Squeeze-and-Excitation, tự train từ đầu), `resnet18` (transfer learning từ ImageNet).
- **Chọn thiết bị:** `--device auto | cpu | cuda | cuda:N | mps`. Chế độ `auto` ưu tiên GPU
  NVIDIA, sau đó đến GPU Apple Metal, cuối cùng là CPU. Lệnh `python train.py --list-devices`
  liệt kê các thiết bị máy đang có.
- **Huấn luyện:** AdamW, warm-up kết hợp cosine LR, xử lý mất cân bằng lớp, EMA, early
  stopping, AMP, `channels_last`, `torch.compile`.
- **Train tiếp khi bị ngắt** (hết pin, Ctrl-C): checkpoint `last.pt` được lưu sau mỗi epoch.
  `--resume auto` khôi phục trọng số, optimizer, LR schedule, EMA, history, bộ đếm early stopping và RNG.
- **Metric:** accuracy, balanced accuracy, precision, recall (độ nhạy), specificity (độ đặc
  hiệu), F1 theo từng lớp, macro/weighted F1, ROC-AUC, confusion matrix. Phần metric có unit
  test so khớp với scikit-learn.
- **Tối ưu cho triển khai:** gộp Conv+BN, dynamic quantization, **static PTQ INT8** (FX graph
  mode), TorchScript, ONNX Runtime, kèm benchmark kích thước, độ trễ và độ chính xác.
- **Kỹ thuật phần mềm:** 42 test pytest, Ruff, CI trên GitHub Actions.

## Kết quả trên tập test (582 ảnh)

| Model | Params | Accuracy | Balanced acc. | Macro-F1 | ROC-AUC | Sensitivity (PNEUMONIA) | Specificity (PNEUMONIA) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `simple_cnn` | 0.62 M | 93.30% | 92.69% | 0.9205 | 0.9743 | 94.16% | 91.23% |
| `res_se_cnn` | 2.83 M | 95.19% | 94.03% | 0.9418 | 0.9871 | 96.84% | 91.23% |
| `res_se_cnn_ema` | 2.83 M | 93.64% | 93.79% | 0.9255 | 0.9816 | 93.43% | 94.15% |
| `resnet18` | 11.18 M | 96.56% | 96.88% | 0.9594 | 0.9936 | 96.11% | 97.66% |

- Residual và SE attention giúp model tự train tăng từ 93.3% (`simple_cnn`) lên 95.2%.
- EMA làm đường cong validation ổn định hơn hẳn, nhưng early stopping theo macro-F1 dừng sớm ở epoch 6 nên điểm test thấp hơn. Chi tiết xem phần ablation trong README tiếng Anh.
- `res_se_cnn` tự train từ đầu, ít hơn ResNet-18 4 lần tham số mà accuracy chỉ thấp hơn khoảng 1.4 điểm.
- **Lượng tử hoá INT8 (static PTQ)** trên ResNet-18 giảm kích thước **4 lần** (44.7 → 11.3 MB),
  chạy nhanh hơn **3.1 lần** trên CPU, accuracy chỉ giảm 0.3 điểm.
  Bảng chi tiết xem trong [README.md](README.md#optimization-and-quantization-cpu-inference).

## Phát hiện ảnh "không phải X-quang ngực" (OOD)

Model phân loại luôn buộc phải chọn 1 trong 2 lớp. Ở phiên bản đầu, khi đưa vào một ảnh vẽ tay trên
bảng trắng, demo vẫn trả lời "PNEUMONIA, độ tin cậy 98.5%". Vì vậy mỗi checkpoint giờ đi kèm một
**bộ phát hiện dữ liệu ngoài phân phối (OOD)**:
- Đo khoảng cách Mahalanobis từ đặc trưng CNN của ảnh tới phân phối đặc trưng của tập train
  (phương pháp của Lee et al., NeurIPS 2018; ma trận hiệp phương sai ước lượng bằng Ledoit-Wolf).
- Ngưỡng là percentile thứ 99.5 trên tập validation.
- Ảnh vượt ngưỡng sẽ bị từ chối, không đưa ra chẩn đoán.

Kết quả trên 570 ảnh OOD (ảnh tự nhiên, X-quang bàn tay, nhiễu):
- ResNet-18 loại **100%**, Res-SE-CNN loại **98.8–100%**.
- Vẫn chấp nhận **99.5–99.7%** ảnh X-quang ngực thật.
- AUROC đạt 0.999–1.000. Nếu chỉ dựa vào độ tin cậy softmax, AUROC chỉ là 0.15–0.86.

Bộ kiểm tra này hoạt động ở cả `predict.py`, giao diện Gradio và trang web.

## Chạy nhanh

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py                        # tải dataset có nhãn (Roboflow Universe, CC BY 4.0)
python train.py --model res_se_cnn --run-name res_se_cnn          # tự chọn GPU nếu có
python train.py --model res_se_cnn --run-name res_se_cnn --resume auto   # train tiếp sau khi bị ngắt
python evaluate.py --checkpoint runs/res_se_cnn/best.pt --split test
python predict.py --checkpoint runs/res_se_cnn/best.pt --images anh.jpg --gradcam cam/
python optimize.py --checkpoint runs/res_se_cnn/best.pt --onnx   # lượng tử hoá INT8 và benchmark
pytest
```

Để tải trực tiếp từ Roboflow, đặt `ROBOFLOW_API_KEY` rồi chạy
`python scripts/download_data.py --source roboflow --workspace ... --project ... --version ...`.

> ⚠️ Dự án chỉ phục vụ nghiên cứu và học tập, không phải thiết bị y tế.
