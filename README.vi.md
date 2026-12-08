# MD Image Classification: Phát hiện viêm phổi trên ảnh X-quang ngực bằng CNN

🇬🇧 [English version](README.md) (tài liệu đầy đủ, bảng kết quả và hình minh hoạ)

Dự án phân loại ảnh y tế viết bằng **PyTorch**, gồm đủ các bước: tải dữ liệu có nhãn, huấn
luyện trên CPU hoặc GPU, đánh giá bằng các chỉ số lâm sàng, giải thích dự đoán bằng Grad-CAM,
rồi **lượng tử hoá INT8 và xuất ONNX** để triển khai.

![Grad-CAM](assets/gradcam.jpg)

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
- **Kỹ thuật phần mềm:** 27 test pytest, Ruff, CI trên GitHub Actions.

## Kết quả trên tập test (582 ảnh)

Xem bảng đầy đủ trong [README.md](README.md#results). Mô hình `res_se_cnn` (2.8M tham số,
ảnh 160×160) đạt accuracy **95.2%**, ROC-AUC **0.987**, độ nhạy với PNEUMONIA **96.8%**.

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
