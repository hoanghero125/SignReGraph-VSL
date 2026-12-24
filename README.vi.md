# SignReGraph-VSL

[English](README.md) | **Tiếng Việt**

Nhận dạng ngôn ngữ ký hiệu Việt Nam (VSL): đưa vào video một ký hiệu, nhận về từ tiếng Việt tương ứng.

Dự án finetune [SignReGraph](https://github.com/CypriumCuprum/SignReGraph), mạng đồ thị trên khung xương đã được huấn luyện
với 2.731 ký hiệu Mỹ, để nhận dạng 100 ký hiệu Việt Nam. Repo bổ sung các bước còn thiếu để đi từ video tới chữ: trích
keypoint, đóng gói dữ liệu, xuất ONNX và công cụ nhận dạng bằng dòng lệnh.

> **Trạng thái:** đang finetune. Độ chính xác trên VSL sẽ được cập nhật sau khi đo trên những người ký hiệu mà model chưa
> từng thấy. Hiện chưa phát hành trọng số VSL.

## Cách hoạt động

1. Model pose xác định cánh tay, hai bàn tay, đường viền hàm và môi trong từng khung hình (77 điểm).
2. Hai mạng SignReGraph đọc chuyển động: một mạng nhìn vị trí khớp, một mạng nhìn vector nối các khớp.
3. Xác suất của hai mạng, lấy trung bình trên 10 lần lấy mẫu theo thời gian, cho ra từ cuối cùng.

Bộ nhận dạng chỉ nhận keypoint, nên trang phục và nền không ảnh hưởng trực tiếp tới dự đoán.

## Kết quả

### VSL-100

| Model | Top-1 val | Top-1 test |
|---|---|---|
| Joint | đang chạy | đang chạy |
| Bone | đang chạy | đang chạy |
| Joint + bone | đang chạy | đang chạy |

### Tái lập checkpoint gốc

Top-1 trên tập test ASL Citizen (32.941 video), dùng checkpoint do tác giả SignReGraph công bố:

| Luồng | Công bố | Tái lập |
|---|---|---|
| Joint | 82,28 | 82,29 |
| Bone | 79,97 | 79,97 |
| Joint + bone | 84,05 | 84,20 |

## Nhận dạng video

Cần file model đã xuất (`vsl.onnx`) và danh sách từ (`classes.json`). Không cần PyTorch.

```bash
pip install rtmlib onnxruntime-gpu opencv-python-headless "numpy<2"

python tools/sign2text.py --model vsl.onnx --classes classes.json video.mp4
```

| Tùy chọn | Ý nghĩa |
|---|---|
| `--device cpu` | Chạy không cần GPU (cài `onnxruntime` thay cho `onnxruntime-gpu`) |
| `--min-conf 0.6` | In `?` khi xác suất cao nhất thấp hơn ngưỡng |
| `--bone-weight 0.5` | Trọng số của luồng bone khi lấy trung bình |

## Huấn luyện với dữ liệu của bạn

1. Cài môi trường theo [docs/PYTORCH2.md](docs/PYTORCH2.md).
2. Tải checkpoint ASL Citizen từ [SignReGraph](docs/SIGNREGRAPH.md#pretrained-models-and-our-logging-file), đặt vào
   `checkpoints/aslcitizen_joint/` và `checkpoints/aslcitizen_bone/`.
3. Trích keypoint và đóng gói theo [docs/KEYPOINTS.md](docs/KEYPOINTS.md), lưu thành `data/signlanguage_vsl/100vsl.pkl`.
4. Finetune hai luồng:

```bash
bash tools/dist_train.sh configs/signlanguage_vsl/100_j.py 1 --validate
bash tools/dist_train.sh configs/signlanguage_vsl/100_b.py 1 --validate
```

5. Xuất model:

```bash
PYTHONPATH=. python tools/export_onnx.py configs/signlanguage_vsl/100_j.py JOINT.pth \
    configs/signlanguage_vsl/100_b.py BONE.pth vsl.onnx
```

## Dữ liệu

Dataset VSL là dữ liệu **riêng tư và không được phân phối**. Repo không chứa video, keypoint hay danh tính người ký hiệu.
Thành phần, cách làm sạch và cách chia tập được mô tả trong [docs/VSL_DATASET.md](docs/VSL_DATASET.md) (tiếng Anh).

## Giới hạn

- **Từng từ một.** Model nhận dạng ký hiệu rời, không dịch cả câu.
- **Chỉ 100 từ.** Động tác nào cũng bị gán vào một trong 100 từ. Dùng `--min-conf` để loại kết quả không chắc chắn.
- **Điều kiện quay.** Dữ liệu huấn luyện gồm một người, nhìn thẳng camera, thường đứng trước tường trơn.
- **Chưa được chuyên gia VSL thẩm định.** Nhãn mới được kiểm tra tính nhất quán, chưa đối chiếu với từ điển chuẩn.
- Không dùng cho giao tiếp y tế, pháp lý hay khẩn cấp.

## Trích dẫn và ghi nhận

Model và checkpoint pretrain là công trình của nhóm tác giả SignReGraph. Vui lòng trích dẫn bài báo của họ:

> Vu Ket Dong, Vu Hoai Nam. *SignReGraph: rethinking skeleton-based sign language recognition with masked
> self-supervision.* Multimedia Systems 32(10), 616 (2026). [doi:10.1007/s00530-026-02686-z](https://doi.org/10.1007/s00530-026-02686-z)

BibTeX và danh sách đầy đủ các dự án nền tảng (ProtoGCN, PYSKL, MMPose, rtmlib, ASL Citizen) có trong
[README tiếng Anh](README.md#citation). Xin cảm ơn tất cả những người đã quay ký hiệu cho dataset VSL.

## Giấy phép

SignReGraph chưa công bố giấy phép, nên bản fork này cũng chưa khai báo. ASL Citizen, dữ liệu dùng để pretrain, chỉ cho phép
nghiên cứu phi thương mại; hãy kiểm tra điều khoản trước khi dùng trọng số cho mục đích khác.
