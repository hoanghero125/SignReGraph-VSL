# SignReGraph-VSL

[English](README.md) | **Tiếng Việt**

Nhận dạng ngôn ngữ ký hiệu Việt Nam (VSL): đưa vào video một ký hiệu, nhận về từ tiếng Việt tương ứng.

Dự án finetune [SignReGraph](https://github.com/CypriumCuprum/SignReGraph), mạng đồ thị trên khung xương đã được huấn luyện
với 2.731 ký hiệu Mỹ, để nhận dạng 124 ký hiệu Việt Nam. Repo bổ sung các bước còn thiếu để đi từ video tới chữ: trích
keypoint, đóng gói dữ liệu, xuất ONNX và công cụ nhận dạng bằng dòng lệnh.

**Đúng 99,49% (top-1)** với 100 ký hiệu ban đầu, trên 7 người ký hiệu mà model chưa từng thấy ([chi tiết](#kết-quả)). Với
người ký hiệu từ một nguồn khác thì thấp hơn: 83,6%. Trọng số VSL chưa được phát hành.

## Cách hoạt động

1. Model pose xác định cánh tay, hai bàn tay, đường viền hàm và môi trong từng khung hình (77 điểm).
2. Các mạng SignReGraph đọc chuyển động: luồng joint nhìn vị trí khớp, luồng bone nhìn vector nối các khớp. Mỗi luồng lấy
   trung bình hai mạng được finetune với thiết lập khác nhau.
3. Xác suất, lấy trung bình trên 10 lần lấy mẫu theo thời gian, cho ra từ cuối cùng.

Bộ nhận dạng chỉ nhận keypoint, nên trang phục và nền không ảnh hưởng trực tiếp tới dự đoán.

## Kết quả

### VSL-100

Top-1 (%). Ở cả hai phép đo, người ký hiệu dùng để chấm đều không có trong dữ liệu huấn luyện.

| Model | Kiểm tra chéo (40 người, 11.451 clip) | Test (7 người, 2.562 clip) |
|---|---|---|
| Cấu hình A, joint | 98,22 | 99,49 |
| Cấu hình A, bone | 98,46 | 98,20 |
| Cấu hình A, joint + bone | 98,99 | 99,38 |
| Cấu hình B, joint | 98,43 | 98,75 |
| Cấu hình B, bone | 98,52 | 98,75 |
| Cấu hình B, joint + bone | 99,14 | 99,18 |
| **A + B, joint + bone (được chọn)** | **99,20** | **99,26** |

- **Cấu hình A**: `100_j.py`, `100_b.py`, learning rate 5e-4. **Cấu hình B**: `100_j_crop.py`, `100_b_crop.py`, learning
  rate 2.5e-3 và cắt ngẫu nhiên theo thời gian, train sau lượt làm sạch cuối của tập train.
- Phương án gộp được chọn bằng kiểm tra chéo 3 phần theo người ký hiệu, trước khi chấm test. Cấu hình A cao hơn một chút
  trên test, nhưng chỉ chênh 3 clip và lựa chọn không bị thay đổi theo test.
- Model kiểm tra chéo train 12 epoch, model chấm test train 30 epoch. Tất cả dùng checkpoint cuối.
- Chênh lệch giữa các bản gộp nằm trong mức nhiễu. Khác biệt giữa người ký hiệu lớn hơn: trong kiểm tra chéo, video webcam
  đạt 97,55%, video còn lại đạt 99,38%.
- Lỗi hay gặp nhất trên test là *Thương* bị nhận thành *Nôn ói*: cả hai đều đưa tay từ mặt ra phía trước.

**Loại kết quả không chắc chắn** (`--min-conf`, đo bằng kiểm tra chéo):

| Ngưỡng | Số clip được trả lời | Độ chính xác trên các clip đó |
|---|---|---|
| không dùng | 100% | 99,20% |
| 0,5 | 98,6% | 99,70% |
| 0,7 | 96,0% | 99,84% |

Tất cả clip này đều là một trong 100 ký hiệu. Khả năng loại các động tác khác chưa được đo.

### VSL-124: thêm 24 ký hiệu và các cách ký khác của từ đã biết

Model 100 từ chỉ đọc đúng khoảng một nửa số clip từ nguồn thứ hai, [VieSign-10K](https://zenodo.org/records/23610105), vì
nhiều từ được ký khác đi. VSL-124 đưa nguồn này vào huấn luyện: 24 ký hiệu mới và cách ký mới của 47 từ đã biết. Toàn bộ
clip cũ vẫn nằm trong tập train, nên model vừa học mới vừa ôn cũ.

Top-1 (%), A + B, joint + bone. Không người ký hiệu nào đã xác định được trong tập train xuất hiện khi chấm.

| Clip dùng để chấm | 100 từ, trước | 124 từ, sau |
|---|---|---|
| Test ban đầu (7 người, 2.562 clip) | 99,26 | **99,49** |
| Nguồn thứ hai, từ đã biết (5 người, 61 clip) | 50,8 | **83,6** |
| Nguồn thứ hai, từ mới (cùng 5 người, 53 clip) | không có | 90,6 |

- Test ban đầu được chấm với đủ 124 đáp án. Được thêm 12 clip, mất 6 clip, nằm trong mức nhiễu (McNemar p = 0,24): model
  không quên, nhưng cũng chưa thể khẳng định tốt hơn ở tập này.
- **Từ bị giảm:** *An ủi* từ 28 xuống 25 trên 28 clip (nhầm thành *Giúp*, đều của một người), *Ban ngày* và *Xin phép* mỗi
  từ một clip. **Từ tăng:** *Thương* từ 30 lên 39 trên 45, *Sốt* từ 32 lên 34 trên 35.
- Hai tập chấm của nguồn thứ hai còn nhỏ: mỗi clip tương đương khoảng 2 điểm, phần lớn từ mới chỉ có 1 đến 4 clip.
- Khoảng một nửa số lỗi còn lại ở nguồn này là giữa các từ gần nghĩa, như *Tối* và *Ban đêm*.
- Cấu hình: `124_j.py`, `124_b.py` (A) và `124_j_crop.py`, `124_b_crop.py` (B), 12 epoch, checkpoint cuối. Quy tắc lặp clip
  được chốt trước khi chấm, không tinh chỉnh gì theo các tập test này.

`tools/check_forgetting.py` in bảng so sánh từng từ như trên cho hai model bất kỳ.

### Webcam trực tiếp: chỗ ngồi quan trọng hơn độ nét của hình

Mạng nhận toạ độ đã chia cho bề ngang và bề cao khung hình, nên người ngồi xa hoặc ngồi lệch sẽ rơi ra ngoài vùng đã học.
Trước khi đoán, hãy đưa khung xương về chỗ: lấy trung vị vị trí hai vai của clip, co giãn để vai rộng bằng 0,25 khung 16:9 và
đặt điểm giữa hai vai ở (0,50; 0,52). Người đã ngồi trong vùng đã học (vai rộng 0,20 đến 0,42 bề ngang) thì giữ nguyên.

Clip chấm của nguồn thứ hai được dựng lại thành hình webcam, JPEG 960x540, trọn clip, bằng VSL-124 huấn luyện không có những người này. Vị
trí đích chọn trên 2 người (53 clip), chấm trên 3 người còn lại (61 clip), clip nào cũng đưa về chỗ. "Chắc" là đúng với xác suất từ 0,6.

| 61 clip | Đúng, để nguyên → đưa về chỗ | Đúng và chắc, để nguyên → đưa về chỗ |
|---|---|---|
| Ngồi bình thường | 49 → 52 | 39 → 45 |
| Ngồi xa | 40 → 53 | 18 → 43 |
| Khung xương từ video gốc (mức trần) | 51 | 45 |

- Gần như toàn bộ phần mất khi ngồi xa là do vị trí trong khung. Dò bàn tay chỉ làm mất 2 đến 3 clip; làm mượt khung người
  không giảm độ rung.
- **Người thuận tay trái.** Clip huấn luyện hầu hết là người thuận tay phải. Khi cổ tay trái đi hơn 65% quãng đường thì chạy thêm
  khung xương soi gương (đổi điểm trái với phải, x thành 1 - x) và lấy câu trả lời chắc hơn. Làm vậy với mọi người thì người
  thuận tay phải bị kém đi, nên không khuyến nghị.
- **Tác dụng phụ.** Đưa về chỗ cũng làm model chắc hơn với động tác không phải ký hiệu, nhất là khi tay chỉ giữ yên. Nên hỏi lại
  mỗi khi cổ tay và các đầu ngón nằm gọn trong 0,12 bề rộng vai suốt 80% thời gian giơ tay, dù model chắc đến đâu. Khoảng 3% ký hiệu
  thật ở tập validation rơi vào luật này.
- **Hai từ giống nhau.** Đoán thêm clip ở nhịp nhanh 1,7 lần rồi lấy trung bình; hai nhịp cùng ra một từ mà nhịp
  thường chắc hơn trung bình thì giữ nhịp thường. Từ thứ hai vẫn từ 0,25 trở lên
  thì hỏi "X hay Y?" thay vì trả lời luôn. Cả hai mức chọn trên tập kiểm định và 2 người dùng để chọn. Trên 61 clip của 3 người
  còn lại, phát lại qua bộ cắt ký hiệu trực tiếp, số lần sai từ 5 xuống 0, số lần đúng từ 42 xuống 40; phần còn lại thành câu
  hỏi có kèm từ đúng.
- **Ký hiệu vốn là thế tay tĩnh.** Vài từ tự nhiên đã giữ yên tay ("Nghe", "Ăn", "Nghỉ ngơi"). Nhận luôn, không hỏi, khi độ chắc từ
  0,80 và 21 điểm bàn tay cách một thế tay trong dữ liệu học không quá 0,12 bề rộng vai.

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
| `--min-conf 0.5` | In `?` khi xác suất cao nhất thấp hơn ngưỡng |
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

Đây là cấu hình A. Với cấu hình B, dùng `100_j_crop.py` và `100_b_crop.py`.

5. Xuất model:

```bash
PYTHONPATH=. python tools/export_onnx.py configs/signlanguage_vsl/100_j.py JOINT.pth \
    configs/signlanguage_vsl/100_b.py BONE.pth vsl.onnx
```

Muốn gộp nhiều mạng trong một luồng, ngăn cách các checkpoint bằng dấu phẩy: `JOINT_A.pth,JOINT_B.pth`.

## Dữ liệu

Dataset VSL chính là dữ liệu **riêng tư và không được phân phối**. Repo không chứa video, keypoint hay danh tính người ký hiệu.
Thành phần, cách làm sạch và cách chia tập được mô tả trong [docs/VSL_DATASET.md](docs/VSL_DATASET.md) (tiếng Anh).
Nguồn thứ hai là bộ công khai [VieSign-10K](https://zenodo.org/records/23610105) (CC BY 4.0), chỉ dùng keypoint.

## Giới hạn

- **Từng từ một.** Model nhận dạng ký hiệu rời, không dịch cả câu.
- **Chỉ 124 từ.** Động tác nào cũng bị gán vào một trong 124 từ. Dùng `--min-conf` để loại kết quả không chắc chắn.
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
