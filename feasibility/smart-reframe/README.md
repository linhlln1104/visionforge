# Cắt video ngang thành dọc bám chủ thể · Thử khả thi

**Chưa đạt tiêu chí đã khóa, nhưng dùng được nếu có người sửa.** Tốt hơn rõ khung cắt giữa và tốt hơn kết quả SmartVidCrop đã công bố. Tuy vậy chỉ đạt 80,8% mức đồng thuận giữa người với người (cần 85%), và hai trên 100 clip di chuyển nhiều hơn đối chứng.

![Tám khung đại diện, có cả ca tốt và ca hỏng](sheet.jpg)

[Một người](one-person.mp4) · [Hai người](two-people.mp4) · [Bóng bầu dục](sport.mp4) · [Từng clip](clips_test.csv) · [Từng cảnh](shots_test.csv)

## Kết quả trên 100 clip chấm (601-700, tỷ lệ 1:3)

| Cách | IoU | So với người | Giữ trọn chủ thể | Vận tốc | Phương pháp hơn cách này (khoảng 95%) |
|---|---:|---:|---:|---:|---|
| Khung giữa | 0,426 | 63,2% | 45,4% | 0 | +0,119 (0,088 đến 0,150) |
| Bám vật nặng nhất, không làm mượt | 0,455 | 67,5% | 62,0% | 3,475 | +0,090 (0,053 đến 0,126) |
| SmartVidCrop đã công bố | 0,503 | 74,6% | 74,7% | 0,410 | +0,042 (0,010 đến 0,074) |
| **Phương pháp** | **0,545** | **80,8%** | **78,2%** | **0,147** | |
| Người với người | 0,674 | 100% | 88,5% | | |

Vận tốc là % bề rộng video mỗi khung hình. Bảng được chạy lại từ `cache/` và ra đúng từng số.

| Tiêu chí | Kết quả |
|---|---|
| 1. Thắng khung giữa | Đạt |
| 2. Ít nhất 85% mức người với người | **Không đạt**, 80,8% |
| 3. Không clip nào rung hơn đối chứng | **Không đạt**, hai clip: 610 (0,162 so với 0,080) và 662 (0,109 so với 0,057) |
| 4. Xem bằng mắt thấy êm | Đạt trên ba clip mẫu |

Ở clip 610 và 662, đối chứng gần như đứng yên, còn gia tốc của phương pháp vẫn thấp hơn. Đây là lia chậm, không phải rung, nhưng tiêu chí đã khóa tính là không đạt nên giữ nguyên.

## Những chỗ hỏng

Phương pháp kém khung giữa ở 35/145 cảnh, trong đó 11 cảnh kém trên 0,1. Đã xem tám clip tệ nhất:

- **Thứ đáng xem không phải người.** Clip 694 (con lắc sơn) và 638 (máy cắt đá): người xem chọn dụng cụ, máy bám theo người.
- **Hai chủ thể xa nhau.** Clip 602 và 694: khung nằm giữa hoặc chọn nhầm người.
- **Vật nằm ngoài danh mục nhận diện.** Clip 645 (cá ngoài biển) và 603 (cầu ong).

Trên clip hai người nói chuyện (xem 24 khung): một khuôn mặt thường bị cắt ở mép; có lúc máy bám sau gáy (khung 858); quanh khung 767 người nam bị cắt đôi; cuối clip khung cắt nằm trên hành lang trống. Phương pháp không biết ai đang nói.

## Nên làm gì tiếp

Dựng thành công cụ **đề xuất đường cắt rồi cho người sửa**: kéo khung ở vài mốc, máy nối mượt giữa các mốc. Khi có hai người, cho chọn người chính hoặc chia đôi màn hình. Không hứa tự động hoàn toàn.

## Thời gian

Đo 60 khung 1280×720 khi máy bận 100% CPU: nhận diện và tìm mặt 72 ms mỗi khung trên CPU, 32 ms trên RTX 5070 Ti; phần chuyển động và điểm nổi bật 4 ms. Tính ra khoảng 2,3 giây xử lý cho mỗi giây video 30 khung/giây trên CPU, chưa gồm ghi video. Chưa đo trọn lệnh khi máy rảnh.

## Nguồn

- Nhãn: [RetargetVid](https://github.com/bmezaris/RetargetVid), repo MIT, bản `43673dd`.
- Video chấm: [DHF1K](https://github.com/wenguanwang/DHF1K). README ghi dữ liệu và mã theo CC BY 4.0, nhưng nhiều clip gốc lấy từ web, nên chỉ chấm tại máy và không đưa vào repo.
- Clip mẫu: `one-person` cùng nguồn với `lifting-posture`, `sport` cùng nguồn với `team-tracking`, `two-people` là [Mixkit 315](https://mixkit.co/free-stock-video/two-business-people-walk-in-an-office-hall-315/) (Mixkit Stock Video Free License).
- Model: YOLO26n (AGPL-3.0) và YuNet, xem `cache/weights/yunet.LICENSE`.

## Chạy lại

```bash
../../.venv/Scripts/python.exe score.py --split test   # khoảng 30 giây, chỉ đọc cache
../../.venv/Scripts/python.exe render.py video.mp4 doc.mp4
```

Mục dưới đây được viết **trước lần chấm đầu tiên**.

## Cách chấm định trước

- **Dữ liệu.** RetargetVid: 6 người vẽ khung cắt cho 200 clip DHF1K. Phát triển trên 001-100 (tập train của DHF1K), chấm trên 601-700 (tập validation). Chia theo clip, không chia theo khung. Chỉ chỉnh tham số trên 001-100.
- **Tỷ lệ chấm là 1:3, không phải 9:16.** RetargetVid chỉ có nhãn 1:3 và 3:1. Cùng thuật toán, chỉ đổi bề rộng khung cắt. Không có nhãn người cho 9:16.
- **IoU** đúng như `retargetvid_eval.py`: cộng 1 pixel vào mỗi cạnh, lấy trung bình theo khung, rồi theo clip cho từng người, rồi trung bình 6 người.
- **Trần người với người:** trung bình IoU của 15 cặp người, cùng công thức.
- **Đối chứng:** (B1) khung giữa cố định. (B2) cùng bộ phát hiện, mỗi khung đặt tâm vào phát hiện nặng nhất, không làm mượt. Kết quả SmartVidCrop mà tác giả công bố cũng được tính lại cùng công thức trên 601-700.
- **Giữ trọn chủ thể:** hộp chủ thể lấy từ `yolo26m-seg` (lớn hơn bộ phát hiện của phương pháp) trên mỗi khung thứ 10, chỉ tính các hộp mà ít nhất 4/6 người giữ trọn. Một phương pháp giữ được khi khung cắt chứa trọn chiều ngang của hộp (sai số 1% bề rộng video).
- **Rung:** trị tuyệt đối vận tốc và gia tốc của tâm khung, theo % bề rộng video mỗi khung hình, chỉ trong cùng một cảnh. Mọi phương pháp dùng chung mốc cắt cảnh đã dò.

**Đạt** khi cả bốn điều sau đúng trên 601-700:

1. IoU trung bình trừ B1 có khoảng tin cậy bootstrap ghép cặp 95% (lấy lại mẫu theo clip, 10.000 lần, seed 0) nằm trên 0.
2. IoU trung bình đạt ít nhất 85% trần người với người.
3. Không clip nào có vận tốc trung bình hoặc gia tốc trung bình lớn hơn B2.
4. Xem video bằng mắt thấy khung đứng yên, lia êm.

**Đạt nếu thay đổi** khi (1), (3), (4) đúng nhưng (2) không đạt: công cụ có ích nhưng bắt buộc cho người sửa đường đi.
**Không đạt** khi (1) sai, hoặc (4) sai.

### Khóa trước khi chấm 601-700

Ghi lúc 10:25 ngày 22-12-2026, sau khi chỉnh trên 001-100 và trước lần đầu chạy `score.py --split test`. SHA-256 của `reframe.py`: `ef06d4875a71e840303ca477c1d9b08c2b17b5217081c2725490c89a2ee2912e`. Tham số nằm trong `reframe.Params`, tìm bằng `tune.py` (240 bộ ngẫu nhiên, rồi 30 vòng leo dốc, seed 0). Trên 001-100: IoU 0,597, khung giữa 0,475, người với người 0,681.

**Khóa lần hai, lúc 10:29 cùng ngày, vẫn trước lần chấm 601-700 đầu tiên.** Xem clip hai người nói chuyện (footage dùng lại được, không thuộc tập chấm) thấy khung đứng giữa hai người và cắt đôi cả hai khuôn mặt. Thêm một tham số `split_face`: phạt khung có mép cắt ngang khuôn mặt. Quét sáu giá trị trên 001-100 (0; 0,25; 0,5; 1; 2; 4) cho IoU 0,5967; 0,5965; 0,5970; 0,5971; 0,5966; 0,5933. Chọn giá trị lớn nhất còn cách mức tốt nhất không quá 0,002, tức 2. SHA-256 mới của `reframe.py`: `e1dbfc96d21bd8cc294acb0d2af0af4f60a269e350833099757b51efb00b2b2c`. Bản khóa đầu (`split_face = 0`) vẫn được chấm thành một dòng riêng, `first_freeze`.
