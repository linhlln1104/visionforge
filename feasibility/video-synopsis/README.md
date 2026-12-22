# Video Synopsis · Thử khả thi

**Đạt nếu thu hẹp phạm vi.** Có thể trình diễn các lượt xe đi qua một nút giao nhìn từ camera cố định. Cần giữ cảnh báo ghép nhiều thời điểm, dẫn về khung gốc và chuyển sang xem bản gốc nếu bản ghép dài hơn. Hai chức năng sau là đề xuất cho bước 3. Bản thử cố ý xuất cả ca thất bại để kiểm tra.

[Xem bản mẫu](sample.mp4) · [Xem ca thất bại](holdout.mp4) · [Ảnh mẫu](sample.jpg) · [Ảnh các hành trình lỗi](holdout_review.jpg)

| Thước đo | Mẫu kho, 17–57 giây | Đối chiếu, 0–17 giây |
|---|---:|---:|
| Độ dài gốc → ghép | 40 → 26,20 giây | 17 → 29,73 giây |
| Thay đổi | Ngắn hơn 34,5% | Dài hơn 74,9% |
| Lượt xe đếm tay | 15 | 7 |
| Hành trình xuất / loại dở | 15 / 3 | 5 / 9 |
| Khung ghép từ ≥2 thời điểm / tổng | 645 / 786 | 282 / 892 |
| Pixel đè nhau giữa các mặt nạ | 0 | 0 |
| Lượt có ít nhất một khung trống giữa chừng | 12 / 15 | 5 / 5 |
| Thời gian xử lý trên RTX 5070 Ti | 65,85 giây | 48,44 giây |

Thời gian gồm giải mã, suy luận, xếp lịch, ghi H.264, ảnh và CSV. Máy chạy nhiều tác vụ đồng thời. Khởi tạo một lần khoảng 8,2 giây và tải tệp ngoài phép đo. Chưa đo CPU.

## Những gì nhìn thấy

- [Mẫu](sample_review.jpg) giữ 15 hướng đi khớp [đối chiếu cũ](../../projects/turning-counts/README.md#measured-on-the-sample-video). Cổng và cấu hình theo dõi đã được chọn trên chính đoạn này từ dự án trước. Có 136 khoảng trống tính theo khung trên từng xe. Ở [giây 4,23 của bản ghép](sample.jpg), xe #22 mất một phần đầu, xe #3 chỉ còn một mảnh vì bị che trong ảnh nguồn. Chỉ số không chồng mặt nạ đo ở khâu ghép, không phản ánh chất lượng tách vật thể hoặc vị trí chữ.
- Đã xem [nửa đầu](reference_01.jpg) và [nửa sau](reference_02.jpg) đoạn 17 giây đầu, ghi [7 lượt tham chiếu](reference.csv) trước khi chạy model. Cùng góc máy, khác đoạn thời gian. README cũ đã mô tả rủi ro nối nhầm trên đoạn này. Bản thử không thay ngưỡng, cũng không đọc nhãn hoặc kết quả cũ để chạy.
- [Ảnh kiểm tra](holdout_review.jpg) cho thấy #1 và #9 có đúng xe và hướng suốt các mốc quan sát. #5 bám rơ-moóc của xe tải nhẹ, đúng hướng đoàn xe nhưng thiếu đầu kéo ở nhiều khung. #0 nối van trắng sang xe tối màu, #4 nối xe tối màu sang xe trắng. Xe xanh và xe xám vỡ thành các đoạn bị loại. Như vậy 2/7 lượt giữ được thân xe và hướng nhất quán qua các mốc, thêm 1/7 nếu chấp nhận rơ-moóc đại diện đoàn xe.
- Đã giải mã lại đủ hai video, xem 12 khung cách đều mỗi bản và 5 ảnh cắt cho mỗi hành trình. Đây là kiểm tra theo mẫu. Chưa chấm từng khung hoặc kiểm tra camera khác.

## Chạy lại

Từ thư mục gốc, dùng môi trường đã cài dự án.

```powershell
.\.venv\Scripts\python.exe -B feasibility/video-synopsis/probe.py
```

Bản thử dùng YOLO26n-seg ở 960 px, ByteTrack và cấu hình nối ID sẵn có của [turning-counts](../../projects/turning-counts/config.yaml). Nền là trung vị 30 ảnh. Chỉ ghép hành trình đủ hai cổng, ưu tiên hành trình dài, đặt vào thời điểm sớm nhất sao cho hình chữ nhật bao mặt nạ cách nhau ít nhất 6 px. Giữ tốc độ gốc, giữ lỗ hổng do mất dấu và ghi thời gian theo từng clip đầu vào. Các cột replay_start, replay_end của [mẫu](sample.csv) và [đối chiếu](holdout.csv) đếm khung từ 0 ở 30 fps. [Số liệu mẫu](sample.json) · [Số liệu đối chiếu](holdout.json).

## Nguồn đã kiểm tra

- [Gau-Bischofsheim – Eine Minute an der L 415](https://commons.wikimedia.org/wiki/File:Gau-Bischofsheim_-_Eine_Minute_an_der_L_415.webm) của ManuelB701, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Dùng bản 720p có trong kho và 510 khung đầu của WebM gốc, hạ xuống 720p. Đầu ra bỏ tiếng, ghép lại thời gian và thêm nhãn. Lần chạy đầu tải bản gốc 16,43 MiB vào cache cục bộ và kiểm SHA-256.
- [Ultralytics YOLO26n-seg](https://docs.ultralytics.com/tasks/segment/) huấn luyện trên COCO, [AGPL-3.0 hoặc Enterprise](https://www.ultralytics.com/license). Dùng tệp có sẵn, không phát hành kèm trọng số. [Ghi chú của kho về COCO](../../projects/turning-counts/README.md#licence-notes).
- [Roboflow trackers](https://github.com/roboflow/trackers) theo Apache-2.0. Phiên bản thử là trackers 2.7.1, ultralytics 8.4.231 và supervision 0.33.2.
