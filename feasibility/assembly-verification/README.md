# Kiểm tra quy trình lắp xe mô hình · Bước 2

**Bỏ phương án tự động xác nhận lắp đúng trong đợt này.** Trên bốn video, chỉ 10/34 mốc được xác nhận đúng trong ±5 giây. Trên 15 lượt khác, khi dùng dự đoán do nhóm tác giả công bố, cùng quy tắc cuối video xác nhận nhầm 6/8 ca còn lỗi. Nếu quay lại đề tài này, nên thử mục tiêu mới là tìm ảnh theo từng trạng thái để người xem duyệt.

[Ảnh đối chiếu](review.jpg) · [Mốc theo từng bước](steps.csv) · [Dự đoán trên 2.115 khung](detections.csv) · [Trạng thái](summary.json)

## Chạy checkpoint thật trên bốn video

Dùng YOLOv8m ASD của IndustReal, bản học cả ảnh thật lẫn mô phỏng. Đọc hết MP4 10 fps, lấy mỗi khung thứ năm, ảnh đầu vào model ở cỡ 640. Giữ dự đoán cao nhất có độ tin cậy từ 0,35. Một trạng thái được ghi nhận khi xuất hiện ở ít nhất 3 trong 5 lần lấy mẫu gần nhất, gồm lần hiện tại. Chỉ dùng bit của trạng thái để suy ra các bước đã thực hiện. Không áp thứ tự cứng vì có thể lắp trước hoặc sau một số cụm.

Đo lần đầu mỗi bước xuất hiện trong trạng thái ổn định so với lần đầu được gắn nhãn lắp đúng trong `PSR_labels_with_errors.csv`. Tính đúng khi lệch tối đa 5 giây. Không cộng lần tháo ra và lắp lại thành bước mới. Bảng dưới đây dùng các mốc lắp đúng từng xuất hiện, dù sau đó đã tháo. Bước bị gắn nhãn sai và chưa bao giờ được sửa mà model lại đánh dấu đúng được tính ở cột cuối.

| Ảnh theo clip | Mốc thật | Đúng giờ | Sớm | Trễ | Bỏ sót | Xác nhận thừa |
|---|---:|---:|---:|---:|---:|---:|
| [03_assy_0_1](03_assy_0_1.jpg) | 9 | 2 | 0 | 7 | 0 | 0 |
| [03_assy_1_3](03_assy_1_3.jpg) | 8 | 0 | 1 | 4 | 3 | 0 |
| [10_assy_0_1](10_assy_0_1.jpg) | 9 | 3 | 1 | 5 | 0 | 0 |
| [10_assy_3_2](10_assy_3_2.jpg) | 8 | 5 | 1 | 2 | 0 | 1 |
| **Tổng** | **34** | **10** | **3** | **18** | **3** | **1** |

Đã đọc trước nhãn của người 03 để hiểu dữ liệu và biết hai ví dụ mà tác giả đã công bố. Khóa cách lấy mẫu, ngưỡng, bỏ phiếu và sai số cho phép trước khi chấm. Hai video của người 10 đạt 8/17 mốc. Không đổi tham số theo kết quả. Lần chạy RTX 5070 Ti xử lý lần lượt 13,97 / 4,50 / 4,28 / 4,33 giây sau khi mở checkpoint, gồm giải mã và ghi CSV. Clip đầu gồm khởi động suy luận. Chưa đo CPU.

### Quan sát từ ảnh

- Ở 47,7 giây clip đầu, cụm lắp ráp nằm sát mép dưới ảnh. Đến 119 giây hệ thống mới ghi nhận khung sau. Có lúc camera di chuyển, ảnh bị nhòe.
- Ở 90 giây clip thứ hai, model đánh dấu khung trước đã lắp đúng. Theo nhãn, lúc 83 giây người dùng lắp sai và đến 229,8 giây mới sửa xong.
- Ở 167 giây clip thứ ba, mới thấy rõ một bánh trước. Hệ thống ghi nhận cả cụm trước sớm 24,3 giây.
- Ở 169 giây clip cuối, model xác nhận cả chốt phía sau bị lắp sai. Dòng thời gian cần giữ cả việc sửa lỗi, tháo linh kiện và những lúc khuất hình. Việc cộng dồn các bước đã thấy dễ dẫn đến kết luận sai.

## Kiểm tra chéo phán quyết cuối

Chỉ đề nghị đánh dấu hoàn tất khi trạng thái ổn định gần nhất trong 10 giây cuối có mã `11110111111` (lớp 13). Nếu không, chuyển cho người xem. Hai clip hoàn tất và hai clip cần xem lại trong lần chạy trực tiếp đều được phân loại đúng. Một ca cần xem lại vì thiếu dữ liệu cuối clip, không có bằng chứng model đã định vị được lỗi.

Để kiểm tra kết quả đó, dùng [15 bản ghi còn lại](replay.csv) thuộc nhóm lắp ráp của tập test, phát lại dự đoán từng khung do tác giả phát hành trong `ASD_results_IndustRealplusSynthetic_test.zip`. Giữ nhịp 2 Hz và quy tắc cũ. Không chạy lại model trên 15 video này. Đối chiếu trạng thái cuối suy từ nhãn lắp, tháo và sai với dòng cuối `PSR_labels_raw.csv` của 19 lượt, khớp 19/19. Quy tắc đạt do bản thử định nghĩa, không phải điểm chuẩn của bài báo.

| Nhãn cuối ở 15 lượt bổ sung | Đánh dấu hoàn tất | Chuyển xem lại |
|---|---:|---:|
| Đủ 9 bước đúng | 7 | 0 |
| Còn lỗi hoặc thiếu bước | **6** | 2 |

Đã mở [15 ảnh gốc tại thời điểm bỏ phiếu cuối](replay.jpg). Sáu trường hợp màu cam trông gần giống xe hoàn chỉnh. Trường hợp `19_assy_3_5` thấy rõ đầu trục xám ở bánh sau thay vì đai ốc hồng như các mẫu đạt. Với các chốt nhỏ bị khuất, dựa vào nhãn của tác giả để xác định lỗi. Chưa có phép thử quy trình khác hay dây chuyền thật.

## Tái lập

Từ thư mục gốc với môi trường VisionForge, lần lượt chạy các lệnh sau. Cần thêm `requests`. Dữ liệu gốc và checkpoint nằm trong `cache/` được Git bỏ qua, khoảng 620 MB cho bản thử này. Tải từng tệp qua HTTP Range, kiểm CRC của từng mục ZIP và kiểm SHA-256 checkpoint trước khi mở.

```powershell
$dir = "feasibility/assembly-verification"
.\.venv\Scripts\python.exe -B "$dir/fetch.py"
.\.venv\Scripts\python.exe -B "$dir/probe.py"
.\.venv\Scripts\python.exe -B "$dir/score.py"
.\.venv\Scripts\python.exe -B "$dir/review.py"
.\.venv\Scripts\python.exe -B "$dir/replay.py"
.\.venv\Scripts\python.exe -B "$dir/review_replay.py"
```

## Nguồn và điều kiện sử dụng

Tim J. Schoonbeek, Tim Houben, Hans Onvlee, Peter H. N. de With và Fons van der Sommen, [IndustReal, WACV 2024](https://timschoonbeek.github.io/industreal.html). [Bản 2 trên 4TU](https://doi.org/10.4121/b008dd74-020d-4ea4-a8ba-7bb60769d224.v2) công bố video, nhãn, dự đoán và trọng số theo [Apache 2.0](LICENSE-IndustReal.txt), đối chiếu [metadata DOI](https://api.datacite.org/dois/10.4121/b008dd74-020d-4ea4-a8ba-7bb60769d224) và [kho của tác giả](https://github.com/TimSchoonbeek/IndustReal). Ảnh minh họa được trích khung, thu nhỏ, ghép và ghi chú. Các CSV kết quả và quy tắc chấm do bản thử tạo.

[Quy ước trạng thái](https://github.com/TimSchoonbeek/IndustReal/blob/main/PSR/psr_utils.py) và [nguồn model ASD](https://github.com/TimSchoonbeek/IndustReal/blob/main/ASD/readme.md). Chạy bằng thư viện [Ultralytics](https://www.ultralytics.com/license) theo AGPL-3.0 của dự án, không đưa checkpoint vào Git. Chưa đánh giá riêng quyền sử dụng thương mại của trọng số dẫn xuất.
