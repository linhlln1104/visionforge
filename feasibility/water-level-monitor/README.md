# Đọc thước nước từ camera cố định · Bước 2

**Đạt nếu thu hẹp phạm vi.** Đề xuất demo đọc thước đã hiệu chuẩn, biểu đồ theo thời gian và ảnh để kiểm tra lại. Hoãn cảnh báo tự động và tốc độ nước dâng. Phép đo có thể sai 29 cm dù thuật toán vẫn nhận diện được vị trí thước.

[Clip tua nhanh 8 giây](timelapse.mp4) · [67 kết quả](scores.csv) · [Ảnh 1–35](review-1.jpg) · [Ảnh 36–67](review-2.jpg)

![Đường xanh bên trái đánh dấu dự đoán, đường vàng bên phải biểu thị số đo thủ công](preview.jpg)

## Đo trên 67 ảnh giữ riêng

| Nhóm | Đọc được | Sai số tuyệt đối trung bình | Trung vị sai số tuyệt đối | Sai số lớn nhất |
|---|---:|---:|---:|---:|
| Tất cả | 66/67 | 1,87 cm | 0,51 cm | 29,01 cm |
| Ban ngày | 41/41 | 1,86 cm | 0,58 cm | 29,01 cm |
| Ban đêm | 25/26 | 1,89 cm | 0,33 cm | 17,00 cm |
| Riêng chuỗi 10/6 thuộc nhóm ban ngày | 16/16 | 0,82 cm | 0,49 cm | 5,24 cm |

- Trong 66 ảnh có dự đoán, 48 ảnh sai tối đa 1 cm và 54 ảnh sai tối đa 2 cm. Nếu luôn đoán 154,9 cm (trung vị tập hiệu chuẩn), sai số trung bình trên cùng 66 ảnh là 4,61 cm.
- Thử đánh dấu từng ảnh đạt từ 160 cm trở lên cho 18 dương tính đúng, 38 âm tính đúng, 5 báo nhầm và 5 bỏ sót. Cả 5 lần báo nhầm xảy ra ban đêm. Đây là một ngưỡng thử, chưa đánh giá khả năng phát hiện một đợt nước dâng.
- Một lượt đọc JPEG và tính toán bằng CPU mất 3,54 giây cho 67 ảnh, chưa tính tải, dựng clip hoặc chấm điểm.

## Cách thử và những ảnh sai

Dùng 7 ảnh có nhãn và 1 ảnh tham chiếu trong khoảng 27/5–5/6/2023 để chỉnh vị trí thước, tỉ lệ 9,1 pixel/cm và ngưỡng. OpenCV khớp mẫu phần trên thước, đo độ tương phản của vạch bằng Sobel, rồi tìm điểm chuyển từ vạch rõ sang vùng nhòe. Từ chối ảnh khi điểm khớp dưới 0,65 hoặc điểm chuyển nằm ngoài khoảng đã chọn. Không dùng trọng số học máy.

Giữ nguyên các thông số khi chấm. Từ 6/6 trở đi, lấy ảnh có nhãn đầu tiên trong khung 0 giờ và 12 giờ của mỗi ngày nếu có. Bổ sung 16 ảnh liên tiếp từ 10 giờ đến trước 14 giờ ngày 10/6, loại trùng. Ảnh chấm cuối cùng ngày 4/7/2023. Dự đoán từng ảnh trước khi đối chiếu với cột M trong bảng của tác giả. Chỉ thử một camera, các ảnh liền nhau có tương quan.

Đã xem cả 67 ảnh đối chiếu. Trưa 19/6, mực nước 130,8 cm nằm ngoài vùng tìm kiếm tương ứng khoảng 146–178 cm. Phần thước phai màu lộ trên mặt nước khiến phép đo dừng ở 159,8 cm. Trưa 24/6 cũng có vết phai màu và sai 11,45 cm. Lúc 13 giờ 11 ngày 10/6, thuật toán bám vào bóng phản chiếu, đọc thấp hơn 5,24 cm. Lúc 0 giờ 11 ngày 15/6, ảnh tối có điểm khớp 0,646 nên bị từ chối.

Cần thử trên một tập mới nếu mở rộng vùng đo, xử lý phản chiếu hoặc đổi tiêu chí từ chối. Không dùng lại 67 ảnh trên làm bài chấm độc lập cho các sửa đổi đó.

## Chạy lại từ thư mục gốc

Dùng môi trường Python của dự án với `requests`, `numpy`, `opencv-python` và `imageio-ffmpeg`.

```powershell
.\.venv\Scripts\python.exe -B feasibility/water-level-monitor/evaluate.py
.\.venv\Scripts\python.exe -B feasibility/water-level-monitor/review.py
```

Lần đầu chỉ tải các đoạn cần thiết của ZIP bằng HTTP Range và kiểm tra CRC32 từng tệp. 75 ảnh JPEG chiếm khoảng 57 MB trong `cache/`, thư mục được Git bỏ qua. Bảng có 2.691 dòng nhãn, tên ảnh nằm ở cột B. Không dùng các cột kết quả mô phỏng I–L.

## Nguồn và giấy phép

Chenqi Fang và Kai Duan (2024), [Staff gauge images and in-situ water levels](https://doi.org/10.5281/zenodo.10812125), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) theo [metadata Zenodo](https://zenodo.org/api/records/10812125). Dữ liệu chụp hồ đô thị ở miền nam Trung Quốc theo giờ UTC+8. Nhãn do tác giả đọc thủ công từ ảnh. Bảng kết quả trích nhãn và thêm dự đoán. Ảnh minh họa được cắt, thu nhỏ và thêm vạch đối chiếu. Bản xem đêm được tăng sáng sau khi đo. Clip ghép 16 ảnh thật cách nhau khoảng 15 phút, phát 2 ảnh/giây và thêm biểu đồ. [OpenCV 5.1.0 dùng Apache 2.0](https://opencv.org/license/).
