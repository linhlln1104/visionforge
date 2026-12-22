# Đo và phóng đại dao động nhỏ

**Bước 2 · Đạt nếu thay đổi phạm vi.** Với camera cố định, người dùng chọn một chi tiết sáng
trên nền tối dao động ngang, gần tuần hoàn. Đầu ra là tần số, biên độ theo pixel và hai ô
đối chiếu chuyển động. Chưa đủ căn cứ để đo theo mm, vẽ bản đồ rung nhiều vùng hay chẩn đoán máy.

[Xem video 15 giây](clock-comparison.mp4) · [So sánh hai pha](phases.jpg) ·
[30 hình kiểm tra con lắc](visual-check.jpg) · [Số liệu](measurements.json)

![Dao động của dây trên và con lắc dưới trong cùng một đồng hồ](preview.jpg)

## Kiểm tra trên đồng hồ thật

Dùng 6 giây đầu để chọn vùng và phương pháp. Khóa cấu hình trước khi chấm
300 khung hình ở giây 6–21. Đây là hai đoạn của **cùng một lần quay**.
Trong vùng 11 × 8 pixel phía trên, tính trọng tâm phần sáng của sợi kim loại, loại xu thế tuyến
tính rồi tìm đỉnh phổ [Lomb–Scargle](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lombscargle.html)
từ 0,4 tới 8 Hz. Phải dùng thời gian trình chiếu từng khung hình vì WebM báo 29 fps nhưng
khoảng cách thực giữa các khung dao động từ 34 đến 69 ms.

| Khoảng chấm | Tần số dây | Biên độ đỉnh | Tần số tham chiếu |
|---|---:|---:|---:|
| 6–11 s | 1,002 Hz | 0,414 px | 1,002 Hz |
| 11–16 s | 1,001 Hz | 0,453 px | 1,002 Hz |
| 16–21 s | 1,002 Hz | 0,412 px | 1,002 Hz |
| 6–21 s | **1,001 Hz** | **0,426 px** | **1,002 Hz** |

Tham chiếu đến từ thời điểm con lắc lớn phía dưới đi qua vạch từ trái sang phải
(15 lần, 14 chu kỳ). Tần số chênh khoảng 0,001 Hz. Hai phép đo dùng chung đồng hồ thời gian
của video, chưa được đối chiếu với cảm biến. Bước quét phổ 0,001 Hz chỉ là độ mịn của phép tìm kiếm.
Phép thử trên đầu vít đứng yên không trả tần số.

Đã mở ảnh trích từ MP4 để kiểm tra. Trong 30 khung cách nhau nửa giây, con lắc đổi bên đều
so với vạch. Ở hai pha đối nhau, vệt sáng trong ô phải dịch xa mốc giữa hơn ô trái.
Hai ô có cùng độ tương phản và độ phóng ảnh 30×. Ô phải dịch cả vùng theo thành phần
hình sin đã khớp, khuếch đại danh định 6×. Đo lại quỹ đạo trên 300 khung H.264 được **5,90×**.
Mép được bù nền nên đây là hình minh họa. Vệt sáng hơi mờ khi phóng từ 11 × 8 pixel.

## Thử mô phỏng độc lập

Tạo trực tiếp các chuỗi ảnh vệt sáng có nhiễu, 30 fps, mỗi chuỗi 10 giây. Giữ nguyên hai
ngưỡng loại mẫu, độ lệch chuẩn dưới 0,04 px hoặc công suất đỉnh chuẩn hóa dưới 0,30.

| Tín hiệu đã dựng | Kết quả |
|---|---|
| 2,37 Hz, 0,15 px | Đúng 2,37 Hz, đo 0,150 px |
| 6,23 Hz, 0,45 px | Đúng 6,23 Hz, đo 0,449 px |
| 4,04 Hz, 0,05 px | Bỏ sót vì biên độ quá nhỏ |
| Đứng yên | Không báo |
| 24 Hz, 0,35 px | Báo nhầm 6 Hz do lấy mẫu 30 fps |

**Đề xuất khi duyệt** là chỉ dùng nguồn có nhịp quay đủ cao cho dải rung quan tâm.
Chưa kiểm tra trên máy công nghiệp, camera rung hoặc nhiều tần số đồng thời.

## Nguồn và cách chạy

- [Mechanical movement of pendulum clock](https://commons.wikimedia.org/wiki/File:Mechanical_movement_of_pendulum_clock.webm)
  của Darklanlan, [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
  Giữ nguyên [bản chuyển mã VP9 480p](https://upload.wikimedia.org/wikipedia/commons/transcoded/6/6b/Mechanical_movement_of_pendulum_clock.webm/Mechanical_movement_of_pendulum_clock.webm.480p.vp9.webm)
  thành `clock-480.webm`. Video kết quả bỏ tiếng, ghép các vùng đo và biểu đồ, phát ở 20 fps.
- Thuật toán cổ điển, không có trọng số cần tải. Dùng [OpenCV](https://github.com/opencv/opencv/blob/5.x/LICENSE)
  (Apache 2.0), [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) và
  [SciPy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) (BSD 3 điều khoản).

Từ thư mục gốc sau khi cài VisionForge ở chế độ editable, chạy
`python feasibility/motion-magnification/probe.py`. Bản thử dùng CPU, kiểm tra SHA-256 của clip
và tạo lại các tệp kết quả trong chính thư mục này.
