# Chụp và nắn thẳng tài liệu · Bản thử bước 2

**Đạt nếu thay đổi phạm vi.** Đề xuất tự chọn một trang A4 đặt dọc trên nền đơn giản, đủ bốn mép, cho phép yêu cầu quay lại video khi không có khung đủ nét. Phần thử nghiệm trả được **15/30 ảnh** trên năm nền mới. Cả 15 ảnh được chấp nhận đều đạt hình học, 15 clip còn lại không có ảnh đầu ra. Chưa hỗ trợ giấy đặt ngang, vật che hoặc chứng nhận chữ đủ rõ để đọc tự động.

## Chấm chéo trên năm nền thật

| Nền | Trang đạt / clip | Ảnh xuất sai hình học | Yêu cầu quay lại | Khung đạt / tổng số |
|---|---:|---:|---:|---:|
| 01 | 6/6 | 0 | 0 | 771/1.225 |
| 02 | 6/6 | 0 | 0 | 1.104/1.216 |
| 03 | 3/6 | 0 | 3 | 1.024/1.144 |
| 04 | 0/6 | 0 | 6 | 0/826 |
| 05 | 0/6 | 0 | 6 | 0/497 |
| **Tổng** | **15/30** | **0** | **15** | **2.899/4.908** |

Trên 15 ảnh xuất ra, IoU trung bình 0,98939, độ lệch góc trung bình 2,40 px và sai số lớn nhất 6,48 px. Giải mã và chọn khung cho 30 clip mất 82,63 giây trên CPU với OpenCV dùng hai luồng. [Bảng theo từng clip](clips.csv) ghi thêm ba clip mẫu ở các dòng đầu.

Đã xem ảnh đại diện cả 30 clip. Hai nền đầu có thể nắn đủ trang, dù có clip chỉ khớp hình học 48/223 khung. Nền 03 có ba tài liệu nhận đúng đường viền nhưng điểm nét cao nhất của từng clip chỉ từ 3,32 đến 3,89, dưới ngưỡng 3,90. Nền 04 xoay trang sang ngang, nền 05 có dây và bút che giấy. Cả hai nhóm cuối đều không tìm được tứ giác hợp lệ. Các nhãn chỉ đánh dấu vị trí trang nên chưa thể kết luận cả 15 lần từ chối đều cần thiết. Nếu cải thiện các ca này, cần giữ riêng tài liệu mã khác để chấm lại.

Hình dưới theo dõi cùng một lá thư trên năm nền. Hai ảnh đầu là đầu ra thật, hàng thứ ba chỉ minh họa khung chưa qua ngưỡng nét. Hai ghi chú cuối về góc xoay và che khuất do người xem thêm.

![Lá thư 004 trên năm nền, hai ảnh đạt và ba lần từ chối](test.jpg)

## Ba clip mẫu thật

| Dùng cho | Tài liệu | Khung đạt hình học | Khung chọn | IoU | Sai số góc lớn nhất |
|---|---|---:|---:|---:|---:|
| Chỉnh thuật toán | datasheet001 | 206/214 | 18 | 0,98914 | 3,40 px |
| Giữ riêng | letter001 | 173/176 | 10 | 0,99274 | 2,70 px |
| Giữ riêng | magazine001 | 192/198 | 133 | 0,99319 | 2,10 px |

Hai clip giữ riêng có **365/374** khung đạt hình học. Trong chín khung còn lại, năm lần không tìm được trang và bốn lần sai hình học. Cả hai khung cuối cùng được chọn đều đạt. Đường xanh chỉ nhãn chuẩn, đường cam là tứ giác do OpenCV tìm được. Ảnh nắn bên phải giữ dòng cuối, số dọc mép phải của lá thư và chữ ký ở góc dưới của tạp chí. Chữ nhỏ của tạp chí vẫn khó đọc ở kích thước 420 × 594.

![Hai khung được chọn trên các clip giữ riêng](sample.jpg)

[Hai khung sai đã loại khỏi lựa chọn](miss.jpg) cho thấy góc trên trái của lá thư bị kéo ra nền ở khung 24, lệch 83,90 px. Khung 79 của tạp chí chỉ giữ 97,831% diện tích, dù IoU 0,9645. Đây là lý do cần kiểm tra thêm sai số từng góc và độ bao phủ.

## Cách chấm

- Dùng duy nhất `background00/datasheet001` để thử cách bám góc và ngưỡng độ nét. Khóa các ngưỡng trước khi chấm `letter001` và `magazine001` cùng nền. Chấm chéo với cả sáu tài liệu mã `004` ở các nền `01` đến `05` trong gói test. Một tài liệu xuất hiện trên năm nền nên 30 clip này có sáu nội dung riêng.
- OpenCV tìm tứ giác theo biên Canny hoặc phân ngưỡng Otsu, yêu cầu viền trong sáng hơn vùng ngoài, tinh chỉnh góc ở độ phân giải gốc và nắn về tỷ lệ A4 dọc. Kiểm tra độ ổn định với hai khung kế cận. Trong số khung qua ngưỡng chi tiết, độ nét và cháy sáng, chọn khung có tích của độ nét và căn bậc hai tỷ lệ diện tích trang cao nhất. Độ nét đo bằng tỷ số phương sai Laplacian trước và sau khi làm mờ. Bản thử dùng phát hiện độc lập từng khung và so góc liên tiếp, chưa dùng Lucas–Kanade.
- Nhãn bốn góc chỉ dùng để chấm và vẽ minh họa. Một khung đạt hình học khi IoU ≥ 0,95, giữ ≥ 98% diện tích trang thật và từng góc lệch ≤ 20 pixel trong ảnh 1920 × 1080. Đây là tiêu chí đề xuất cho bản thử. `pass` và `fail` là điểm đối chiếu sau khi chọn, `retake` nghĩa là thuật toán không chọn được ảnh. Khung hiển thị cho `retake` chỉ để xem lý do.
- IoU trung bình theo khung trong CSV chỉ tính khi có dự đoán và có nhãn trang. Cột `ok_frames` đếm số khung đạt trên cả clip, gồm cả trường hợp thuật toán bỏ qua trong mẫu số. Mốc khung bắt đầu từ 1 theo XML. IoU và sai số góc không cho biết chất lượng đọc. Cần mở ảnh để kiểm tra phần chữ sát mép, độ rõ của chữ nhỏ và vùng lóa.

## Ca mô phỏng riêng

Trên cả hai clip sạch, thuật toán chọn được trang đạt hình học. Sau đó dùng [rejection_check.py](rejection_check.py) tạo ba phiên bản hỏng cho mỗi clip. Lần lượt cắt mất ít nhất 1/4 bề ngang trang ở giữa chiều cao, làm mờ ngang 31 pixel hoặc đặt đốm bão hòa trắng che phần chữ phía trên. Nhãn thật giúp đặt vùng hỏng, thuật toán nhận riêng ảnh đã biến đổi. **Từ chối 6/6** trường hợp trong [bảng kết quả](rejection.csv). Đây là sáu biến thể từ hai đoạn gốc, chưa đo mức từ chối đúng trên video hỏng thực địa.

![Ảnh ví dụ ở giữa từng clip hỏng mô phỏng](rejection.jpg)

## Chạy lại

Dùng môi trường Python đã cài các phụ thuộc VisionForge. Từ thư mục gốc chạy hai lệnh dưới đây để tải gói mẫu 21 MB, chấm ba clip và kiểm tra các tình huống mô phỏng.

```powershell
python feasibility/document-capture/probe.py
python feasibility/document-capture/rejection_check.py
```

Để chấm thêm 30 clip trên năm nền, chạy lệnh sau. Gói test gốc tải thêm khoảng 1,52 GB.

```powershell
python feasibility/document-capture/probe.py --test
```

[probe.py](probe.py) kiểm tra mã MD5 trùng với danh mục Zenodo trước khi trích xuất tệp AVI và XML. Có thể đặt sẵn `sampleDataset.tar.gz` và `testDataset.tar.gz` trong `cache/`. Các bảng đo theo khung và clip nằm trong `cache/sample_*.csv` hoặc `cache/full_*.csv`, ảnh xem lại trong `cache/review/`. Thời gian trong CSV đo giải mã và chọn ảnh trên CPU, loại trừ tải dữ liệu, đánh giá nhãn và tạo ảnh đối chiếu.

## Nguồn và giấy phép

[SmartDoc 2015 Challenge 1](https://smartdoc.univ-lr.fr/smartdoc-2015-challenge-1/smartdoc-2015-challenge-1-dataset/) · [Gói gốc và nhãn trên Zenodo](https://zenodo.org/records/1230218) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ảnh minh họa được trích, thu nhỏ, đánh dấu góc, nắn trang hoặc mô phỏng hư hỏng như ghi trên từng hình. Trang cuộc thi mô tả bốn nền, trong khi gói test thực tế có cả `background05`, phù hợp với [mô tả cập nhật của tác giả](https://github.com/jchazalon/smartdoc15-ch1-dataset).

Jean-Christophe Burie, Joseph Chazalon, Mickaël Coustaty, Sébastien Eskenazi, Muhammad Muzzamil Luqman, Maroua Mehri, Nibal Nayef, Jean-Marc Ogier, Sophea Prum và Marçal Rusinol. *ICDAR2015 Competition on Smartphone Document Capture and OCR (SmartDoc)*. ICDAR, 2015.

Mã thử tự viết dùng [OpenCV 5.1.0, Apache 2.0](https://opencv.org/license/), [gói opencv-python, MIT](https://github.com/opencv/opencv-python/blob/4.x/LICENSE.txt) và [NumPy 2.5.4, BSD 3 điều khoản](https://numpy.org/doc/stable/license.html). Không có trọng số học sâu hay mã mẫu SmartDoc được đóng gói.
