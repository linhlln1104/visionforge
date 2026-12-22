# Nhìn thấy nhôm đang giãn ở đâu · Thử khả thi

**Đạt nếu thay đổi phạm vi.** Đề xuất hiển thị độ giãn tương đối 2D trong phần giữa mẫu có hoa văn, kèm số ô còn bám được và các đoạn phải ẩn số. Trên phép kéo giữ riêng, có kết quả ở 460 trong 518 ảnh sau mốc đầu. Chưa có chuẩn độc lập xác nhận độ chính xác trên nhôm thật. Chưa ghép đường lực, chưa cho chọn hai điểm tùy ý hoặc dự đoán vị trí đứt.

[Xem video kiểm tra](review.mp4) · [Ảnh mất bám](1e-1mac02-0513.jpg) · [Ảnh gốc quanh lúc tách](transition.jpg) · [Bảng kiểm tra](checks.csv)

![Bản đồ tại ảnh 460, trên vùng giữa mẫu nhôm](1e-1mac02-0460.jpg)

Hai vạch xanh đánh dấu các đầu khoảng đo. Các chấm màu nằm trên vùng đang bám, bảng dưới đưa các ô về vị trí ban đầu để dễ đối chiếu. Màu xám đánh dấu ô bị loại. Thang màu từ 0 đến 24% được chặn ở hai đầu, số liệu tính trước khi tô. Đồ thị dưới cùng cho thấy trung vị độ giãn của các đoạn đo theo chỉ số ảnh. Video lấy cách 5 ảnh tới ảnh 510 rồi giữ mỗi ảnh cuối 6 khung ở tốc độ phát 16 fps. Thời gian phát đã thay đổi.

## Mức độ quan sát được

Dùng 01 để xây quy tắc và chốt [pilot.py](pilot.py) trước khi mở 02. Đây là hai lần thử cùng loại mẫu, cùng phòng thí nghiệm. Ảnh số 0 luôn làm mốc, mỗi ảnh tiếp theo tạo 207 phép đo cục bộ có thể chấp nhận hoặc loại. Ô được chấp nhận chỉ cho biết hai cách bám nhất trí và kiểm tra hình học đạt.

| Phép kéo | Ảnh có số / ảnh sau mốc | Ẩn số | Ô giữ / tổng | Ô loại | Chênh trung bình giữa hai cách bám | CPU |
|---|---:|---:|---:|---:|---:|---:|
| [01 · phát triển](1e-1mac01.csv) | 122 / 125 | 3 | 25.281 / 25.875 | 2,30% | 0,0142 điểm % | 3,96 s |
| [02 · giữ riêng](1e-1mac02.csv) | 460 / 518 | 58 | 101.941 / 107.226 | 4,93% | 0,0347 điểm % | 11,89 s |

Thời gian tính cả giải mã, xử lý, kiểm tra mô phỏng và ghi bảng, không gồm tải dữ liệu hay dựng video. Dùng OpenCV 5.1.0 với hai luồng. Chênh lệch giữa hai cách bám tính trên những ảnh có kết quả chung. Cả hai cùng có thể bám nhầm.

### Xem bằng mắt

- [Ảnh 120 của 01](1e-1mac01-0120.jpg) còn 199 ô. [Ảnh 260 của 02](1e-1mac02-0260.jpg) còn đủ 207 ô, độ giãn vùng giữa 6,11%. [Ảnh 460](1e-1mac02-0460.jpg) còn 178 ô, độ giãn 17,08%. Hai vạch vẫn trên vật liệu. Không thể xác nhận từng giá trị màu bằng mắt.
- Từ ảnh 461 của 02 đến hết, không xuất số chung. [Ảnh 513](1e-1mac02-0513.jpg) còn 90 ô, khoảng trống xám lớn ngay vùng cần quan sát. Đây là giới hạn quan trọng khi muốn xem phần cuối phép kéo.
- [Ba ảnh 514–516 của 02](transition.jpg) cho thấy một vệt chéo tối trên ảnh mờ 515. Quy tắc khe tối vẫn báo 0 tại đây, dù chỉ còn 1 ô đủ tin cậy. Đến [ảnh 516](1e-1mac02-0516.jpg), hai phần đã tách rõ và không ô nào còn dùng được. Mốc mất bám không thay thế thời điểm đứt.

## Kiểm tra dịch chuyển có giá trị biết trước

Tạo ba phép thử trên ảnh đầu của mỗi chuỗi. Tất cả giữ 207/207 ô. Độ trôi là trung vị khoảng cách giữa tọa độ ước lượng và tọa độ đã biết. Sai số ô là trung bình trị tuyệt đối theo điểm phần trăm.

| Thử trên 02 | Kỳ vọng | Số đo chung | Sai số ô | Độ trôi |
|---|---:|---:|---:|---:|
| Giữ nguyên ảnh | 0% | 0,00032% | 0,0124 | 0,0086 px |
| Tịnh tiến 4 px ngang và 3 px dọc | 0% | 0,00032% | 0,0124 | 0,0086 px |
| Kéo dọc 1% quanh tâm | 1% | 1,01142% | 0,1037 | 0,0410 px |

Các kiểm tra này chỉ dùng một bước ảnh. Không có mốc nền được xác nhận đứng yên suốt phép kéo thật để chấm độ trôi tích lũy.

## Cách đo và điều kiện dừng

1. Chuẩn hóa trục kéo theo chiều dọc, đặt lưới 25 × 9 trên phần thẳng giữa mẫu. Mỗi điểm được bám bằng [Lucas–Kanade](https://docs.opencv.org/4.13.0/d4/dee/tutorial_optical_flow.html) qua các ảnh kế tiếp, đồng thời tìm lại mảng 25 × 25 px của ảnh đầu bằng tương quan chuẩn hóa.
2. Loại điểm nếu sai lệch xuôi ngược vượt 0,75 px, tương quan dưới 0,55 hoặc đỉnh ở mép vùng tìm. Điểm mất bám ở một phương pháp không được phục hồi. Mỗi lần đo cần hai vị trí lệch nhau tối đa 2 px.
3. Tính 100 × (L/L₀ − 1) theo khoảng cách Euclid giữa hai đầu, do đó dịch chuyển cứng không làm tăng chiều dài lý tưởng. Mỗi ô dùng ba điểm liên tiếp dọc trục, chỉ giữ kết quả nằm giữa −5% và 35%. Số chung lấy trung vị các đoạn dài nối hai đầu lưới, cần ít nhất 5/9 đoạn, tối thiểu 80% ô hợp lệ và không thấy khe tối rộng. Trong CSV chỉ dùng `gauge_percent` làm kết quả chung. Hai cột riêng có thể vẫn có số trong lúc kết quả chung bị ẩn.

## Vì sao chưa ghép đường lực

Tệp `timeSeries.zip` có 125 dòng cho 126 PNG của 01, 517 dòng cho 519 PNG của 02. Dòng đo đầu mang chỉ số 1, ảnh đầu mang chỉ số 0. Chưa có bằng chứng để xác định ảnh thừa ở đầu hay cuối. Tên cột ghi lực bằng kN, trị số đỉnh lần lượt 4.434,509 và 4.478,149 trong khi bảng thí nghiệm ghi máy 10 kN. Cần xác minh đơn vị trước khi gắn nhãn trục lực. Bảng kiểm tra chỉ lưu chỉ số dòng đỉnh trong tệp gốc.

Biến dạng trong tệp được tính bằng tương quan ảnh tại phần tử giữa. Chưa xác minh được chiều dài chuẩn, định nghĩa và đồng bộ với lưới hiện tại. Không dùng dịch chuyển đầu máy thay cho độ giãn khoảng đo và không báo sai số so với chuỗi đó.

## Tái lập và nguồn

Từ thư mục gốc, trong môi trường dự án có `requests`, `numpy`, `opencv-python` và `imageio-ffmpeg`, chạy lần lượt các lệnh sau.

```bash
python feasibility/strain-map/fetch.py
python feasibility/strain-map/pilot.py 01
python feasibility/strain-map/pilot.py 02
python feasibility/strain-map/audit.py
python feasibility/strain-map/render.py
```

Khoảng 299 MB dữ liệu nguồn và các mảng trung gian nằm trong `outputs/pilot-53/strain-map/`. Tệp tải được đối chiếu mã MD5 do Zenodo công bố. Lần chạy lại sẽ ghi đè CSV và hình minh họa. Mã SHA-256 của quy tắc đã khóa trên máy thử là `73a5e26bac859e9ed08d383e9a3569fae14f4df482269a13bae39c0798eb370f`.

Baptiste Reyne và Pierre-Yves Manach, 2018, [AA5086 tensile tests with Portevin-Le Chatelier effect](https://zenodo.org/records/1312836), [siêu dữ liệu giấy phép](https://zenodo.org/api/records/1312836), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Sử dụng ảnh từ `1e-1mac01.zip`, `1e-1mac02.zip`, bảng `experiments-summary.ods` và `timeSeries.zip`. VisionForge xoay, thu nhỏ, cắt vùng, thêm lưới, chú thích và dựng video. [OpenCV từ 4.5.0](https://opencv.org/license/) theo Apache 2.0. Không tải model hoặc trọng số, không dùng video minh họa làm đầu vào.
