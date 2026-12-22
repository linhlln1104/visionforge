# Dự báo điện mặt trời từ ảnh mây · Thử khả thi

**Kết luận — Bỏ dự báo trước 5 phút ở phạm vi hiện tại.** Trên 1.795 mốc giữ riêng, thêm ảnh làm sai số tuyệt đối trung bình tăng 0,0060 kW so với hồi quy dùng lịch sử. Cả ba phương pháp đều không phát cảnh báo nào trước 32 đợt giảm công suất. Quy mô năm ngày chấm hợp lệ chưa đủ để suy rộng sang địa điểm, mùa hay mô hình khác.

**Đạt nếu đổi sang xem lại sự kiện.** Lấy từng đợt từ công tơ rồi ghép ảnh trời ở hai đầu khoảng 5 phút. Cả 32 đợt trong phạm vi chấm đều có đủ cặp ảnh tại thời điểm mức giảm lớn nhất. [Bảng sự kiện](drops.csv) và [32 cặp ảnh](drops.jpg) cho phép đối chiếu bằng mắt. Các sự kiện được chọn từ chính số đo, nên 32/32 là độ phủ ảnh, không phải độ chính xác phát hiện hoặc bằng chứng mây gây sụt công suất.

## Kết quả

| Mô hình | MAE (kW) | RMSE (kW) | Đợt báo đúng | Báo nhầm | Bỏ sót |
|---|---:|---:|---:|---:|---:|
| Giữ nguyên công suất tại t | 1,1094 | 2,0212 | 0 | 0 | 32 |
| Ridge với lịch sử và giờ trong ngày | **1,1062** | **1,9821** | 0 | 0 | 32 |
| Ridge thêm đặc trưng ảnh và chuyển động | 1,1122 | 1,9854 | 0 | 0 | 32 |

- Chốt trước khi chấm mức giảm từ **3 kW** giữa phút t và t+5, xấp xỉ 10% công suất danh định. Có 96 mốc đạt điều kiện. Các mốc khởi đầu liên tiếp cách nhau đúng một phút tạo thành một đợt. Ghép dự báo và thực tế một đối một nếu hai đợt có mốc khởi đầu chồng nhau.
- Mức giảm lớn nhất từng dự báo là 2,056 kW khi có ảnh và 2,100 kW khi chỉ dùng lịch sử. Cả hai đều dưới mức báo. Sai số trung bình nhỏ trên ngày ổn định có thể che khuất sai số ở các lần công suất đổi nhanh.
- Các cửa sổ 5 phút chồng nhau. Không coi 1.795 mốc là 1.795 lần thử độc lập. Trong 5 ngày chấm, phương án có ảnh chỉ thắng cả hai mốc so sánh về MAE ngày 29/12.

| Ngày 2017 | Mốc | Đợt giảm | MAE giữ nguyên | MAE lịch sử | MAE thêm ảnh |
|---|---:|---:|---:|---:|---:|
| 25/12 | 257 | 5 | 1,4381 | 1,4554 | 1,4817 |
| 26/12 | 416 | 2 | 0,3580 | 0,3706 | 0,3652 |
| 27/12 | 383 | 11 | 1,7370 | 1,7333 | 1,7358 |
| 28/12 | 382 | 8 | 0,8547 | 0,8446 | 0,8676 |
| 29/12 | 357 | 6 | 1,3475 | 1,3193 | 1,3094 |

[Xem toàn bộ dự báo](predictions.csv) · [Số đo từng ngày và thông tin về mẫu](summary.json)

## Xem bằng mắt

![Ảnh trước lúc dự báo, ảnh để kiểm tra sau 5 phút, dự báo và công suất thực tế](review.jpg)

- Lúc 12:15 ngày 28/12, trời sáng và đường công suất gần như ngang. Dự báo có ảnh và số đo cùng làm tròn thành 20,09 kW. Giữ nguyên cũng đạt 20,08 kW.
- Lúc 12:48 ngày 25/12, mây sáng phủ gần mặt trời. Công suất từ 18,07 xuống 6,60 kW sau 5 phút, trong khi mô hình có ảnh dự báo 17,61 kW.
- Lúc 15:15 ngày 26/12, [cả hai ảnh](drops.jpg) trông khá quang nhưng công suất vẫn giảm 3,80 kW. Cần kiểm tra số liệu vận hành khác để biết nguyên nhân.
- Lúc 12:54 ngày 27/12, công suất tăng từ 6,94 lên 22,90 kW, mô hình có ảnh chỉ dự báo 7,61 kW. Đây là sai số lớn nhất của phương án này trong các mốc có ảnh sau để đối chiếu.

Bảng minh họa chọn các ca điển hình sau khi chấm, có cả ca dự báo sát, ca cải thiện nhiều nhất so với hai mốc, lần bỏ sót và sai số lớn. Cột ảnh bên phải chỉ dùng để xem lại. Không đưa ảnh tương lai vào model.

## Cách thử và kiểm tra rò rỉ

1. Chọn 01–04/11 để phát triển, giữ riêng 25–31/12 để chấm trước khi xem kết quả. Hai khoảng ngày tách khỏi 20 ngày test trong [Stanford Benchmark](https://purl.stanford.edu/dj417rh1007). Bản thử dùng dữ liệu gốc và cách chia riêng. Một lần chấm chính thức sau này cần loại toàn bộ các ngày đã xem ở đây.
2. Chỉ chấm các phút t từ 09:00 đến 15:55 theo giờ địa phương ghi trong tệp, sau khi có công suất trung bình phút t. Giữ nguyên nhãn thời gian, không nội suy. Đầu vào có 16 số đo từ t−15 đến t, hai ảnh nhãn t−2 và t−1. Công suất t+5 là đáp án. Bỏ cả cửa sổ có công tơ âm, thiếu hoặc trùng thời gian. 60 mốc trùng của CSV gốc nằm ngoài các ngày đã chọn.
3. Đã kiểm tra nhãn đồng hồ trên một số ảnh. Trong các ca minh họa có độ lệch từ −1 đến +2 giây. Một ảnh 13:00 ngày 04/11 bị đứng hình với thời gian 12:47:23. Loại ảnh có phần giữa trùng hệt ảnh phút trước, tổng cộng 132 ảnh tháng 11 và 219 ảnh tháng 12. Đây là kiểm tra một phần, chưa xác minh từng đồng hồ hay loại mọi ảnh bị đứng.
4. Tháng 11 có 3.358 ảnh, giữ 1.612/1.664 mốc. Tháng 12 có 5.534 ảnh, giữ 1.795/2.912 mốc. Bỏ 285 mốc thiếu cặp ảnh đầu vào sau lọc và 832 mốc có công tơ không hợp lệ. Kho tháng 12 bắt đầu lúc 11:37 ngày 25/12. Ngày 30 và 31/12, số đo liên tục bằng −0,086416803 kW trong giờ chấm.
5. Hai hồi quy cùng dự báo độ thay đổi công suất. Dùng 13 đặc trưng lịch sử và thời gian. Bản ảnh thêm 15 đặc trưng độ sáng, màu và luồng quang học Farnebäck trên ảnh 128 × 128. Vùng sáng nhất chỉ là xấp xỉ. Camera cách dàn pin khoảng 125 m và có lúc bị mưa bám. Chưa hiệu chuẩn vị trí mặt trời hay đường di chuyển của bóng mây.
6. Chuẩn hóa theo tập học. Chọn hệ số Ridge trên hai lượt tiến theo thời gian, học 01–02/11 để dự báo 03/11 rồi học 01–03/11 để dự báo 04/11. Cả hai chọn hệ số 10 theo MAE trung bình hai ngày. Học lại trên 01–04/11 rồi giữ nguyên cho tháng 12. Không đổi ngưỡng khi thấy các ca sai.

## Chạy lại từ thư mục gốc

```powershell
.\.venv\Scripts\python.exe feasibility/solar-nowcast/fetch.py
.\.venv\Scripts\python.exe feasibility/solar-nowcast/probe.py
```

Cần khoảng 1,35 GB tải về. Tệp nằm trong `cache/` được bỏ qua bởi Git. Script kiểm kích thước và SHA-1 theo metadata Stanford. Đã chạy CPU trên Python 3.12.10, NumPy 2.5.4, pandas 3.1.2 và OpenCV 5.1.0. Ba lượt chạy tạo CSV dự báo giống hệt nhau. Lần cuối mất 43,7 giây để đọc dữ liệu, học và chấm, chưa tính tải và xuất ảnh. Chưa chấm GPU.

## Nguồn và quyền sử dụng

- Nie, Y., Li, X., Scott, A., Sun, Y., Venugopal, V., Brandt, A. (2022). [2017 Sky Images and Photovoltaic Power Generation Dataset for Short-term Solar Forecasting, Stanford Raw](https://purl.stanford.edu/sm043zf7254). Dùng `2017_pv_raw.csv`, `2017_11_images_raw.tar` và `2017_12_images_raw.tar`. Dùng thêm `times_test.npy` từ [Stanford Benchmark](https://purl.stanford.edu/dj417rh1007) để đối chiếu ngày.
- [SKIPP’D](https://github.com/yuhao-nie/Stanford-solar-forecasting-dataset) công bố dữ liệu theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ảnh minh họa được thu nhỏ, ghép cặp và thêm chú thích. Các bảng trích số đo kèm kết quả tính toán mới. Không có video gốc trong thử nghiệm này.
- Mô hình Ridge tính trực tiếp bằng NumPy và [OpenCV theo Apache 2.0](https://opencv.org/license/) tính luồng quang học. Không tải hay phân phối trọng số bên ngoài.
