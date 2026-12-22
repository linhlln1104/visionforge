# Hình học trên thẻ giấy · Thử khả thi

**Đạt nếu thay đổi phạm vi.** Dùng video quay sẵn, phóng to vùng quanh thẻ và cho mặt phẳng quét tự động. Có thể kéo mặt cắt trên một ảnh cố định. Khi mất dấu thì ẩn khối. Hình này minh họa tiết diện của khối lập phương. Tư thế 3D chỉ là ước lượng. Chưa thử webcam hoặc thao tác che bằng tay.

[Xem video 401 ảnh](01.mp4) · [Tiết diện tam giác](01-0001.jpg) · [Tiết diện lục giác](01-0041.jpg) · [Lần khối bị lật](jump.jpg)

![Khối bám vào thẻ số 37. Mặt cắt màu vàng ở giữa và hình phẳng tương ứng bên phải.](01-0041.jpg)

## Kiểm tra trên chuỗi thật

Dùng chuỗi 00 để phát triển. Đã khóa [mã thử](probe.py) trước khi chạy 01, SHA-256 `76c3524459d50b3e2fa89e7e663bf2ce759c1ff337f9030ff85afe1cd276b366`. Cả hai chuỗi quay ba thẻ trong cùng phòng. Chỉ xét thẻ số 37 thuộc `DICT_5X5_50`. Tệp nhãn đi kèm từng ảnh được đọc sau bước suy luận và vẽ khối.

| Chỉ số | [00 · phát triển](00.csv) | [01 · chấm](01.csv) |
|---|---:|---:|
| Ảnh có thẻ theo nhãn | 411 | 401 |
| Nhận đúng ID và dựng được khối | 411 (100%) | 389 (97,0%) |
| Bỏ sót / số đợt mất dấu | 0 / 0 | 12 / 3 |
| Lệch góc trung bình, OpenCV mặc định | 0,738 px | 0,733 px |
| Lệch góc trung bình, tinh chỉnh dưới pixel | 0,014 px | 0,017 px |
| Góc lệch xa nhất sau tinh chỉnh | 0,111 px | 2,243 px |
| Phân vị 95 của góc xoay giữa ảnh liền kề, trước → sau chọn nghiệm | 4,18° → 2,99° | 16,25° → 3,88° |
| Bước nhảy trên 30° sau chọn nghiệm | 0/410 | 1/385 |
| Trung vị tìm thẻ và giải tư thế trên CPU | 41,95 ms | 46,97 ms |
| Tổng thời gian gồm cả đo đối chứng và xuất video | 63,46 giây | 66,49 giây |

Độ lệch là khoảng cách tới tọa độ góc trong JSON ở những ảnh tìm thấy thẻ. Hai bộ phát hiện cho cùng số ảnh hợp lệ. Chưa xác minh tính độc lập của nhãn với cách tinh chỉnh góc. Sai số nhỏ với nhãn 2D không xác nhận độ chính xác 3D. Bộ này không có mẫu âm thiếu thẻ hoàn toàn. Thời gian đo khi có tác vụ khác trên máy, OpenCV 5.1.0, ba luồng, ảnh 3840 × 2160.

## Đối chiếu bằng mắt

- Ở ảnh đầu chuỗi 00, thẻ rộng khoảng 72 pixel trên toàn cảnh 4K. Ô giữa phóng to theo thẻ. Khối có cạnh bằng 1,8 lần cạnh thẻ, đặt trên mặt phẳng của thẻ.
- [Ảnh phóng to từ nguồn](detail.jpg) cho thấy ảnh nhòe tại các đợt mất dấu từ 304 đến 308, từ 323 đến 328 và ở 336. Bắt lại tại 309, 329 và 337. [Khung 304](01-0304.jpg) ẩn khối nhưng vẫn hiện tiết diện toán học. Sau lần bắt lại ở 337, một góc lệch 2,243 pixel.
- [Ảnh 136, 137, 138](jump.jpg) cho thấy khối đổi hướng rõ rệt khi hình thẻ thay đổi ít. Bước nhảy 38,5° ở 137 vẫn còn sau lọc. Không có nhãn tư thế thật để suy ra sai số góc. Khi làm demo nên báo tư thế chưa ổn định hoặc ẩn khối nếu hai nghiệm cạnh tranh.
- [Thử che giả lập](mask-116.jpg) riêng trên 19 ảnh 111–129 của chuỗi 01. Phủ hình chữ nhật lên thẻ ở 116–120 theo nhãn chỉ để tạo ca thử. Khối được ẩn cả 5 ảnh, xuất hiện ở cả 14 ảnh không che, gồm ảnh 121 ngay sau khi bỏ che. Ca này không cộng vào bảng.

## Phương pháp

[ArUco](https://docs.opencv.org/4.x/d5/dae/tutorial_aruco_detection.html) tinh chỉnh góc bằng `CORNER_REFINE_SUBPIX`. [IPPE_SQUARE](https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html) dùng tiêu cự giả định bằng chiều rộng ảnh, tâm ở giữa và không mô phỏng méo ống kính. Khi nhiều nghiệm có sai số chiếu lại cách nghiệm tốt nhất không quá 0,45 pixel, chọn hướng gần ảnh trước nhất. Xóa lịch sử khi mất dấu.

Mặt phẳng `x + y + z = d` cắt 12 cạnh của khối đơn vị. Bỏ điểm trùng, đổi sang cơ sở trực chuẩn trên mặt phẳng và sắp theo góc quanh tâm. 10/10 ca kiểm tra hình học trong mã đạt, gồm chạm đỉnh, trùng cạnh, trùng mặt và lục giác giữa khối có diện tích `3√3/4`. Trong video, d quét từ 0,45 đến 2,55 rồi quay lại. Đóng gói mỗi ảnh thành một khung ở 25 fps để phát lại, độc lập với tốc độ tính thực tế.

## Kéo thử trên một ảnh

[Thanh kéo trong báo cáo](../review-after-53.html#paper) dùng [vùng quanh thẻ](anchor.jpg) ở ảnh 301 của chuỗi phát triển 00. [Mã xuất phép chiếu](anchor.py) tự tìm thẻ trên ảnh này, chọn nghiệm IPPE có sai số chiếu nhỏ nhất và ghi ma trận dùng trong báo cáo. Mỗi lần kéo chỉ đổi mặt phẳng cắt khối đã neo. Khối không bám theo camera trực tiếp.

Trên Chrome chạy tự động ở chiều rộng 390 và 1.360 px, đã kiểm tra 211 vị trí từ 0,45 đến 2,55 cách nhau 0,01. Cả hai lần, số cạnh đều khớp với hàm `cut` trong Python, chênh lệch diện tích lớn nhất dưới 0,000001 đơn vị diện tích với khối cạnh 1. Thời gian trung vị từ lúc gửi sự kiện `input` tới lúc đọc lại hình học SVG là khoảng 0,1 ms ở lần thử đầu. Phép đo này chưa bao gồm thời gian hiển thị lên màn hình, thời gian lấy ảnh hay tìm thẻ.

## Chạy lại

Tải [00.zip](https://zenodo.org/records/21027919/files/00.zip?download=1) và [01.zip](https://zenodo.org/records/21027919/files/01.zip?download=1) vào `outputs/pilot-53/paper-geometry/`. Chạy từ gốc repo sau khi cài môi trường dự án. Mã kiểm tra checksum ghi tại Zenodo trước khi đọc ảnh trong ZIP.

```powershell
$inputDir = "outputs/pilot-53/paper-geometry"
$demo = "feasibility/paper-geometry"
python "$demo/probe.py" "$inputDir/00.zip" --video
python "$demo/probe.py" "$inputDir/01.zip" --video
python "$demo/occlusion.py" "$inputDir/01.zip" "$inputDir/trial"
python "$demo/review.py" "$inputDir/01.zip" "$inputDir/trial"
python "$demo/anchor.py" "$inputDir/00.zip"
```

## Nguồn và giấy phép

Francisco J. Romero-Ramirez, Rafael Muñoz-Salinas và Sergio Garrido-Jurado, [Real-world dataset employed for G+ArUco paper](https://doi.org/10.5281/zenodo.21027919), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ảnh và video tại đây đã được thu nhỏ, cắt vùng, thêm hình và chú thích. Ảnh che giả lập có ghi rõ. [OpenCV](https://github.com/opencv/opencv/blob/4.x/LICENSE) theo Apache 2.0. Không dùng trọng số học máy.
