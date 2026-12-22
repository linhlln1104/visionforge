# Xoay hiện vật để tìm góc còn thiếu

**Bước 2 · Đạt nếu thay đổi phạm vi.** Chỉ đề xuất bản xem lại ngoại tuyến với vật nhiều chi tiết và một vòng ảnh ngang tầm do người chụp chọn. Khi các ảnh cùng vòng không vào được một mô hình, trả về “chưa đủ dữ liệu”. Chưa nên hứa hệ thống tự tìm trục hoặc dùng tốt với mọi vật.

[Mở trình 3D ngoại tuyến](index.html) · [Trước](before.jpg) · [Sau](after.jpg) · [Số đo](metrics.csv) · [Tình trạng từng ảnh](views.csv)

Mở tệp HTML trên máy. Bấm vòng góc để xoay đến khoảng trống lớn nhất, bấm **Thêm 10 ảnh** rồi kéo tượng. Chọn một điểm để xem các ảnh mà COLMAP đã ghép với điểm đó. Hai lần dựng hình đã được tính trước. Điểm vàng trên ảnh thu nhỏ là vị trí ghép đặc trưng, chưa xác minh bằng tay từng điểm.

![Tượng sau khi trả lại mười ảnh](after.jpg)

## Thử trên tượng

| Bộ ảnh | Định vị được | Điểm 3D thưa | Sai số chiếu lại trung bình | Ảnh vòng thấp | Góc trống lớn nhất |
|---|---:|---:|---:|---:|---:|
| Bỏ một dải | 57/57 | 9.562 | 0,596 px | 21 | 103,2° |
| Trả lại 10 ảnh | 67/67 | 11.068 | 0,601 px | 27 | 26,8° |

Đây là **bộ phát triển**. Trước khi dựng bản 57 ảnh, đã xem hướng trên bản đủ và các ma trận ước lượng của AliceVision. Để tạo khoảng thiếu, bỏ ảnh 2, 5, 11, 27, 37, 50, 54, 59, 61, 64 nằm trong dải khoảng 50–130° so với ảnh 1 khi xét toàn bộ góc máy. Sáu ảnh trong số đó thuộc vòng thấp. Đây là phép bỏ ảnh có chủ ý. Không dùng ma trận tác giả hay mô hình 67 ảnh làm tư thế đầu vào cho lần dựng 57 ảnh.

Thử dùng mặt phẳng chính của mọi tâm máy ảnh, khoảng trống ước tính chỉ thay đổi **26,0° → 26,0°**. Các góc nhìn từ phía trên và sự đổi trục làm che mất khoảng trống. Sau khi thấy thất bại này, chọn thủ công 27 ảnh gần ngang tầm dựa trên bảng ảnh thu nhỏ và kiểm tra hướng đã ước lượng. Danh sách `RING` và các ảnh bỏ `HIDE` nằm trong [mã thử](pilot.py). Chỉ dùng phần giao giữa danh sách và các ảnh thực sự đăng ký ở từng lượt.

Tâm vật ước lượng theo bình phương tối thiểu từ các trục quang học. Khớp mặt phẳng qua tâm máy của vòng thấp, lấy hướng ảnh 1 làm mốc và đo khoảng cách góc lớn nhất giữa hai hướng liên tiếp, kể cả qua 0°. Sai khác góc tuyệt đối trung bình so với các ma trận AliceVision là 0,175° và 0,055° trên vòng thấp. Đây là kiểm tra nhất quán trên cùng ảnh, các ma trận ấy cũng là ước lượng. Độ phủ hướng nhìn không chứng minh mặt sau đã kín hay vật có kích thước cụ thể.

## Kiểm tra riêng trên hộp gỗ

Chọn 16 ảnh đầu là vòng thấp theo thứ tự và hình thu nhỏ của `WoodenBox`. Bỏ nhóm ảnh 4–6, 19–21 và 31 ở cùng bên hộp trước khi dựng bản rút gọn. Không dùng mặt nạ thủ công khi tìm đặc trưng, ghép cặp hay chọn tư thế.

| Bộ ảnh | Mô hình lớn nhất | Ảnh vòng thấp trong mô hình | Điểm 3D | Sai số chiếu lại | Lượt chiếu nằm trong mặt nạ |
|---|---:|---:|---:|---:|---:|
| [Rút gọn](wood-part.jpg) | 13/29 | 0/13 | 479 | 0,842 px | 0/992 |
| [Đầy đủ](wood-full.jpg) | 15/36 | 0/16 | 189 | 0,808 px | 4/388 |

**Không báo góc thiếu cho hộp.** Cả hai lần đều tách thành nhiều mô hình. Mỗi dòng xét một mô hình lớn nhất theo số ảnh, không cộng các mảnh khác hệ trục. Hai cấu trúc khác nhau nên số điểm có thể giảm dù thêm ảnh. Đã kiểm tra ảnh bên dưới, điểm ghép tập trung trên thảm có hoa văn và nền phòng. Viền xanh là mặt nạ, chấm vàng cam ở ngoài mặt nạ. Sai số chiếu lại thấp vẫn có thể đi cùng việc dựng nhầm nền.

![Điểm chiếu trên sáu ảnh hộp gỗ](wood-full.jpg)

Mỗi lượt chiếu là một điểm 3D trong một ảnh có quan sát điểm ấy. Chấm theo mặt nạ thủ công tại tọa độ chiếu lại. Kể cả khi chỉ giữ điểm có ít nhất hai và ít nhất một nửa quan sát trong nửa giữa khung hình theo mỗi chiều, kết quả hộp vẫn chỉ 0/27 và 0/17. Bộ lọc dùng để hiển thị sau khi dựng. Trình xoay còn bỏ điểm quá xa tâm để vừa màn hình. Trên tượng còn 7.463 và 8.734 điểm hiển thị, vẫn có lỗ ở phần ít chi tiết. Chưa xác nhận trên hiện vật thứ ba.

## Chạy lại

Dùng Python 3.12, `pycolmap==4.2.1`, OpenCV 5.1.0 và NumPy 2.5.4. Chuẩn bị thư mục dữ liệu theo các nguồn cuối trang, chạy từ gốc kho.

```bash
python feasibility/scan-coverage/pilot.py --data outputs/pilot-53/scan-coverage --out outputs/pilot-53/scan-coverage/report
```

SIFT và ghép toàn cặp trên CPU, bốn luồng. Tượng dùng cạnh tối đa 1.200 px và 3.600 đặc trưng, hộp 1.000 px và 2.500 đặc trưng. Mỗi vật dùng một mô hình camera chung. Hai lần lập bản đồ riêng dùng lại cơ sở dữ liệu đặc trưng và các cặp đã ghép, giới hạn danh sách ảnh ở lần rút gọn. Không cần tải trọng số. Với dữ liệu đã có trên máy, lượt đủ ảnh mất 107,3 giây cho tượng và 68,7 giây cho hộp. Lượt rút gọn dùng lại cặp ghép mất 11,6 và 34,0 giây. Các tác vụ khác chạy đồng thời.

Mã nhận bộ nhớ đệm ở `warmup`, `buddha-part`, `wood-full`, `wood-part`. Để dựng mới, dùng một thư mục dữ liệu mới chỉ chứa ảnh và nhãn. Thứ tự ghép và mô hình có thể khác giữa các lần chạy. Tệp [viewer.html](viewer.html) là mẫu để tạo `index.html`.

## Nguồn và giấy phép

- Simone Gasparini, Fabien Castan và Yann Lanthony (2017), [Buddha Dataset v1.0](https://doi.org/10.5281/zenodo.1203283), [AliceVision Buddha](https://github.com/alicevision/dataset_buddha/tree/9067f679eb5a772c3e818b7a12dc35882c071858), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Giữ thư mục `buddha` gồm 67 ảnh `00001._c.png` đến `00067._c.png` và các tệp `_P.txt`. Bộ sáu ảnh là một phần của bộ đầy đủ. Trình xem dùng ảnh thu nhỏ, điểm ghép và hình dựng từ ảnh gốc.
- Aarón Barrera Román, [SOD3D v2](https://data.mendeley.com/datasets/695w3dws5f/2), CC BY 4.0. Từ `WoodenBox.zip` khoảng 281 MB, giữ `WoodenBox/Original` với 36 JPEG và `WoodenBox/GroundTruth` với 36 PNG. Ảnh ví dụ đã thu nhỏ và vẽ chồng kết quả.
- [COLMAP](https://colmap.github.io/license.html) dùng giấy phép BSD cho phần lõi, thư viện phụ thuộc có điều khoản riêng. [OpenCV](https://opencv.org/license/) dùng Apache 2.0.

