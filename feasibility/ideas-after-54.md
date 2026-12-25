# VisionForge · Ý tưởng sau 54 demo

**Bước 1 · Đề xuất để chọn.** Viết ngày 23/12/2026. Đã tải 30 clip Pexels và chạy thử các demo đang có trên 9 clip. Các demo đề xuất dưới đây chưa chạy thử, chưa đo độ chính xác.

## Clip nguồn

[clip-catalogue.md](clip-catalogue.md) gom 398 clip Pexels theo 25 nhóm, kèm gợi ý thay clip cho demo đang có, nhận xét về 30 clip đã tải và kết quả chạy thử 9 clip. Bản xem bằng hình: [clip-catalogue.html](clip-catalogue.html).

## Đề xuất

| # | Demo | Người xem thấy gì | Dữ liệu | Rủi ro chính |
|---|---|---|---|---|
| **1** | `core.reel`, bản dựng dọc cho mọi demo | Con số lớn, ô tự phóng to, biểu đồ, đoạn mã thật | Video và nhật ký sự kiện sẵn có | Ô phóng to rung hoặc chọn nhầm vật |
| **2** | `shelf-audit`, kiểm kê kệ sách | Quét dọc kệ, từng gáy sách sáng lên kèm tên. Cuối cùng là danh sách sách thiếu và sách để sai chỗ | [Library Dataset](https://github.com/llabres/library-dataset): 285 ảnh, 7.536 cuốn có nhãn, danh mục 15.229 cuốn, MIT | Dữ liệu là ảnh, phải quét ngang ảnh để thành video. Gáy sách mỏng, chữ nhỏ |
| **3** | `fruit-ripeness`, độ chín từng quả | Mỗi quả một màu, tỷ lệ chín chạy theo hàng cây | [AgRobTomato](https://zenodo.org/records/5596799): 449 ảnh, 4 mức chín, CC BY 4.0, 137 MB | Ánh sáng làm lệch màu, quả bị lá che |
| **4** | `truck-loading`, đếm hàng lên xe | Mỗi kiện vừa đặt lên xe sáng lên, kèm ảnh và giờ | Pexels [9856371](https://www.pexels.com/video/loading-a-truck-with-construction-products-9856371/), [32268491](https://www.pexels.com/video/forklift-loading-heavy-bags-onto-red-truck-32268491/), [32268492](https://www.pexels.com/video/aerial-view-of-forklift-loading-goods-onto-truck-32268492/) | Clip ngắn. Trong 32268491 không có lần đặt hàng nào trọn vẹn; hai clip còn lại chưa xem hết |
| **5** | `train-manifest`, lập danh sách container trên tàu | Tàu chạy qua, mỗi container thành một dòng: ảnh, mã, đúng hay sai chữ số kiểm tra | Pexels [8669103](https://www.pexels.com/video/video-of-a-train-crossing-8669103/), [7873692](https://www.pexels.com/video/a-cargo-train-passing-by-7873692/); [TRUDI](https://github.com/egulsoylu/trudi): 733 ảnh, CC BY-SA 4.0 | Mã sơn dọc, nhỏ và nhòe khi tàu chạy |
| **6** | `smoke-watch`, khói cháy rừng sớm | Vệt khói nhỏ được khoanh, đồng hồ đếm từ lúc khói xuất hiện | [pyro-sdis](https://huggingface.co/datasets/pyronear/pyro-sdis): 12.378 ảnh có nhãn, tên camera và giờ, Apache-2.0 | Mây và sương bị nhầm là khói |

**Nên thử 1, 2, 3 trước.** Mục 1 nâng cả bộ demo hiện có. Mục 2 và 3 có nhãn mở để chấm.

Mục 5 nối tiếp `text-reading`. README của demo đó ghi rằng chữ số kiểm tra ISO 6346 sẽ bắt được lỗi đọc nhưng chưa làm. Có thể thêm vào demo cũ thay vì tạo demo mới.

Mục 6 cần chọn mô hình không học trên chính tập dùng để chấm. Mô hình mới của Pyronear theo AGPL-3.0.

### Dự phòng

- `chess-replay`: quay bàn cờ, ghi lại ván cờ, dùng luật cờ để loại nước đi sai. [ChessReD](https://data.4tu.nl/datasets/99b5c721-280b-450b-b058-b2900b69a90f) có 100 ván, CC BY-NC-SA 4.0, bản nhỏ 4,7 GB.
- `crack-width`: vẽ và đo vết nứt bê tông. [NCCD-PF](https://zenodo.org/records/8215100) CC BY 4.0, 64 MB. Chỉ ra milimét khi có vật chuẩn trong hình.
- `label-scan`: quét mã vạch nhiều kiện cùng lúc. Clip có sẵn: Pexels [10472349](https://www.pexels.com/video/woman-scanning-parcels-10472349/), [7855154](https://www.pexels.com/video/a-seller-packing-the-purchase-order-7855154/).
- `vessel-monitor`: tàu nhìn xiên từ xa. Pexels 13939665, [ABOships-PLUS](https://zenodo.org/records/10469672) CC BY 4.0. Gần với `aerial-counting`.

## Chỉ làm được nếu có clip tự quay

- **Đồng hồ nước.** Bộ Toloka 1.244 ảnh được Dataset Ninja ghi CC BY-NC-ND, không cho chia sẻ bản sửa đổi. Cần khoảng 5 đồng hồ, mỗi cái quay 20 giây.
- **Tài xế buồn ngủ.** Chưa tìm thấy video có nhãn với giấy phép mở. Chỉ tự quay khi xe đỗ và người trong hình đồng ý.
- **Dựng 3D một vật từ video đi vòng quanh.** Dễ tự quay: một vật trên bàn, đi một vòng khoảng 30 giây.
- **Nhãn động cơ, tem máy.** Chụp vài nhãn thật, đọc thành bảng thông số.
- **Đọc chữ từ chuyển động bút.** Mới lạ nhất nhưng khó nhất. Cần quay ngang mặt giấy và giữ lại tờ giấy làm đáp án.

## Không đề xuất

Nhận diện khuôn mặt, biển số, vũ khí, trộm cắp và đột quỵ: rủi ro riêng tư hoặc hậu quả khi sai quá lớn so với một demo. Tiếng khóc, tiếng lợn và lỗi động cơ dùng âm thanh, không thuộc repo thị giác máy tính này.
