# Theo dõi nảy mầm của ngô · Thử khả thi

**Đạt nếu thay đổi phạm vi.** Có thể dùng ảnh thật để vẽ tỷ lệ nảy mầm từng đĩa theo giờ và mở lại khung cần kiểm tra. Nên dùng kết quả từng ảnh làm mốc so sánh. Chưa nên báo tự động thời điểm đạt 50% hoặc thời điểm từng hạt nảy mầm. Cả hai cách thử đều báo mốc 50% muộn trên cả 9 đĩa kiểm tra.

[Xem tua nhanh 48 giờ của đĩa zm1_11](review.mp4) · [Đối chiếu đúng](correct.jpg) · [Sai nhiều nhất](error.jpg) · [Đúng tổng nhưng nhầm hạt](cancelled.jpg)

## Kết quả trên toàn bộ tập chấm

Đã xử lý 9 đĩa, mỗi đĩa 10 hạt và 97 ảnh. Tập gồm 873 ảnh liên tiếp của cùng 90 hạt. Chỉ có 9 chuỗi độc lập theo đĩa.

| Chỉ số | Đọc riêng từng ảnh | Xác nhận theo chuỗi |
|---|---:|---:|
| Ảnh có tỷ lệ đúng | 617/873 | 521/873 |
| Ảnh có tỷ lệ sai | 256/873 | 352/873 |
| Sai số tuyệt đối trung bình của tỷ lệ | 3,77 điểm % | 7,26 điểm % |
| Số lần tỷ lệ tụt giữa hai ảnh liên tiếp | 31 | 0 |
| Số hạt tính là đã nảy mầm ở giờ 48, nhãn là 70 | 69 | 66 |
| Độ trễ trung bình khi báo mốc 50% | 123,3 phút | 320 phút |
| Độ trễ lớn nhất khi báo mốc 50% | 270 phút | 930 phút |
| Số đĩa lệch tối đa một giờ ở mốc 50% | 3/9 | 0/9 |

Phép xác nhận làm đường tỷ lệ tăng đều nhưng khiến thời điểm trễ thêm. Quy tắc này có lợi trên đĩa thử `zm3_10` với 50/97 ảnh đúng thay vì 41/97. Trên tập chấm, kết quả đảo chiều như bảng trên. Giữ nguyên tham số và báo cả hai cách. Nếu thay đổi quy tắc trong bước sau, cần thêm dữ liệu độc lập để đánh giá thay đổi.

- **Từng ảnh.** Sau khi loại các hộp trùng nhau, mô hình còn 8.741 hộp dự đoán. Trong đó, 8.730 hộp khớp với vị trí trong nhãn và 11 hộp thừa. Có 350 trường hợp phân loại sai trong các cặp khớp.
- **Theo chuỗi.** Trong 8.726 lượt ghép được trạng thái với nhãn theo thời gian, 637 lượt chưa xác nhận khi nhãn đã nảy mầm và 3 lượt xác nhận sớm. Có 4 lượt thiếu liên kết. Không ghi nhận đổi vị trí giữa hai chuỗi ghép trên các lượt so được. Có 3 ảnh tổng số đúng nhưng sai hạt.
- **Thời điểm từng hạt.** Trong 70 hạt có nhãn chuyển trạng thái, bản thử xác nhận được 66, bỏ sót 4. Trong 66 cặp có mốc, chỉ 8 cặp lệch tối đa một giờ. Sai số tuyệt đối trung bình 243,2 phút, trung vị 240 phút và lớn nhất 900 phút. Không phát sinh sự kiện ở 20 hạt còn lại.
- **Thời gian.** 298,26 giây cho 873 ảnh trên Intel Core i5-14600K, trung bình 0,342 giây/ảnh khi chạy song song với các tác vụ khác. Tính từ giải mã JPEG tới khi thu được hộp sau lọc điểm, loại trừ tải dữ liệu, nạp graph, ghép chuỗi và kết xuất. Đã chạy qua đĩa thử trước khi đo.

## Đối chiếu bằng mắt

Trong ảnh và video, bên trái là nhãn tác giả, bên phải là kết quả xác nhận theo chuỗi. Viền xanh đánh dấu hạt nảy mầm, trắng đánh dấu hạt chưa nảy mầm và cam đánh dấu vị trí cần kiểm tra. Video dùng đĩa đầu tiên theo tên tệp, 97 ảnh ở 5 khung/giây. Các ảnh tĩnh minh họa được chọn sau khi chấm.

1. [zm1_11 lúc 39 giờ 30](correct.jpg) có 5/10 hạt nảy mầm, đúng cả vị trí. Đĩa đã đạt 50% theo nhãn từ giờ thứ 35.
2. [zm2_10 lúc 30 giờ 30](error.jpg) có 8/10 theo nhãn, model đơn ảnh báo 5 và quy tắc theo chuỗi mới xác nhận 3. Nhìn vào hạt sát đáy và các hạt ở nửa trên bên phải, phần mới nhú còn rất nhỏ. Độ lệch của chuỗi là 50 điểm phần trăm.
3. [zm2_5 lúc 24 giờ 30](cancelled.jpg) cùng báo 1/10. Hạt ở giữa phía dưới được gán nhãn nảy mầm, trong khi bản thử đánh dấu hạt ở hàng trên bên phải.

![Cùng tổng 1/10 nhưng khoanh nhầm hạt](cancelled.jpg)

## Dữ liệu và quyền sử dụng

Ảnh, nhãn và trọng số lấy từ [Nikita Genze và Dominik Grimm, Mendeley Data, 2020, bản 1](https://data.mendeley.com/datasets/4wkt6thgp6/1), DOI 10.17632/4wkt6thgp6.1. Trang nguồn công bố các gói theo [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Ảnh đối chiếu và video ở đây dùng JPEG gốc, có thêm đường viền, nhãn, đồ thị và ghép tua nhanh. Video không phải bản quay liên tục. Xem [bài báo của nhóm tác giả](https://doi.org/10.1186/s13007-020-00699-x) và [mã tham khảo](https://github.com/grimmlab/GerminationPrediction).

- `GermPredModels.zip` có `ZeaMays/exported_graphs/frozen_inference_graph.pb`, Faster R-CNN Inception ResNet v2, cùng `pipeline.config`. Dùng graph gốc, không huấn luyện lại.
- `GermPredRecords.zip` có ảnh JPEG 624 × 624 và hộp gán nhãn trong TFRecord. `zm.pbtxt` dùng 1 cho `zm_im` và 2 cho `zm_el`. Đã xem trực tiếp chuỗi `zm3_10` để đối chiếu trạng thái đầu và cuối. Quy ước ảnh 001 là phút 0, ảnh 097 là phút 2.880. Thời gian suy ra từ chỉ số ảnh và chu kỳ 30 phút của tác giả.
- [Kiểm tra phân tập](split.json) khớp với `summary_ZM.txt`. Tập huấn luyện gồm 67 đĩa và 6.499 ảnh, tập xác nhận 8 đĩa và 776 ảnh, tập chấm 9 đĩa và 873 ảnh. Không trùng mã đĩa hay JPEG giữa ba phần. Dữ liệu cùng nguồn chụp nên chưa chứng minh được khả năng áp dụng cho camera hay giống khác.

## Quy tắc đã khóa trước khi chấm

1. Chỉ dùng đĩa xác nhận `zm3_10` để thiết lập hậu xử lý. Với điểm từ 0,50, graph có thể dự đoán hai lớp cho cùng hạt. Trên đĩa này có 884 hộp trong 97 ảnh. Giữ hộp mạnh hơn khi IoU từ 0,50, còn 873 hộp.
2. Đặt số hạt ban đầu bằng số hộp model phát hiện ở ảnh đầu. Ghép một đối một theo khoảng cách tâm tới lần quan sát gần nhất bằng thuật toán Hungarian. Bỏ liên kết xa hơn 10% chiều rộng ảnh. Xác nhận nảy mầm khi hai ảnh liên tiếp đều dự đoán lớp 2 với điểm từ 0,98. Khi xem lại, lấy mốc ảnh đầu của cặp và giữ trạng thái này về sau. Quy tắc này cần nhìn trước một ảnh, tức 30 phút.
3. Đo tỷ lệ theo từng đĩa so với nhãn từng ảnh. Mốc 50% là ảnh đầu có ít nhất nửa số hạt ban đầu đã nảy mầm. Đây là định nghĩa cho bản thử. Tập xác nhận `zm3_10` có mốc này muộn 30 phút, kết thúc 8/9 so với nhãn 9/9 và sai số tỷ lệ trung bình 5,50 điểm phần trăm.
4. Hộp nhãn dùng riêng khi chấm. Ghép dự đoán với nhãn bằng IoU từ 0,50. Tệp gốc không cho mã hạt xuyên thời gian nên phải ghép hộp nhãn bằng tâm ở một nhánh riêng, rồi nối hai nhánh bằng cặp hộp ở ảnh đầu. Mốc từng hạt dựa trên lần đầu nhãn chuyển sang lớp 2. Đây là ước lượng đối chiếu từ hộp, chưa được kiểm chứng bằng mã hạt thủ công. Gần thời điểm nảy mầm, rễ rất nhỏ và nhãn cũng có thể chưa chắc chắn.

## Chạy lại trên Windows

Từ thư mục gốc VisionForge, dùng Python 3.12 và môi trường phụ. Lệnh tải chỉ lấy các phần ZIP cần dùng, khoảng 279 MB ngoài thư viện. Mã kiểm tra CRC và SHA-256 của từng tệp giải nén.

```powershell
Set-Location feasibility/seed-germination
uv venv --python 3.12 cache/tf
uv pip install --python cache/tf/Scripts/python.exe tensorflow==2.18.1 scipy pillow requests imageio-ffmpeg
$py = ".\cache\tf\Scripts\python.exe"
& $py fetch.py
& $py infer.py
& $py score.py
& $py review.py
```

Để kiểm tra phân tập, có thể chạy thêm `& $py audit_split.py` sau bước tải. Lần đầu cần thêm khoảng 224 MB cho tập huấn luyện. Bản thử đã chạy bước này. `infer.py` tiếp tục từ các dòng có sẵn trong `cache/eval.jsonl` và `cache/test.jsonl`. Để đo lại từ đầu, đổi tên hai tệp này trước khi chạy. Đã chạy với Python 3.12, TensorFlow 2.18.1 trên CPU và phông Segoe UI. Chưa thử GPU.

Các tệp số đo gồm [tổng hợp](summary.json), [từng đĩa](dishes.csv), [từng ảnh](frames.csv) và [từng hạt ghép được](events.csv). Sai số có dấu bằng dự đoán trừ nhãn, tính theo phút hoặc điểm phần trăm. Ô trống ở mốc thời gian biểu thị chưa thấy sự kiện trong 48 giờ.
