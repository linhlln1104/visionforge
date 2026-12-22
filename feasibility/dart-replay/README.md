# Phi tiêu sát dây · Thử khả thi ba góc nhìn

**Đạt nếu thay đổi.** Đề xuất cho câu lạc bộ xem lại từng mũi bằng ba cặp ảnh trước và sau. Giữ quyền xác nhận điểm ở người chơi. Ba góc giúp thấy vì sao máy phân vân, nhưng trong 18 lần ném đối chiếu, ba góc cho ít kết quả được chấp nhận hơn camera 0. Chưa đủ bằng chứng để tự cộng điểm.

![Nhóm 3, mũi 2. Hai góc báo 11 và một góc báo 14](dispute.jpg)

**Thử nhìn hàng ảnh dưới.** Ở góc giữa, đầu phi tiêu nằm gần dây ngăn ô trắng và ô đen. Ba vị trí sau quy đổi đều gần nhau nhưng cho các ô 11, 14, 11. Bản thử yêu cầu xem lại thay vì lấy đa số. Vòng xanh chỉ vị trí mới do mỗi camera đề xuất. Vị trí này có thể sai.

## So sánh trên ảnh thật

Chọn ba nhóm đầy đủ đầu tiên trong mỗi phiên, [đánh số 0–8 theo thứ tự này](groups.txt). Mỗi nhóm có ba camera, một bảng trống, ba trạng thái sau từng lần ném và một trạng thái trong lúc rút (`takeout-2`). Tổng cộng 135 ảnh. Dùng nhóm 0–2 để phát triển, khóa quy tắc trước khi chạy quyết định trên nhóm 3–8 thuộc hai phiên khác. Không chỉnh theo sáu nhóm này.

| Tập | Cách xem | Số lần ném | Cùng điểm nguồn | Khác điểm nguồn | Chờ xem | Báo thêm khi rút |
|---|---|---:|---:|---:|---:|---:|
| Phát triển | Camera 0 | 9 | 6 | 0 | 3 | 1/3 |
| Phát triển | Ba camera | 9 | 7 | 0 | 2 | 0/3 |
| Đối chiếu | Camera 0 | 18 | 14 | 0 | 4 | 0/6 |
| Đối chiếu | Ba camera | 18 | 13 | 0 | 5 | 0/6 |

**Đây là độ trùng với nhãn máy.** Cả 27 nhãn nguồn đều ghi `source: detected`. [Dartscribe](https://huggingface.co/datasets/geforcefan/dartscribe) công bố đây là dữ liệu huấn luyện của mô hình. Tách phiên chỉ kiểm tra cách xử lý sau mô hình. Không suy ra độ chính xác trên lượt ném mới, khả năng hơn trọng tài hay lợi thế của ba máy so với mọi lựa chọn một máy.

[Chi tiết từng lượt](scores.csv) ghi cả các ứng viên bị loại. Chỉ đọc điểm đề xuất khi trạng thái tương ứng là `accept`. Cột `single` dùng riêng camera 0. Cột `multi` là ô của vị trí trung vị khi có ít nhất hai góc. S là điểm đơn, D là gấp đôi, T là gấp ba, B25 là vòng ngoài tâm. `wire_mm` là khoảng cách ước lượng tới biên gần nhất trên bảng quy ước, không phải số đo vật lý đã kiểm chuẩn.

## Những trường hợp cần xem lại

- [Nhóm 5, mũi 1](clear.jpg) cho thấy cả ba góc cùng đưa đầu phi tiêu vào vòng xanh lá 25 điểm.
- [Nhóm 3, mũi 2](dispute.jpg) có hai cách đọc khác nhau như ảnh trên. Vị trí trung vị cách dây ước tính 1,22 mm.
- [Nhóm 4, mũi 3](spread.jpg) có một góc báo S20, góc khác báo T5, góc còn lại không xác định. Hai vị trí cách nhau 10,56 mm. Nếu lấy trung điểm, máy sẽ đề xuất T20 tức 60 điểm, trong khi nguồn ghi 20. Bản thử đã chặn ca này.
- [Nhóm 8, mũi 2](wire.jpg) cả ba góc báo 5, nhưng vị trí trung vị chỉ cách dây ước tính 1,87 mm nên vẫn chờ xác nhận.
- Hai lượt thiếu góc gồm nhóm 6 mũi 3, chỉ góc 1 báo T5, và [nhóm 7 mũi 2](miss.jpg), không góc nào tách được mũi mới. Ảnh sau cho thấy hai đuôi phi tiêu sát nhau.
- [Lúc rút ở nhóm 2](takeout.jpg) thuộc tập phát triển. Camera 0 báo thêm 20 ngay khi bàn tay đang che vùng đó. Hai góc kia không đồng tình nên hệ thống giữ lại. Mới thử một thời điểm rút mỗi nhóm, chưa thử toàn bộ động tác.

**Đọc ảnh riêng trước khi chạy mô hình.** Một trợ lý AI đã xem ảnh gốc của phiên thứ ba, chưa xem nhãn của phiên đó hoặc kết quả mô hình khi ghi lại dự đoán. Nhóm 6 đọc được 5, 1, chưa rõ. Nhóm 7 là 20, chưa rõ, 20. Nhóm 8 là 5, 5, 18. Trong 7 mũi đọc được, ba góc chấp nhận 6 cùng điểm, giữ lại 1 sát dây. Cả hai mũi khó đọc đều bị giữ. Đây chỉ là kiểm tra bằng mắt. Cần người chấm độc lập trên lượt ném ngoài bộ huấn luyện trước khi đưa ra kết luận về độ chính xác.

## Cách thử

1. Trên mỗi ảnh bảng trống, `crossings.onnx` tìm tâm và bốn vòng giao điểm. Sắp 20 giao điểm ngoài theo góc quanh tâm, ước lượng phép chiếu phẳng, ghép thêm các vòng trong rồi đưa ảnh vuông 512 px vào `orientation.onnx` để tìm ô 20. Yêu cầu một tâm, đủ 20 điểm ngoài và điểm tin cậy hướng từ 0,5. Cả 27 ảnh trống đều qua. Không đọc mốc hoặc vị trí mũi từ YAML trong suy luận.
2. `darts.onnx` tìm đầu phi tiêu ở mọi trạng thái. Hai bộ phát hiện dùng ngưỡng 0,20 và loại hộp chồng lấn theo IoU 0,40. Từng góc chỉ chọn khi có đúng một đầu mới cách mọi đầu ở ảnh trước hơn 5 mm quy ước. Áp dụng cả cho ảnh rút, không tự động loại theo tên tệp.
3. Một camera cần một ứng viên. Ba camera cần ít nhất hai, lấy trung vị theo từng tọa độ. Chờ xem khi thiếu góc, khoảng cách lớn nhất giữa các vị trí vượt 6 mm, có bất đồng về ô, hoặc vị trí tổng hợp cách dây không quá 2 mm. Dùng kích thước bảng từ phần mô tả bộ dữ liệu, các bán kính 170, 160, 107, 97, 17 và 7 mm.
4. Chỉ sau khi lưu dự đoán mới mở YAML để đối chiếu nhãn. Trên [360 giao điểm vòng ngoài](crossings.csv) từ 18 ảnh trống của hai phiên đối chiếu, chênh lệch với lưới nguồn sau quy đổi có trung vị 0,31 mm, phân vị 95 là 1,00 mm. So sánh này kiểm tra hướng và lưới, chưa xác minh sai số của đầu phi tiêu.

## Chạy lại từ thư mục gốc

Dùng môi trường dự án với Python 3.12, ONNX Runtime 1.32.0 CPU, OpenCV 5.1.0, NumPy 2.5.4, PyYAML, requests và Pillow. Mỗi lệnh chỉ cần chạy một lần theo thứ tự.

```powershell
.\.venv\Scripts\python.exe feasibility/dart-replay/prepare.py
.\.venv\Scripts\python.exe feasibility/dart-replay/trial.py
.\.venv\Scripts\python.exe feasibility/dart-replay/review.py
```

[Chuẩn bị](prepare.py) tải khoảng 56 MB vào `outputs/pilot-53/dart-replay` và kiểm tra [147 mã SHA-256](sources.sha256). [Bản thử](trial.py) lưu `predictions.csv` trong cùng thư mục dữ liệu. [Đối chiếu](review.py) tạo lại bảng và hình bên cạnh README. Trên CPU bốn luồng, lượt chạy lại mất 2,38 giây cho 27 ảnh tìm giao điểm, 21,0 giây cho 135 ảnh tìm đầu phi tiêu và 0,86 giây cho hướng cùng quyết định. Các số này không tính tải trên mạng, khởi tạo hai bộ phát hiện hay xuất ảnh. Hai lần chạy cho cùng tệp dự đoán. Chưa thử GPU, camera trực tiếp hay video liên tục. Ảnh rời không cho biết đường bay.

## Nguồn và quyền sử dụng

- Ảnh và nhãn do Ercan Akyürek ghi và gắn nhãn, [geforcefan/dartscribe](https://huggingface.co/datasets/geforcefan/dartscribe/tree/5d34cb7ee64501d13192faa24b49db791c3f5ac5). Các ảnh đã cắt, phóng, ghép và chú thích cùng dữ liệu phái sinh tại đây được chia sẻ theo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [Ba mô hình ONNX và mô tả đầu vào](https://huggingface.co/geforcefan/dartscribe/tree/9e1ca72df0c1bfe1ecdc79903ec302b47482a1f2) theo [AGPL-3.0](https://huggingface.co/geforcefan/dartscribe). Không đưa trọng số vào thư mục báo cáo.
