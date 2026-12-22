# Tua lại đường leo theo từng tay · Thử khả thi

**Đạt nếu thay đổi.** Cho huấn luyện viên chọn một mấu và xem các đoạn tay có khả năng ở gần mấu đó, kèm vài giây trước và sau. Giữ lựa chọn xem toàn bộ video vì 13 trong 38 lượt bám có nhãn trên hai clip chấm đã bị bỏ sót. Chưa đủ cơ sở để tự động xác nhận bám chắc, đo lực hay chấm chính xác thời gian giữ.

[Video đối chiếu 5 giây](review.mp4) · [Kết quả](scores.csv) · [Từng sự kiện](events.csv) · [Mức bao phủ](coverage.csv)

![Hai tay cùng ở mấu 4 trên clip phát triển](shared.jpg)

Ở khung 108, hai tay cùng ở mấu 4. Cung xanh lam chỉ tay trái, cung cam chỉ tay phải theo kết quả gom theo chuỗi. Vòng xanh lá và dòng *Reference* lấy từ nhãn sau khi chạy. Chấm màu đánh dấu cổ tay có điểm từ 0,20 trở lên. Dấu gạch ngang nghĩa là chưa gán mấu. Mỗi tay có một dải thời gian dự đoán phía trên và nhãn phía dưới.

## So sánh

Chỉnh trên toàn clip p3 tuyến cam. Khóa [quy tắc](trial.py) trước khi chạy p8 tuyến cam và p9 tuyến xanh. Không chỉnh theo kết quả hai clip chấm. Các số dưới đây tính trên video đầy đủ, gồm cả đoạn bắt đầu hoặc kết thúc giữa chừng.

| Tập | Cách gán | Đúng | Thừa | Sót | F1 | Lệch vào / ra trung bình tuyệt đối, khung |
|---|---|---:|---:|---:|---:|---:|
| p3 · phát triển | Gần nhất | 8 | 125 | 10 | 0,106 | 27,38 / 14,12 |
| p3 | Đa số 11 khung | 9 | 28 | 9 | 0,327 | 25,56 / 6,22 |
| p3 | Theo chuỗi | 15 | 2 | 3 | 0,857 | 15,20 / 4,47 |
| p8 · chấm | Gần nhất | 11 | 60 | 4 | 0,256 | 28,55 / 6,55 |
| p8 | Đa số 11 khung | 13 | 14 | 2 | 0,619 | 28,54 / 5,54 |
| p8 | Theo chuỗi | 10 | 4 | 5 | 0,690 | 10,90 / 7,50 |
| p9 · chấm | Gần nhất | 12 | 156 | 11 | 0,126 | 16,50 / 11,67 |
| p9 | Đa số 11 khung | 14 | 31 | 9 | 0,412 | 13,00 / 8,57 |
| p9 | Theo chuỗi | 15 | 3 | 8 | 0,732 | 9,00 / 3,27 |
| **p8 + p9** | **Theo chuỗi** | **25** | **7** | **13** | **0,714** | **9,76 / 4,96** |

Trên p8 và p9, gom theo chuỗi giảm số đoạn thừa từ 45 xuống 7 so với bỏ phiếu 11 khung, đồng thời mất hai lượt đúng. Có 25/32 đoạn được ghép đúng, tìm được 25/38 lượt theo nhãn. Riêng 25 cặp đúng, sai số trung bình tuyệt đối của mốc vào là 0,39 giây và mốc ra là 0,20 giây ở 25 khung/giây. So với nhãn, có 0 cặp sai tay còn lại theo quy ước ghép dưới đây, hai cách đối chứng đều có 1 cặp.

**Góc nhìn theo khung hình.** Trong 4.349 cặp tay–khung có nhãn bám mấu, thuật toán theo chuỗi chỉ đúng 3.107 (71,4%), có 1.211 cặp không gán mấu và 31 cặp gán sai mấu. Đa số 11 khung đạt 3.394 (78,0%). Ở 226 cặp, chỉ tay đối diện được gán mấu theo nhãn của tay đang xét. Hai tay có thể cùng bám, vì vậy số này cũng bao gồm trường hợp bỏ sót một tay. Trong 7 sự kiện bị che toàn bộ, chỉ ghép đúng 3. Trong 4 sự kiện dài tối đa một giây, chỉ ghép đúng 1. Đây là kiểm tra mô tả sau khi chấm trên hai người và cùng một bức tường.

## Đối chiếu bằng mắt

- [p3, khung 88](early.jpg). Máy gán tay trái vào mấu 4 từ khung 82, sớm 12 khung so với nhãn 94. Lúc hai tay cùng mấu ở khung 108, hai cách đối chứng đều mất tay trái. Clip mở ở khung 75 để thấy cả lúc vào mấu và đổi tay. Cuối clip có ca bỏ sót tay trái ở mấu 9.
- [p8, khung 115](split.jpg). Theo nhãn, tay phải dùng mấu 10 suốt khung 0–174. Thân người che tay. Máy chia thành hai đoạn 25–95 và 137–175, cả hai đều quá ngắn để ghép. Chuỗi báo 2 đoạn thừa và sót 1 lượt trong trường hợp này.
- [p9, khung 355](missed.jpg). Nhãn ghi tay trái dùng mấu 6, tay phải dùng mấu 8. Điểm cổ tay trái nằm cao hơn tâm mấu 6. Cả hai cách đối chứng báo đúng ở khung này, cách theo chuỗi không gán mấu cho tay trái.
- [p9, khung 1.386](brief.jpg). Nhãn tay trái ở mấu 20 chỉ kéo dài 7 khung (1.383–1.389), máy báo 48 khung (1.377–1.424). Ảnh đơn lẻ hiển thị cùng ID ở cả hai hàng, nhưng thân người che vùng tay và sự kiện không đạt tiêu chí thời gian.

## Thuật toán và cách chấm

Máy nhận sẵn vị trí, ID và thuộc tính mấu chân trong `*_routeAnnotation.json`. Camera cố định, chỉ xét một người trên tuyến, không tự nhận dạng mấu hoặc bù rung. Với video riêng, người dùng sẽ cần đánh dấu các mấu. Mỗi khung chọn người gần vùng tuyến theo chiều ngang, ưu tiên chiều cao hộp nhân độ tin cậy. Bỏ mấu chuyên kê chân.

1. **Gần nhất.** Gán cổ tay có điểm từ 0,20 cho tâm mấu gần nhất trong 42 pixel. Lấy các đoạn liên tục cùng tay và cùng ID.
2. **Đa số.** Gán khi có ít nhất 6 trong 11 khung liền kề ủng hộ một mấu của tay đó.
3. **Theo chuỗi.** Ước lượng bàn tay bằng cách kéo dài cẳng tay 10%, tối đa 10 pixel. Chấm theo khoảng cách, độ tin cậy và khả năng hai tay cùng mấu. Tối ưu cả đoạn bằng quy hoạch động, cho phép trạng thái trống. Trên p3 đã thử thang khoảng cách 23, 27, 30 pixel và chi phí chuyển trạng thái 1,9, 2,6, 3,5. Chọn 23 và 3,5. Thuật toán xem được cả khung tương lai nên chỉ dùng để tua lại.

Nhãn `*_holdUsage.csv` chỉ dùng khi chấm và vẽ ảnh đối chiếu. Đếm khung từ 0, gồm hai đầu khoảng. Một sự kiện đúng cần cùng tay, cùng ID mấu và phần giao chia phần hợp hai khoảng thời gian từ 0,5. Ghép một–một để tối đa số cặp rồi tối đa tổng độ trùng. Thử ghép lại các sự kiện dư cùng mấu nhưng ngược tay để đếm nhầm tay. Bỏ chân và 1 lần tì tay trực tiếp lên tường ở p9. Trong bảng [coverage.csv](coverage.csv), nhóm `partially_visible` có ít nhất một khung không bị che. Lấy riêng dòng `all` khi tính tổng.

## Chạy lại

Từ thư mục gốc với môi trường đã [cài dự án](../../README.md#quickstart), đặt trọng số tại `weights/yolo26n-pose.pt`. Đã dùng Python 3.12, Ultralytics 8.4.231, PyTorch 2.14.1+cu130 và RTX 5070 Ti.

```bash
python feasibility/climb-replay/fetch.py
python feasibility/climb-replay/detect.py p3
python feasibility/climb-replay/detect.py p8 p9
python feasibility/climb-replay/trial.py p3 p8 p9
python feasibility/climb-replay/audit.py
python feasibility/climb-replay/render.py
```

`fetch.py` tải 9 thành phần bằng HTTP Range, kiểm kích thước và CRC theo mục lục ZIP. Clip, nhãn và kết quả pose nằm trong `outputs/pilot-53/climb-replay/`. Dữ liệu thô khoảng 47 MB. Các lệnh chấm và vẽ thay thế CSV, ảnh và clip của bản thử. Thêm `--device cpu` vào hai lệnh dò pose để chạy CPU. Chưa đo CPU ở bước này.

Đọc ảnh và chạy YOLO ở kích thước 1.280, lô 16 trên GPU mất 9,23 giây cho 967 khung p3, 9,15 giây cho 985 khung p8 và 10,29 giây cho 1.482 khung p9. Chưa tính nạp trọng số, ghi JSON, chấm hoặc xuất video.

## Nguồn

- Anna Maschek và David Schedl, [The Way Up](https://zenodo.org/records/15196867), [CC BY 4.0 theo Zenodo](https://zenodo.org/api/records/15196867). [Bài báo](https://arxiv.org/html/2505.12854v1) mô tả tiêu chí bám và khung che khuất. Dùng `p3/orange.mp4`, `p8/orange.mp4`, `p9/green.mp4` ở 720 × 1.280, 25 khung/giây. Ảnh và video minh họa cắt vùng, phóng to, thêm ký hiệu và bảng. Video trích khung 75–199 ở tốc độ gốc, không âm thanh.
- [Ultralytics YOLO26n-pose](https://docs.ultralytics.com/tasks/pose/), [AGPL-3.0](https://www.ultralytics.com/license/). SHA-256 trọng số `eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9`.
- SHA-256 [trial.py](trial.py) trước khi chạy p8 và p9, chuẩn xuống dòng LF, `6789a97bf328a2e58a76823c0ab2280e5b89ed2394ce8d242645d51cf849fafa`.
