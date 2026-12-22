# VisionForge · Bảy demo để người xem tự kiểm tra kết quả

**Bước 1 · Đề xuất để chọn.** Đã rà [53 demo](../README.md), [các ý tưởng vòng trước](ideas-after-50.md) và [lần thử lắp ráp](assembly-verification/README.md). Đã đối chiếu trang nguồn, danh mục tệp và một số nhãn mẫu. Chưa chạy suy luận hoặc đo độ chính xác. Các số trong phần dữ liệu mô tả nguồn. Các điều kiện đạt là đề xuất cho lần thử tiếp theo.

## Nên chọn ba hướng nào?

| # | Người dùng | Trong năm giây đầu, họ thấy gì? | Thao tác khiến họ muốn thử tiếp |
|---|---|---|---|
| **1** | Huấn luyện viên leo tường | Hai tay lần lượt làm sáng cùng một mấu, rồi tách ra | Bấm mấu để xem lại đoạn đổi tay |
| **2** | Giáo viên hình học | Một khối lập phương đứng trên thẻ giấy. Mặt cắt đổi từ tam giác sang lục giác | Xoay tờ giấy và kéo mặt cắt |
| **3** | Kỹ sư thử vật liệu | Mẫu nhôm trông gần như đứng yên nhưng một dải màu chạy dọc mẫu khi kéo | Chọn hai điểm và xem chúng cách xa nhau bao nhiêu |
| **4** | Người số hóa hiện vật | Một vật thể hiện dần bằng các điểm 3D, vòng góc chụp còn một khoảng trống | Thêm ảnh rồi kiểm tra khoảng trống có thu hẹp |
| **5** | Câu lạc bộ phi tiêu | Ba góc máy cùng phóng to một mũi phi tiêu sát dây phân điểm | Bật từng camera để xem tại sao điểm số đổi |
| **6** | Nhóm phân tích ảnh vệ tinh | Kéo qua hai thời điểm, vùng nước mới xuất hiện được tô màu | Đổi giữa radar, ảnh quang học và lớp sai so với nhãn |
| **7** | Giáo viên piano, nhóm nghiên cứu | Tắt tiếng video, phím vẫn sáng theo tay chơi | Nghe lại các nốt máy đọc được và xem chỗ đánh hụt |

**Đợt đề xuất gồm 1, 2, 3.** Ba nhánh thử ba khả năng mới, lần lượt là hiểu tương tác giữa người với vật, neo đồ họa theo camera và đo biến dạng trong vật liệu. Nhánh 1 có nhãn sự kiện chi tiết nhất. Nhánh 2 dễ mời người xem tự chơi. Nhánh 3 cho thấy giá trị của đo lường trong phòng thử. Nếu buổi trình diễn hướng tới người làm sản phẩm 3D, đổi 3 thành 4. Nếu ưu tiên câu lạc bộ thể thao, thử 1 và 5 cạnh nhau.

## 1 · Tua lại đường leo theo từng tay · `climb-replay`

**Cảnh mở.** Bắt đầu quanh khung 75 của `p3/orange.mp4`. Theo nhãn, tay phải vào mấu 4 ở khung 84, tay trái vào cùng mấu ở khung 94, rồi tay trái sang mấu 6 ở khung 139 và tay phải sang mấu 8 ở khung 159. Bốn lần đổi trạng thái gói trong khoảng ba giây. Một dải thời gian riêng cho từng tay cho phép huấn luyện viên chọn đúng khoảnh khắc. Đây là nhãn có sẵn để chọn cảnh, chưa phải kết quả mô hình.

- **Dữ liệu.** [The Way Up](https://zenodo.org/records/15196867) và [bài báo mô tả nhãn](https://arxiv.org/html/2505.12854v1). Có 22 video trên hai tuyến. [Siêu dữ liệu Zenodo](https://zenodo.org/api/records/15196867) ghi CC BY 4.0. Gói ZIP khoảng 20,89 GB. Có thể thử đọc theo dải byte để lấy riêng video dọc 25 fps khoảng 13 MB và hai tệp đi kèm. Kiểm tra khớp khung với nhãn khi giải nén.
- **Mô hình.** [YOLO26n-pose](https://docs.ultralytics.com/tasks/pose/) theo [AGPL-3.0](https://www.ultralytics.com/license/). Dùng bản đồ mấu đã có trong `_routeAnnotation.json`, ổn định theo tường nếu camera rung, ước lượng phần bàn tay từ cổ tay và cẳng tay. So sánh với cách lấy mấu gần cổ tay nhất. Phân biệt quệt qua, dừng lại, cả hai tay chung mấu và tay bị che. Với video người dùng, cho khoanh mấu trước.
- **Chấm.** Chỉ mở `_holdUsage.csv` khi chấm. Sau khi khóa trên p3, dùng `p8/orange.mp4` và `p9/green.mp4` để tách thay đổi người và thay đổi tuyến. Ghép sự kiện một-một, đúng tay, đúng mấu, phần giao trên hợp của hai khoảng thời gian ít nhất 0,5. Báo F1, số lần nhầm tay, thời điểm vào và ra lệch bao nhiêu khung. Xem lại cả lần chạm nhanh bị bỏ qua.
- **Điều kiện quyết định.** Nếu cải thiện so với mấu gần nhất chỉ xuất hiện trên tuyến cam, thu hẹp về tua lại các đoạn tay gần mấu. Không suy ra lực nắm. Khác với `exercise-counter`, đầu ra là chuỗi tương tác với các mấu riêng biệt.

## 2 · Hình học trên thẻ giấy · `paper-geometry`

**Cảnh mở.** Mặt phẳng vuông góc với đường chéo khối lập phương đi từ gần một đỉnh tới tâm. Học sinh kéo thanh trượt, thấy ba cạnh chuyển thành sáu cạnh rồi xoay thẻ để xem phần khuất. Nút dừng xuất hình tiết diện phẳng để giải thích trên lớp.

- **Dữ liệu.** [G+ArUco](https://zenodo.org/records/21027919) có 18 chuỗi ảnh thật, ba loại thẻ trong mỗi khung, [CC BY 4.0](https://zenodo.org/api/records/21027919). `00.zip` có 411 cặp JPG/JSON, `01.zip` có 401 cặp. Thử thẻ `DICT_5X5_50`, ID 37. Đóng gói thêm thẻ tự in nếu thử webcam thành công.
- **Thuật toán.** [OpenCV ArUco](https://github.com/opencv/opencv/blob/4.x/doc/tutorials/objdetect/aruco_detection/aruco_detection.markdown), [solvePnP với IPPE_SQUARE](https://github.com/opencv/opencv/blob/4.x/modules/calib3d/doc/solvePnP.markdown) và giao điểm mặt phẳng với 12 cạnh. Sắp các điểm quanh tâm tiết diện, xử lý trường hợp qua đỉnh. Không cần trọng số. Dùng [OpenCV 4.7 trở lên, Apache 2.0](https://github.com/opencv/opencv/blob/4.x/LICENSE).
- **Chấm.** Chỉ chỉnh trên 00. Ở 01, so bốn góc với JSON, báo tỷ lệ nhận đúng ID, sai lệch góc theo pixel, lần lật khối và số khung để bắt lại. Kiểm riêng các mặt cắt có nghiệm biết trước, kể cả trùng mặt và chạm đỉnh. Đo độ trễ khi kéo và thử che thẻ bằng tay ở webcam.
- **Điều kiện quyết định.** Nếu thẻ quá nhỏ, dùng khung nhìn cận và báo rõ. Khi mất thẻ thì ẩn khối. Thiếu hiệu chuẩn camera thì chỉ minh họa hình học. Bộ nhãn thẻ không kiểm chứng thao tác kéo hoặc độ chính xác kích thước ngoài đời.

## 3 · Nhìn thấy nhôm đang giãn ở đâu · `strain-map`

**Cảnh mở.** Hai nửa màn hình phát cùng một mẫu nhôm. Một bên giữ ảnh gốc, bên kia phủ màu phần đang giãn mạnh. Chọn hai điểm để xem độ dài tương đối và đường lực theo thời gian. Người dùng có thể tắt màu để xem lại hoa văn mà thuật toán bám.

- **Dữ liệu.** [Reyne và Manach, 28 phép kéo AA5086](https://zenodo.org/records/1312836), [CC BY 4.0](https://zenodo.org/api/records/1312836). `videoExample_5e-4Mac.mp4` khoảng 6,4 MB chỉ để hình dung hiện tượng. Dùng ảnh gốc `1e-1mac01.zip` (126 PNG) để phát triển và `1e-1mac02.zip` (519 PNG) để chấm. Ghép đúng mã phép thử với tệp trong `timeSeries.zip`.
- **Thuật toán.** So sánh tương quan từng ô hoa văn với [Lucas–Kanade](https://github.com/opencv/opencv/blob/4.x/doc/tutorials/others/optical_flow.markdown) có kiểm tra bám xuôi và ngược. Loại dịch chuyển cứng, tô vùng mất bám bằng màu trung tính. Tính độ thay đổi chiều dài theo chiều dài ban đầu. Dùng OpenCV, không cần trọng số. `motion-magnification` hiện đo dao động một chi tiết, còn ở đây cần trường biến dạng trên cả mẫu.
- **Chấm.** Chạy thử ảnh dịch chuyển cứng với biến dạng kỳ vọng bằng 0. Trên mẫu 02, đối chiếu đường biến dạng trung bình nếu cùng khoảng đo, cùng định nghĩa và cùng thời gian. Báo sai số theo điểm phần trăm, tỷ lệ ô không đo được và độ trôi ở vùng đứng yên. Đối chiếu dải màu với ảnh thô.
- **Điều kiện quyết định.** Không coi kết quả tương quan ảnh của tác giả là cảm biến độc lập. Không dùng độ dịch chuyển đầu kéo thay cho chiều dài vùng đo. Nếu thiếu căn cứ định lượng, chỉ báo dịch chuyển theo pixel. Không dự báo gãy.

## 4 · Xoay hiện vật để tìm góc còn thiếu · `scan-coverage`

**Cảnh mở.** Người chụp chọn một khoảng trống trên vòng vị trí camera rồi thêm loạt ảnh từ hướng đó. Đám mây điểm xoay được, bấm một điểm để xem các ảnh gốc có quan sát điểm này. Mục đích là biết nên chụp bổ sung ở đâu trước khi rời hiện trường.

- **Dữ liệu.** [AliceVision Buddha](https://github.com/alicevision/dataset_buddha) có 67 ảnh, bộ `buddha_mini6` nằm trong cùng tập. Chấm trên các vật khác trong [SOD3D v2](https://data.mendeley.com/datasets/695w3dws5f/2), 28 vật, mỗi vật 36 ảnh thật và mặt nạ thủ công. Hai nguồn ghi CC BY 4.0. Video mẫu sẽ là lượt phát lại chuỗi ảnh.
- **Thuật toán.** [COLMAP](https://colmap.github.io/tutorial.html), SIFT và dựng hình thưa từ nhiều góc nhìn. Phần lõi theo [BSD, các thư viện phụ thuộc có điều khoản riêng](https://colmap.github.io/license.html). Chọn vùng hiện vật để tránh bám nền. Không dùng ma trận dựng sẵn của tác giả làm đầu vào cho phép thử tự ước lượng.
- **Chấm.** Cố ý bỏ một dải góc liền nhau. Đo tỷ lệ đăng ký ảnh, sai số chiếu ngược và hướng thiếu được báo trước và sau khi bổ sung ảnh. Trên góc kiểm tra định vị được, so hình chiếu với mặt nạ `GroundTruth`. Ghi cả các góc định vị thất bại. Chỉ báo độ phủ góc chụp, chưa kết luận bề mặt kín hay kích thước theo mét.

## 5 · Phi tiêu sát dây, xem lại ba góc · `dart-replay`

**Cảnh mở.** Ảnh bảng trống chuyển sang sau mỗi lượt ném. Mũi tên trên bảng chuẩn và ba ảnh cận cùng chỉ về một vị trí. Khi các góc máy bất đồng ở sát dây, người xem có thể giữ điểm chờ xác nhận.

- **Dữ liệu.** [Dartscribe](https://huggingface.co/datasets/geforcefan/dartscribe), CC BY-SA 4.0. Đọc danh mục thấy 650 nhóm trong 27 phiên. Thử [nhóm ba lần ném](https://huggingface.co/datasets/geforcefan/dartscribe/tree/main/throws/76e87ab9-2c49-478c-bbc9-fd480089456d/2026-10-03T18-00-12-666) và đối chiếu [phiên khác](https://huggingface.co/datasets/geforcefan/dartscribe/tree/main/throws/c1b1438a-9762-4cbc-8685-dd85ad682f97/2026-09-27T23-00-04-189). Đây là ảnh trước và sau, không có quỹ đạo phi tiêu đang bay.
- **Mô hình.** [Ba tệp ONNX AGPL-3.0](https://huggingface.co/geforcefan/dartscribe) gồm `crossings`, `orientation`, `darts`. Tự tìm lưới, hướng bảng và đầu phi tiêu, rồi so kết quả một camera với hợp nhất ba góc. Kiểm riêng lượt rút phi tiêu để tránh ghi thêm điểm.
- **Rào cản chính.** Đây là dữ liệu huấn luyện của chính mô hình. Một số dòng [nhãn mẫu](https://huggingface.co/datasets/geforcefan/dartscribe/blob/main/throws/76e87ab9-2c49-478c-bbc9-fd480089456d/2026-10-03T18-00-12-666/data.yaml) ghi `source: detected`. Phải có người chấm độc lập, tách ca không đọc nổi và lấy thêm lượt thật ngoài tập trước khi công bố độ chính xác. Đo số lượt đúng điểm, sai điểm và phải xem lại. Giữ nguồn và điều khoản chia sẻ tương tự cho phần dữ liệu phái sinh.

## 6 · Kéo qua hai thời điểm để xem vùng ngập · `flood-change`

**Cảnh mở.** Người xem kéo một thanh qua cùng khu vực trước và sau trận lũ. Bật riêng radar và ảnh quang học để thấy nơi hai nguồn bất đồng. Sau đó bật nhãn tham chiếu để xem vùng đoán thừa và vùng bỏ sót.

- **Dữ liệu.** [OMBRIA trên Zenodo](https://zenodo.org/records/6777870), [CC BY 4.0](https://zenodo.org/api/records/6777870). Dùng đúng `OMBRIA-master.zip` khoảng 163 MB. Mỗi cảm biến có 624 bộ train và 70 bộ test, gồm BEFORE, AFTER và MASK. Kiểm tra đồng đăng ký và ý nghĩa nhãn trước khi ghép hai nguồn. Video mẫu là cách trình bày hai ảnh, không phải diễn biến liên tục.
- **Mô hình.** Học [OpenCV RTrees](https://github.com/opencv/opencv/blob/4.x/modules/ml/include/opencv2/ml.hpp#L1247) từ thay đổi cường độ và kết cấu cục bộ trên tập train. So với ngưỡng đơn giản và từng cảm biến riêng. Giữ riêng một phần train để chọn ngưỡng, sau đó chấm toàn bộ 70 ô test bằng IoU và F1, tách báo nhầm quanh mặt nước có sẵn.
- **Rào cản chính.** Nếu thiếu mã trận lũ, không gọi các ô ảnh là các sự kiện độc lập. Chỉ dùng để hậu kiểm. Không suy ra độ sâu, diện tích theo hecta hay hiệu năng tại Việt Nam từ tập này.

## 7 · Đàn piano tắt tiếng vẫn hiện nốt · `silent-piano`

**Cảnh mở.** Video được tắt tiếng hoàn toàn. Các phím sáng theo dự đoán. Giáo viên tua chậm một hợp âm rồi nghe bản MIDI do mô hình tạo. Video không tiếng và tệp MIDI được xuất riêng.

- **Dữ liệu và mô hình.** [PianoVAM](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1) có cặp video và MIDI cùng tọa độ bàn phím trong [metadata](https://huggingface.co/datasets/PianoVAM/PianoVAM_v1/blob/main/metadata.json). [Mã V2N](https://github.com/yonghyunk1m/V2N#license) theo MIT. Dữ liệu và [trọng số v0.1](https://github.com/yonghyunk1m/V2N/releases/tag/v0.1) theo CC BY-NC 4.0. Giữ cho nghiên cứu phi thương mại, chưa chọn để phát hành cùng bộ demo dùng chung.
- **Chấm.** Căn bàn phím trên ID 58, Bach. Tách ID 60, Scarlatti, cùng người và ID 9, Schubert, khác người. Chỉ đưa hình vào mô hình. So nốt đúng cao độ và thời điểm nhấn trong ±50 ms, ghép một-một với MIDI gốc, đếm nốt thiếu và thừa. Không dùng MIDI dự đoán sẵn trong repo. Chấm thời điểm nhả riêng vì pedal có thể kéo dài âm thanh.
- **Điều kiện quyết định.** Nếu nhấn đúng nhưng nhả kém, chỉ hiển thị nốt bắt đầu. Trước khi dùng ngoài nghiên cứu cần giải quyết quyền cho clip, bản biểu diễn và trọng số.

## Khi chuyển sang bước 2

1. Chọn đoạn chứng minh được giá trị và một đoạn dễ sai trước khi chạy. Lưu mã tệp, giấy phép, nguồn, thời điểm và cách tạo video. Nếu phải chọn thủ công vùng, góc hoặc mấu, hiển thị bước đó.
2. Chốt đơn vị chấm, ngưỡng và tập phát triển trước khi mở tập chấm. Danh sách trên chưa xác lập độ chính xác hay cam kết tốc độ chạy. Ghi riêng kết quả đúng, sai và bỏ qua.
3. Mở từng ảnh bằng chứng ở ca khó, so với cách đơn giản hơn. Trả về clip ngắn, thời gian, giới hạn, đề xuất giữ, thu hẹp hoặc bỏ. Chưa thay đổi danh sách 53 demo trong bước này.
