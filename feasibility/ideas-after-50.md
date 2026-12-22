# VisionForge · 7 ý tưởng sau 50 demo đầu tiên

**Bước 1 · Chọn dự án để thử.** Đã đối chiếu với [50 demo hiện có](../projects/README.md) và [lần thử xác minh lắp ráp](assembly-verification/README.md). Đã tra cứu mô tả, nhãn, nguồn model và danh mục tệp. Chưa chạy suy luận hay chấm độ chính xác. Các cách chấm dưới đây là đề xuất.

| Ưu tiên | Người dùng | Kết quả họ nhận được | Điều dễ làm bản thử thất bại |
|---|---|---|---|
| **1 · Chụp tài liệu** | Nhân viên nhận hồ sơ | Một trang đã nắn thẳng hoặc lý do cần chụp lại | Cắt mất mép nhưng vẫn báo đạt |
| **2 · Dự báo điện mặt trời** | Trực ca điện mặt trời | Đồ thị công suất 5 phút tới và thời điểm có thể sụt | Ảnh mây không giúp dự báo tốt hơn lịch sử công suất |
| **3 · Theo dõi nảy mầm** | Phòng kiểm nghiệm hạt giống | Mốc nảy mầm từng hạt, tỷ lệ theo giờ và thời điểm đạt 50% | Model cũ khó chạy, khó ghép đúng hạt giữa các ảnh |
| **4 · Vật dễ quấn máy** | Tổ phân loại rác | Ảnh khoanh dây, băng hoặc màng nhựa cần kiểm tra | Dây mảnh bị che, dữ liệu gốc nặng |
| **5 · Hành trình camera** | Kỹ sư robot trong nhà | Đường đi 3D, quãng đường, đoạn mất dấu | Đồng bộ sai ảnh màu và độ sâu |
| **6 · Vận tốc mặt sông** | Đội khảo sát thủy văn | Bản đồ hướng chảy và vận tốc dọc mặt cắt | Thiếu mốc quy đổi pixel sang mét |
| **7 · Đạo diễn cuộc họp** | Biên tập viên hội thảo | Bản dựng tự chuyển góc theo người đang nói | Máy chủ video đang trả HTTP 503 |

Nếu chia ba nhánh, ưu tiên **1, 2, 3**. Nhánh 1 kiểm chứng được bằng hình học, nhánh 2 có số đo từ thiết bị độc lập, nhánh 3 có sẵn model chuyên biệt. Nếu mục tiêu là giới thiệu cho nhà máy, ưu tiên **4** thay cho **3**.

## 1 · Tự chụp và nắn thẳng tài liệu — `document-capture`

**Trải nghiệm.** Nhân viên lia điện thoại qua một tờ giấy. Màn hình bám bốn góc, hiển thị trang sau khi nắn và đánh dấu khung được chọn. Nếu không có ảnh đủ mép và đủ nét, trả về lý do chụp lại. Kết quả bàn giao là ảnh trang giấy, khác với nhật ký chữ của `text-reading`.

- **Clip thật.** [SmartDoc 2015 Challenge 1](https://smartdoc.univ-lr.fr/smartdoc-2015-challenge-1/smartdoc-2015-challenge-1-dataset/) có 120 clip cầm tay, 30 tài liệu trên 4 nền, có tọa độ bốn góc theo khung hình. Trong [kho Zenodo](https://zenodo.org/records/1230218), bắt đầu với `sampleDataset.tar.gz` khoảng 21 MB, cặp `background00/datasheet001.avi` và `background00_gt/datasheet001.gt.xml`. Dữ liệu CC BY 4.0.
- **Model thử.** OpenCV tìm tứ giác, bám góc bằng Lucas–Kanade, nắn phối cảnh và chấm độ nét. Chưa cần trọng số học sâu.
- **Cách chấm.** Dùng gói mẫu để chỉnh. Khóa tham số rồi chấm trên các tài liệu và phông nền dành riêng để kiểm tra. Đo độ chồng khít vùng trang (IoU), sai số từng góc và tỷ lệ chọn nhầm ảnh bị mất mép. Mở cả trang gốc và trang đã nắn để kiểm tra chữ sát mép.
- **Giới hạn.** Nhãn góc không xác nhận ảnh nào đọc tốt nhất. Chấm riêng độ nét và vùng lóa bằng mắt theo tiêu chí định trước. Nếu chưa phân biệt được ảnh hỏng, chỉ xuất vài khung ứng viên cho người dùng chọn.

## 2 · Dự báo công suất điện mặt trời từ mây — `solar-nowcast`

**Trải nghiệm.** Trực ca xem ảnh mây chuyển động, đường công suất dự báo trước 5 phút và số đo xuất hiện sau khi thời gian trôi qua. Có thể tua tới từng lần dự báo sụt đúng, báo nhầm hoặc bỏ sót.

- **Ảnh và số đo thật.** [Stanford SKIPP’D 2017](https://purl.stanford.edu/sm043zf7254) có `2017_11_images_raw.tar` và `2017_pv_raw.csv`, tổng khoảng 515 MB. Dựng tua nhanh từ ảnh cách nhau một phút, giữ đồng hồ gốc. Kho cũng có video, riêng `2017_11_videos.tar` khoảng 22,5 GB. Dữ liệu CC BY 4.0.
- **Model thử.** Ước lượng hướng mây bằng Farnebäck, đưa độ che phủ theo vùng và lịch sử công suất vào hồi quy Ridge. So với hai mốc riêng gồm giữ nguyên công suất hiện tại và hồi quy chỉ dùng lịch sử công suất. [Mã tham khảo của tác giả](https://github.com/yuhao-nie/Stanford-solar-forecasting-dataset) có mô hình SUNSET dự báo 15 phút. Mốc 5 phút là đề xuất của VisionForge.
- **Cách chấm.** Dùng tháng thử để kiểm tra mốc thời gian và dữ liệu thiếu. Khi đánh giá chính thức, dùng [bản phân tập của Stanford](https://purl.stanford.edu/dj417rh1007), loại ngày đã xem khi thử khỏi phần chấm. Chỉ đưa dữ liệu đến thời điểm dự báo vào model. Bỏ các cửa sổ bị đứt quãng. Báo sai số tuyệt đối trung bình theo kW, số đợt sụt phát hiện đúng, báo nhầm và bỏ sót. Chốt định nghĩa một đợt sụt trên tập phát triển.
- **Điều kiện giữ.** Ảnh phải giúp cải thiện dự báo so với cả hai mốc trên ngày chưa xem. Nếu chưa đạt, thu hẹp thành báo cáo hồi cứu các đợt sụt và ảnh trời tương ứng.

## 3 · Theo dõi nảy mầm qua thời gian — `seed-germination`

**Trải nghiệm.** Phòng kiểm nghiệm xem lại quá trình nảy mầm trên một đĩa hạt ở tốc độ tua nhanh. Bấm vào một điểm trên đường tỷ lệ để mở ảnh trước và sau khi từng hạt đổi trạng thái. Báo thời điểm ít nhất một nửa số hạt ban đầu đã nảy mầm. Nếu chưa tới mốc này, hiển thị “chưa đạt 50%”.

- **Ảnh và model thật.** [Genze và Grimm trên Mendeley Data](https://data.mendeley.com/datasets/4wkt6thgp6/1) công bố ảnh cách nhau 30 phút, hộp và nhãn hai trạng thái, cùng gói model. Dữ liệu CC BY 4.0. Bắt đầu với chuỗi ngô `ZeaMays` trong `GermPredDataset.zip` khoảng 840 MB, ví dụ nhãn `zm7_7_img010.xml`. Video sẽ là ảnh thật ghép theo thời gian.
- **Model thử.** Đã thấy `ZeaMays/exported_graphs/frozen_inference_graph.pb` trong `GermPredModels.zip` khoảng 4,77 GB. Thử khả năng chạy graph TensorFlow trong môi trường tách biệt trước khi tích hợp. [Kho của tác giả](https://github.com/grimmlab/GerminationPrediction) mô tả model, nhãn và tập giữ riêng.
- **Cách chấm.** Xác minh cách chia của tác giả và khả năng ghép cùng hạt xuyên thời gian. Kiểm tra thủ công một số chuỗi để tạo mốc chuyển trạng thái độc lập. Đo sai số tỷ lệ theo điểm phần trăm, sai số thời điểm đạt 50% theo phút và số lần gán nhầm hạt. Chỉ gọi là đánh giá độc lập khi truy được đĩa nào chưa dùng để huấn luyện hay chỉnh ngưỡng.
- **Giới hạn.** Mỗi ảnh cách nhau nửa giờ nên chỉ biết khoảng xảy ra thay đổi. Nếu không giữ được danh tính từng hạt, chỉ báo đường tỷ lệ cho cả đĩa.

## 4 · Khoanh vật dễ quấn máy trên băng chuyền — `waste-triage`

**Trải nghiệm.** Tổ phân loại rác xem danh sách ảnh cần kiểm tra, có đường viền quanh dây, băng từ hoặc màng nhựa. Có thể lọc theo nhóm vật liệu và mở lại ảnh gốc. `conveyor-counting` hiện đo năng suất và khoảng cách giữa các vật.

- **Ảnh thật.** [SpectralWaste trên Zenodo](https://zenodo.org/records/10880544) có ảnh RGB và ảnh siêu phổ chụp tại cơ sở tái chế. Gói có nhãn khoảng 23 GB, CC BY 4.0. [Kho của tác giả](https://github.com/ferpb/spectralwaste-dataset) mô tả 852 ảnh có mặt nạ trong 7.655 ảnh và có đường dẫn riêng cho ảnh RGB. Dùng chuỗi theo ngày và phiên, ví dụ `20220928/01/rgb`. Chỉ trình chiếu theo thứ tự chụp, ghi rõ đây là ảnh quét từng dòng.
- **Model thử.** Dùng `yolo26n-seg.pt` có trong dự án làm điểm khởi đầu, huấn luyện thêm trên nhãn RGB. Bắt đầu bằng nhóm `filament` và `video tape`. Kiểm tra số mẫu ở các phiên riêng trước khi chốt lớp.
- **Cách chấm.** Chia theo phiên hoặc ngày. Đếm vật bỏ sót theo lớp, số báo nhầm trên 100 ảnh đã gán nhãn và đo IoU mặt nạ. Phóng to các dây mảnh và các trường hợp viền khoanh nhầm vật bên cạnh. Ảnh chưa gán nhãn không được coi là ảnh âm.
- **Giới hạn.** Nhãn xác nhận loại vật. Chưa có nhãn sự cố máy kẹt hay thời điểm máy dừng. Nếu mô hình chỉ thấy vật lớn, thu hẹp thành sàng lọc màng và sọt nhựa, rồi chấm lại trên phiên giữ riêng.

## 5 · Dựng lại hành trình camera trong nhà — `camera-odometry`

**Trải nghiệm.** Kỹ sư robot phát lại một lượt khảo sát. Hình RGB và quỹ đạo hiện cạnh nhau. Khi mất bám, đồ thị ngắt quãng. Người xem có thể mở đúng đoạn gây sai lệch. Bài toán là đo chuyển động của chính camera, khác với đo khoảng cách tới vật trong `depth-distance`.

- **Chuỗi thật.** [TUM RGB-D](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/) có ảnh màu, độ sâu và quỹ đạo tham chiếu. Dùng [freiburg1_xyz](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz) khoảng 448 MB để thử và [freiburg1_room](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_room.tgz) để chấm. [ETH3D](https://www.eth3d.net/slam_datasets) ghi dữ liệu TUM gốc theo CC BY 4.0. Cần đối chiếu thông báo của bản gốc trước khi đóng gói.
- **Model thử.** Đồng bộ ảnh màu và độ sâu theo thời gian, bám điểm ORB hoặc Lucas–Kanade, dùng PnP với RANSAC để ước lượng chuyển động. Dùng tham số nội tại của đúng camera. Dựng clip xem lại từ chuỗi RGB, giữ bản độ sâu gốc cho phép tính.
- **Cách chấm.** So với quỹ đạo tham chiếu sau khi căn chỉnh tịnh tiến và xoay, giữ nguyên tỷ lệ mét. Báo sai số vị trí toàn hành trình, sai số tương đối sau mỗi giây, tỷ lệ khung theo dõi được và độ dài đoạn mất bám dài nhất. Không dùng quỹ đạo chuẩn làm đầu vào ước lượng.
- **Giới hạn.** Đây là thử nghiệm với camera RGB-D cầm tay. Chưa kiểm chứng robot tự hành hay khả năng tự định vị lại khi đi một vòng.

## 6 · Đo vận tốc mặt sông từ drone — `river-surface-flow`

**Trải nghiệm.** Đội khảo sát xem các mũi tên chuyển động trên mặt nước, mặt cắt ngang và vùng không đủ bằng chứng để đo. `water-level-monitor` hiện đọc cao độ trên thước. Demo mới quan sát chuyển động bề mặt.

- **Clip thật.** [Bandini và cộng sự trên Zenodo](https://zenodo.org/records/5149856) có 5 MP4 và số đo thực địa trong `Data_repository.zip` khoảng 257 MB, CC BY 4.0. Thử `Guden_GamleSkibelundvej/Video_PIV/04_56_533_TO_05_05_193.mp4`, giữ `Kilan/Video_PIV/00_03_40_TO_00_08_01.mp4` để chấm. Tệp hướng dẫn Kilan mô tả đảo nằm trong khoảng 14,2–19,2 m tính từ bờ trái, phù hợp kiểm tra việc loại vùng đất.
- **Model thử.** Ổn định camera bằng điểm trên bờ, ước lượng dịch chuyển từng ô bằng tương quan ảnh (PIV), quy đổi theo thời gian khung và cự ly mốc bờ. [Bài báo đi kèm](https://backend.orbit.dtu.dk/ws/portalfiles/portal/272805383/remotesensing_14_01277.pdf) mô tả cách hiệu chuẩn và các trường hợp bổ sung vật nổi để nhìn rõ dòng chảy.
- **Cách chấm.** Khớp vị trí dọc mặt cắt với `distance` và `vel_surf` trong `MFpro.mat`. Báo sai số tuyệt đối trung bình theo m/s, tỷ lệ mặt cắt đo được và số ô trên đất bị báo dòng chảy. Số đo đầu dò gần mặt nước có thể khác chuyển động ngay trên mặt. `PIV.mat` là đầu ra thuật toán của tác giả, chỉ dùng để tham khảo.
- **Điều kiện dừng.** Kiểm tra trước xem có xác định được mốc và tỷ lệ mét độc lập hay không. Nếu thiếu, chỉ hiển thị hướng và pixel/giây. Không suy ra lưu lượng hoặc nguy cơ lũ.

## 7 · Tự chuyển góc quay cuộc họp — `meeting-director`

**Trải nghiệm.** Biên tập viên nhận một bản dựng giữ nguyên âm thanh. Hệ thống chọn cận cảnh người đang nói và dùng góc rộng hoặc lưới bốn người khi nhiều người nói cùng lúc. Kèm danh sách mốc cắt cần xem lại.

- **Nguồn dự kiến.** [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) có bốn kênh micro riêng, video cận cảnh và bản chép lời. [Bảng ánh xạ](https://groups.inf.ed.ac.uk/ami/corpus/signals.shtml) cho biết camera và micro của từng người trong phiên `ES2003a`. Tín hiệu và bản chép lời được công bố theo CC BY 4.0. [Ghi chú chất lượng](https://groups.inf.ed.ac.uk/ami/corpus/dataproblems.shtml) nêu lỗi đeo micro trong một số phiên khác.
- **Model thử.** Phát hiện đoạn có giọng nói trên từng kênh, kiểm tra chuyển động vùng miệng bằng luồng quang học trong góc cận cảnh và hạn chế cắt liên tục. So với cách chỉ dùng âm thanh để xác định lợi ích của hình ảnh.
- **Cách chấm.** Dùng bản chép lời có mốc thời gian và một đoạn gán nhãn thủ công độc lập. Đo tỷ lệ thời gian chọn đúng góc khi một người nói, độ trễ chuyển góc, số lần cắt sai và độ lệch tiếng so với hình. Chấm riêng nói chồng và im lặng.
- **Trở ngại hiện tại.** Trang mô tả mở được nhưng máy chủ video AMI trả HTTP 503 ở nhiều phiên khi kiểm tra. [MeetingToM](https://huggingface.co/datasets/OliviaWang1101/MeetingToM) chỉ chia sẻ siêu dữ liệu, không phân phối lại video. Xếp dự phòng đến khi lấy được một đoạn có đủ kênh. Cần thử ghép lại âm thanh vì bộ ghi video hiện tại của dự án xuất hình không tiếng.

## Đầu ra cần có nếu chuyển sang bước 2

1. Xác nhận quyền sử dụng riêng cho clip, nhãn, mã và trọng số. Ghi nguồn, phiên bản, tác giả và mọi thay đổi với đoạn trích. Các giấy phép nêu trên là thông tin từ trang nguồn ở bước tìm ý tưởng.
2. Chọn dữ liệu thử và dữ liệu giữ riêng trước khi chỉnh tham số. Nếu chưa chứng minh được tính độc lập, ghi rõ số đo chỉ áp dụng cho bản thử.
3. Lưu ảnh đối chiếu cho ca đúng, ca sai và ca hệ thống từ chối nếu có. Ghi cả trường hợp không đo được và thời gian chạy.
4. Kết luận từng hướng **đạt**, **đạt nếu thay đổi** hoặc **bỏ**, kèm lý do và phạm vi cần duyệt trước khi xây demo.
