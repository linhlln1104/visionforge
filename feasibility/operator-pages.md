# VisionForge · Nâng cấp giao diện cho 59 dự án

**Rà soát ngày 24/12/2026.** Nguyên tắc: mỗi demo có trang cho người vận hành, với hồ sơ từng đối tượng, thời lượng, lịch sử, tìm kiếm và chỗ để người trả lời, không chỉ có nút bấm trên hình. Màu theo portfolio (`core/theme.css`).

Mọi dự án đã có mục **Towards production** trong README.

## Đã có trang vận hành

| Loại trang | Dự án |
|---|---|
| Bàn xử lý sự cố (`core/desk.py`) | `fall-detection`, `ppe-compliance`, `helmet-check`, `traffic-violations`, `abandoned-object`, `defect-inspection`, `camera-health`, `near-miss` |
| Trang quản lý | `parking-occupancy`: từng lượt đậu, bãi xe theo giờ, lịch sử, sửa sai; `queue-monitor`: ai đang chờ, chờ bao lâu, lịch sử từng khách; `zone-dwell-time`: bàn nào trống, ai ngồi bao lâu, báo cáo cả giờ |
| Báo cáo mặt sàn | `footfall-heatmap`: bản đồ cho từng khoảng giờ, tách người đi qua và người ở lại, so hai khoảng, tự vẽ khu vực |
| Trang tìm kiếm (`core/finder.py`) | `video-search`: gõ một từ, tìm trong nhiều video; `vehicle-attributes`: tìm xe theo màu, loại, hướng |
| Sổ ghi (`core/logbook.py`) | `water-level-monitor`, `seed-germination`, `solar-event-review`, `wildlife-monitor`, `basketball-shots`, `exercise-counter`, `lifting-posture`, `dart-replay`, `climb-replay`, `speed-estimation`, `turning-counts`, `reid-linking`, `text-reading`, `gauge-reading`, `conveyor-counting`, `platform-safety`, `zone-dwell-time` |
| Tờ đếm (`core/tally.py`) | `vehicle-counting`, `count-by-example`, `livestock-counting`, `fruit-counting`: ảnh nhỏ của từng thứ đã đếm, bỏ ra, thêm vào, kiểm tra ngẫu nhiên |
| Tờ khảo sát (`core/survey.py`) | `aerial-counting`, `drone-mosaic`: bấm từng xe trên ảnh hoặc bản đồ ghép, tự vẽ khu vực để đếm |
| Bàn duyệt trước/sau (`core/review_table.py`) | `background-replace`, `archive-restore`, `privacy-blur`, `click-to-track`: so hai bản trên cùng một hình, quyết định từng chỗ nghi ngờ, đưa quyết định lại cho chương trình (trừ `background-replace`) |
| Bàn chọn phương án (`core/bench.py`) | `model-comparison`, `tracker-comparison`, `stress-test`: đặt mức sai cho phép, trang chỉ ra phương án đạt và những chỗ hai phương án khác nhau |
| Đường sá (trang riêng) | `path-patterns`: đặt tên, gộp tuyến; `video-synopsis`: xem xe ở đúng thời điểm thật; `traffic-state`: tình trạng làn và khoảng cách ngắn; `depth-distance`: thử ngưỡng báo động |
| Thể thao, đám đông (trang riêng) | `team-tracking`: nối các đoạn của một cầu thủ, đánh dấu tình huống; trang riêng cho bóng đá: hai đội trên sơ đồ sân theo mét, hỏi lại chỗ hai người có thể đổi chỗ, tìm lúc đội hình dài hoặc rộng quá mức; `ball-trajectory`: gọi tên từng lần chạm bóng; `crowd-map`: mật độ trên mặt bằng theo mét |
| Phòng thử, đường phố (trang riêng) | `strain-map`: đặt thước đo sau khi thử; `motion-magnification`: nhập tốc độ máy để tìm đỉnh rung; `scene-parsing`: xếp hạng đoạn đường theo độ xanh |
| Giấy tờ, ảnh, bàn tay (trang riêng) | `document-capture`: duyệt trang giấy, che thông tin; `scan-coverage`: đứng ở đâu để chụp thêm; `paper-geometry`: tiết học cắt khối lập phương; `hand-gestures`: thử lệnh bằng tay |
| Buổi tập (trang riêng) | `lifting-posture`: từng lần nâng, từng người, so hai lần nâng cạnh nhau, so với buổi trước. `basketball-shots`: cả buổi ném ở một rổ, sơ đồ sân theo mét, từng hiệp, phần trăm theo thời gian. `exercise-counter`: cả buổi tập, tự tìm bài và hiệp, hỏi lại lần chưa rõ, nhập mức tạ, so các hiệp của một bài |
| Sổ hành lý (trang riêng) | `conveyor-counting`: từng vali trên băng chuyền với ảnh, màu, cỡ; băng chuyền trải phẳng để kéo xem; tìm vali thất lạc theo mô tả, giữ phiếu báo mất và số thẻ |
| Kiểm đàn (trang riêng) | `livestock-counting`: đàn bò nhìn từ drone, mỗi con một số, ảnh, màu lông và chỗ đứng; thiếu con nào, con nào ngoài hàng rào hoặc đứng tách đàn; sổ đàn theo số tai, lịch sử các lần kiểm |
| Bản kê đoàn tàu (trang riêng) | `text-reading`: từng toa với ảnh, số hiệu, loại, chiều dài; cả đoàn trải phẳng để kéo xem; đối chiếu với danh sách bãi tàu chờ nhận: toa thiếu, toa lạ, sai chỗ; giữ toa để kiểm tra |
| Tìm hành động, xem lại cảnh báo (trang riêng) | `action-recognition`: tìm đoạn theo hành động, sửa tên; `alert-review`: xem cả cảnh báo bị gạt ra |

Sổ ghi vẽ đường đo theo thời gian và giữ một hồ sơ cho từng lần đo, lượt hay cú. Bản ghi mà chương trình chưa chắc nằm ở mục "To check". Người dùng xác nhận, sửa số, sửa chữ, bỏ ra hoặc thêm bản ghi bị sót, và các tổng số tự tính lại.

### Đã thêm để các sổ ghi hữu ích hơn, và phần vẫn thiếu

| Dự án | Đã có thêm | Vẫn thiếu |
|---|---|---|
| `dart-replay` | tên người chơi, điểm theo từng người, lịch sử nhiều buổi | giờ thật: clip không ghi giờ quay |
| `basketball-shots` | người ném cho từng cú, lịch sử nhiều buổi; trang cả buổi ném 9 phút, 54 cú, có sơ đồ sân | hai buổi tập thật của cùng một người; một rổ và một lưới khác để thử lại ngưỡng lưới động |
| `exercise-counter` | tách hiệp theo quãng nghỉ, tên người tập, lịch sử nhiều buổi; trang cả buổi tập 29 phút, 9 bài, 26 hiệp | người thứ ba ở góc máy khác; phòng tập có nhiều người và gương |
| `conveyor-counting` | sổ hành lý 74 giây, 23 vali, có người đứng che | một băng khác để thử lại ngưỡng màu và vị trí; đoạn dài đủ để vali quay lại vòng hai |
| `text-reading` | bản kê 25 giây, 25 toa; cả đoàn 186 toa chạy thử từ clip gốc: đúng 135 trên 167 số mắt đọc được, 3 số sai không được đánh dấu | một đoàn tàu khác, góc máy khác để thử lại hai bộ lọc bánh xe và loại toa |
| `livestock-counting` | kiểm đàn 35 giây từ drone, đúng 35 trên 35 con | một đàn khác để thử lại các ngưỡng; hai lần bay thật của cùng một đàn; đồng cỏ rộng hơn một khung hình |
| `climb-replay` | so hai lần leo cạnh nhau, tính từ điểm bám chung đầu tiên | hai lần leo của cùng một người: hiện so hai người khác nhau |
| `lifting-posture` | lịch sử nhiều bản ghi; trang buổi tập với bốn người, 16 lần nâng | 30 phút ở một chỗ làm; hai buổi tập thật của cùng một người để thử phần so theo thời gian |
| `ball-trajectory` | sơ đồ sân theo mét, vị trí 1 đến 6 của từng lần chạm bóng | một trận dài, danh sách cầu thủ |
| `team-tracking` | danh sách đội hình, tổng theo từng số áo; bóng đá 100 giây với sơ đồ theo mét | cả hiệp 45 phút; đọc số áo tự động |

## Phần còn thiếu: video dài hơn

Cả 59 dự án đã có trang. Phần lớn clip mẫu chỉ dài 10 đến 40 giây, nên trang chạy đúng còn phần lịch sử thì ngắn. Bốn dự án có bản ghi dài: `parking-occupancy` (một ngày ảnh), `queue-monitor`, `zone-dwell-time` và `footfall-heatmap` (cùng một giờ video MEVA, máy quay G421).

Đáng có thêm 30 đến 60 phút từ một camera đứng yên nhất: `vehicle-counting`, `traffic-state`, `path-patterns`, `crowd-map`, `livestock-counting`. Tải thêm video cần bạn đồng ý trước.

Câu trả lời của người dùng nằm trong trình duyệt của một máy cho tới khi lưu thành tệp. Muốn cả nhóm dùng chung thì cần máy chủ và cơ sở dữ liệu, xem `docs/production.md`.
