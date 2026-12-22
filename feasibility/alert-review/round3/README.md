# Vòng 3 · Bộ kiểm tra mới

> Viết trước khi chấm. Kết quả chấm nằm trong [README của thử nghiệm](../README.md).

489 cảnh báo từ 240 clip mới của hai demo `fall-detection` và `ppe-compliance` (cấu hình `loose`, cùng cách bỏ trùng và tối đa 8 cảnh báo mỗi clip như thử nghiệm trước). Nhãn được gán bằng mắt, không chạy và không đọc kết quả của mô hình ngôn ngữ thị giác nào trên bộ này.

| Loại | Thật | Giả | Không rõ | Mục tiêu |
|---|---:|---:|---:|---|
| Ngã | 102 | 83 | 5 | đạt (≥ 40 mỗi bên) |
| Thiếu mũ bảo hộ | 28 | 58 | 8 | tính riêng thì **báo thật dưới 40** |
| Thiếu áo phản quang | 134 | 45 | 26 | đạt |
| *PPE cộng lại* | *162* | *103* | *34* | đạt |

- **Người đứng sát** (ghi chú `neighbour`, mục tiêu ≥ 20): 143 cảnh báo PPE, 36 clip. Chỉ 8 ca được ghi rõ là người bên cạnh ăn mặc ngược lại (7 thật, 1 giả); các ca khác có thể cũng vậy nhưng không được ghi, nên đừng đọc 8 là tổng số.
- **Gục xuống giường hoặc sofa: chỉ 4 báo thật**, đều từ GMDCSA24. Quá ít để kết luận riêng. Nằm, ngồi hoặc nhảy lên giường, sofa có chủ ý: 21 báo giả.

## Nguồn

| Nguồn | Clip | Cảnh báo | Giấy phép |
|---|---:|---:|---|
| [CAUCAFall](https://data.mendeley.com/datasets/7w7fccy7ky/5): 10 người, một phòng | 100 | 75 ngã | CC BY 4.0 |
| [UR Fall Detection](https://fenix.ur.edu.pl/~mkepski/ds/uf.html), camera 0, nửa ảnh màu 320×240 | 70 | 45 ngã | CC BY-NC-SA 4.0, chỉ học thuật phi thương mại |
| [GMDCSA24](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos), clip 21–30 mỗi người | 40 | 38 ngã (20 %) | MIT |
| [Mixkit](https://mixkit.co) | 77 | 32 ngã, 156 PPE | 23 clip Free, **54 clip Restricted** ([từng clip](mixkit_licences.csv)) |
| [NASA Kennedy](https://images.nasa.gov), 7 video cắt thành 21 cảnh | 21 | 143 PPE | tư liệu NASA, nói chung không có bản quyền ở Mỹ |

URL, dung lượng và SHA-256 của 385 tệp (1,88 GB) nằm trong [`sources.csv`](sources.csv). Video chỉ ở `cache/`, không vào repo.

## Cách gán nhãn

- **Ngã.** `real`: đang ngã, nằm hoặc ngồi trên sàn do ngã, hoặc gục xuống giường/sofa (ghi `bed`), kể cả ngã bắt đầu trong 1,5 giây sau cảnh báo. `false`: chủ ý ngồi, nằm, cúi, quỳ, tập thể dục, nhảy lên giường.
- **Mũ, áo.** Xét người mà hộp ôm khít. `real`: thật sự không có món đó. `false`: có đội/mặc.
- **Tự quy ước thêm.** Áo gi-lê tối màu có dải phản quang tính là có áo. Dây đai an toàn không phải áo. Áo khoác xám, xanh hoặc tối có dải phản quang: `ambiguous`. Mũ vải nhìn rõ: `real`. Mũ tối bị mờ, chỉ thấy chân, mất đỉnh đầu, mặt nạ hàn che mũ: `ambiguous`. Hộp ôm đều hai người: `ambiguous`, ghi `two people`.

## Độ tin cậy của nhãn

**Lần hai** ([`relabel.csv`](relabel.csv), 88 cảnh báo xáo trộn): khớp 87/88. Ngã 39/40, mũ 24/24, áo 24/24. Ca lệch là `fall-gm3x25-00024-1`: lần đầu "chủ ý nằm xuống giường" (`false`), lần hai "gục xuống giường" (`real`). Nhãn chính giữ theo lần đầu.

**So với nhãn của nơi phát hành** (chỉ mở sau khi gán xong; CAUCAFall, UR Fall, GMDCSA24): trong 154 cảnh báo có nhãn rõ, 152 khớp. Không sửa nhãn nào sau khi so.

| Cảnh báo | Nơi phát hành | Ở đây | Lý do |
|---|---|---|---|
| `fall-ca038-00018-1` | ngã | `false` | lúc báo còn ngồi trên ghế, khoảng 2 giây sau mới ngã, quá mốc 1,5 giây |
| `fall-gm3x25-00024-1` | ngã | `false` | xem ở trên; hai trong ba nguồn ý kiến nói là ngã |

Bốn ca `ambiguous` của UR Fall (người từ từ chống tay rồi nằm sấp) được nơi phát hành ghi là không ngã.

## Điểm yếu cần biết

1. **Một người gán, và là AI (Claude).** Hai lần gán cùng ngày trên cùng bộ ảnh, lần hai có thể còn nhớ lần đầu. 87/88 đo độ nhất quán, không đo độ đúng. Nên có người xem lại các ca `ambiguous` và hai ca lệch.
2. **Có lúc không mù hoàn toàn.** Trước khi đổi tên clip, đã thấy tên gốc của sáu clip UR Fall, trong đó `adl-31`, `adl-35`, `adl-38` là không ngã. Hai người trong ba clip này xuất hiện ở chín cảnh báo: năm `false`, bốn `ambiguous`. Đã thấy hoạt động "Kneel" cạnh một mã tệp CAUCAFall. Clip Mixkit và cảnh NASA được chọn theo tiêu đề và ảnh xem trước. Người gán cũng biết từ README của vòng 2 rằng mô hình ở vòng đó hay sai với người gục xuống giường và người đứng sát nhau.
3. **Các cảnh báo không độc lập.** Cảnh báo PPE chỉ đến từ 65 clip; 143 cái từ 20 cảnh NASA với ít nhóm người. Báo mũ và báo áo thường cùng một người, cùng lúc. Khoảng tin cậy nên tính theo clip.
4. **Ngã phần lớn là diễn**, trong ít phòng. GMDCSA24 cùng người và phòng với dữ liệu phát triển. Mixkit cho 28 báo giả nhưng chỉ 3 báo thật. Hãy báo kết quả theo từng nguồn.
5. **`fall-ca038-00018-1` nhạy với khung thứ hai.** Nhãn dừng ở 1,5 giây, còn cách xét của vòng 2 xem khung sau 2 giây, lúc cú ngã bắt đầu.

## Chạy lại

```
python get.py             # tải và kiểm SHA-256
python alerts.py run      # chạy hai demo trên CPU
python alerts.py collect  # ghi alerts.csv
python look.py OUT --kind fall|ppe [--sample N] [--seed S]   # ảnh để gán nhãn
python check.py           # số liệu trong README này
```

Lần hai dùng `--sample 40 --seed 71` (ngã) và `--sample 48 --seed 72` (PPE), rút cân bằng theo loại và nhãn nên có nhiều ca `ambiguous` hơn thực tế.

SHA-256, tính sau cùng:

```
92ae096acc16dd035822c848a1c5602f8272b224d4d117fb3515c7dea6c2cc9f  alerts.csv
a4bb1eb57212148b2ca592e0713b8de185ae762cea32636ad918381c938c4a8d  labels.csv
```
