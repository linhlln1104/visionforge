# Xét lại cảnh báo bằng mô hình thị giác ngôn ngữ · Thử khả thi

## Kết luận: Đạt nếu thay đổi

> Phần này là kết luận của vòng 2. Demo [`alert-review`](../../projects/alert-review/README.md) đã đổi quy tắc theo các điều kiện dưới đây (điều kiện 3: gục xuống giường nay luôn được giữ) và được chấm lại trên 489 cảnh báo mới ở **vòng 3** bên dưới.

Trên cảnh quay mới, Qwen3-VL-4B gạt **86/100 báo giả** và gạt nhầm **2/135 báo thật**, qua cả ba tiêu chí đã khoá trước. Cần cả câu hỏi mới lẫn mô hình lớn hơn: bản 2B với câu hỏi mới vẫn không đạt. Các điều kiện đi kèm:

1. **Phải dùng bản 4B.** Với cùng câu hỏi, bản 2B gạt nhầm ít nhất 17/135 báo thật ở mọi cấu hình đã thử.
2. **Cảnh báo ngã phải chờ thêm 2 giây** để xem khung thứ hai. Chỉ xem khung lúc báo thì gạt nhầm 17/135.
3. **Chưa dùng được nếu cần báo cả người gục xuống giường.** Cả 4 ca như vậy đều bị gạt. Chúng được gán `ambiguous` trước khi chạy mô hình vì cảnh báo nói "ngã xuống sàn". Nếu tính là báo thật thì gạt nhầm 6/139 và **không đạt**.
4. **2 báo thật bị gạt là đúng mức tối đa cho phép**, nên chỉ cần một ca `ambiguous` đã bị gạt hoá ra là thật thì kết quả thành không đạt. Ca đáng ngờ nhất là `ppe-mix23170-00022-1`. Khoảng tin cậy 95 % là 0,2–5,2 %, nên chưa chứng minh được tỷ lệ thật dưới 5 %. Cảnh báo bị gạt nên được xếp xuống mục riêng để xem lại, không nên xoá.
5. **Mũ bảo hiểm xe máy (3 cảnh báo) và vật bỏ quên (7 báo thật) có quá ít mẫu** để kết luận riêng.

![Các ca sai và bốn ca gục xuống giường](contact-mistakes.jpg)

*Mỗi ca hai ảnh: khung lúc báo, rồi ảnh cắt (PPE) hoặc khung 2 giây sau (ngã). Tám ca sai của vật bỏ quên không có ở đây vì ABODA không ghi giấy phép. Ba ca PPE sai (`ppe-mix23693-00021-2`, `ppe-mix31473-00049-1`, `ppe-mix47218-00021-1`) cũng không có vì clip gốc là Mixkit Restricted.*

## Vòng 2 · Kết quả trên cảnh quay mới

258 cảnh báo từ 123 clip: 135 thật, 100 giả, 23 không rõ (không tính vào tiêu chí). Cấu hình, câu hỏi và nhãn đã khoá trước lần chạy 4B duy nhất trên tập này.

| Cấu hình | Báo giả bị gạt | Báo thật bị gạt | Trong giới hạn (≤ 2) |
|---|---:|---:|---|
| **4B, khung đầy đủ + 2 giây sau (đã chọn)** | **86/100** (77,6–92,1 %) | **2/135** (0,2–5,2 %) | có |
| Đối chứng: ngưỡng chỉnh trên tập phát triển | 40/100 | 43/135 | không, nên không tính là đối thủ |
| Đối chứng chỉnh ngay trên tập mới (tham khảo) | 22/100 | 1/135 | có |
| 4B, chỉ khung lúc báo | 90/100 | 17/135 | không |
| 2B, khung đầy đủ + 2 giây sau, hỏi thẳng | 85/100 | 33/135 | không |
| 2B, khung đầy đủ + 2 giây sau, mô tả trước | 89/100 | 28/135 | không |

Các dòng phụ chỉ để so sánh. Bản 2B được chạy sau khi đã có kết luận. Mọi ngưỡng xác suất đều có trong [`results2.csv`](results2.csv); quyết định cho từng cảnh báo có trong [`decisions2.csv`](decisions2.csv).

| Loại cảnh báo | Báo giả bị gạt | Báo thật bị gạt | Đối chứng: giả / thật |
|---|---:|---:|---:|
| Ngã | 22/27 | 0/33 | 0/27 · 0/33 |
| Thiếu mũ bảo hộ | 19/20 | 1/22 | 10/20 · 11/22 |
| Thiếu áo phản quang | 26/26 | 1/71 | 12/26 · 25/71 |
| Không đội mũ bảo hiểm (xe máy) | 1/1 | 0/2 | 0/1 · 1/2 |
| Vật bỏ quên | 18/26 | 0/7 | 18/26 · 6/7 |

**Cảnh báo cùng clip giống nhau** nên khoảng tin cậy ở trên hơi lạc quan. Nếu mỗi clip chỉ lấy một cảnh báo cho mỗi loại và mỗi nhãn (tính thêm sau khi có kết luận): 56/63 báo giả, 1/84 báo thật.

**Thứ tự phương án vẫn ảnh hưởng.** Đảo thứ tự làm đổi câu trả lời ở 24/322 câu hỏi của 4B. Vì vậy chỉ gạt khi cả hai thứ tự cùng mâu thuẫn với cảnh báo.

### Đã xem từng câu trả lời sai

**Báo thật bị gạt (2)**

- `ppe-mix23693-00021-2`, áo: người trong hộp mặc sơ mi trắng, hộp chồng lên người bên cạnh mặc áo phản quang. Mô hình trả lời về người bên cạnh, với xác suất 1,0; ngưỡng xác suất không cứu được ca này. Lỗi *nhầm người khi đứng sát nhau*.
- `ppe-mix31473-00049-1`, mũ: người nhỏ và tối, đội mũ lưỡi trai xanh, bị nhìn thành mũ bảo hộ (xác suất 0,83). Lỗi *vật nhỏ, thiếu sáng*.

**Báo giả còn giữ (14)**: đều sai về phía an toàn.

- Ngã (5): ba ca chống đẩy, hai ca chủ động ngồi xuống sàn. Tư thế không cho biết chủ ý.
- Mũ (1): bàn tay che mũ bảo hộ trắng nên bị nhìn thành mũ mềm.
- Vật bỏ quên (8): năm ca là bậc thang hoặc chân cột sau khi ánh sáng đổi, một ca chân ghế trên nền tối, hai ca hộp nằm trên bóng đổ ngay cạnh túi thật.

**Không rõ nhưng bị gạt (6/23)**: bốn ca gục xuống giường, một hộp chứa hai người (`ppe-mix23170-00022-1`: người đứng trước không có áo phản quang, người sau có; cùng kiểu lỗi nhầm người ở trên), một mũ cam không rõ loại (`ppe-zen6-00059-1`).

Ảnh cảnh báo mới kèm nhãn và quyết định (`X` là sai): [ngã](contact-fall.jpg) đủ 64 ca, [PPE](contact-ppe.jpg) 49/158 ca, [mũ bảo hiểm xe máy](contact-helmet.jpg) 1/3 ca. Các ca còn lại lấy từ clip Mixkit Restricted nên không đưa ảnh vào repo; quyết định cho mọi ca vẫn có trong [`decisions2.csv`](decisions2.csv). Tấm của vật bỏ quên chỉ nằm ở `cache/contact-object.jpg`.

### Kiểm tra nhãn

- Người gán nhãn là AI (Claude), không phải người. **Nên có người xem nhanh ba tấm ảnh trên.**
- Gán lại lần hai, xáo thứ tự và giấu nhãn cũ: tập phát triển khớp 36/36, tập mới khớp 48/48 (19 thật, 17 giả, 12 không rõ). Không sửa nhãn nào. Đây là cùng một người gán trong cùng ngày, một phần ảnh vừa xem chưa đầy một giờ trước, nên chỉ cho thấy nhãn nhất quán, không chứng minh nhãn đúng. Riêng tập phát triển, người gán đã đọc nhãn vòng 1 từ trước.
- Nhãn ngã khớp với thư mục "Fall"/"ADL" của GMDCSA24: cả 33 ca thật nằm trong clip "Fall".

### Thời gian

Đo khi máy đang chạy nhiều chương trình khác, nên chỉ là cỡ độ lớn. Một câu hỏi gồm cả hai thứ tự phương án; cảnh báo ngã cần hai câu, các loại khác một câu.

| Nơi chạy | Mô hình | Mỗi câu hỏi | Bộ nhớ |
|---|---|---:|---:|
| RTX 5070 Ti, bfloat16 | 4B | khoảng 0,55 s | 8,7 GiB VRAM |
| RTX 5070 Ti, bfloat16 | 2B | khoảng 0,4 s | 4,3 GiB VRAM |
| CPU i5-14600K, float32 | 4B | 90–150 s | khoảng 18 GB RAM |
| CPU i5-14600K, float32 | 2B | 49–57 s | không đo |

CPU chỉ đo 5 cảnh báo (6 câu hỏi, 12 lượt); câu trả lời của 4B trùng với GPU ở cả 12 lượt. Trên CPU, một cảnh báo ngã mất khoảng 3,5 phút, nên thực tế cần GPU.

### Giới hạn

- Ngã là cảnh dàn dựng: 4 người, vài căn phòng, camera ngang tầm người. Chưa thử camera trần, ban đêm hay người cao tuổi thật.
- PPE phần lớn là phim stock, hình rõ và đủ sáng. Nhiều báo "thiếu áo" đúng là người ở văn phòng hoặc phòng sạch, dễ hơn công trường thật.
- Demo chạy với cấu hình `loose` để có đủ báo giả. Ở cấu hình mặc định, tỷ lệ báo giả thấp hơn nên lợi ích cũng nhỏ hơn.
- Bộ lọc chỉ bỏ bớt cảnh báo, không tìm lại được sự kiện mà demo đã bỏ sót.

### Nguồn và giấy phép

Từng tệp có kích thước, SHA-256 và đường dẫn trong [`sources.csv`](sources.csv).

| Nguồn | Dùng cho | Giấy phép |
|---|---|---|
| [GMDCSA24](https://github.com/ekramalam/GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos), commit `5abac769` | ngã | MIT; DOI 10.5281/zenodo.12921216 |
| [Zenodo 839674](https://zenodo.org/records/839674) | PPE | CC BY 4.0 |
| [Mixkit](https://mixkit.co/), 65 clip | PPE, xe máy | 23 clip *Stock Video Free License*, 42 clip *Restricted License* (chỉ cho mục đích cá nhân) |
| [ABODA](https://github.com/kevinlin311tw/ABODA), commit `08284de8` | vật bỏ quên | **không ghi giấy phép**: chỉ chấm trên máy, không đưa ảnh vào repo |
| CAVIAR | phát triển | Creative Commons BY-SA, trang gốc không ghi phiên bản |
| Clip aikido | phát triển | CC BY-SA 4.0 |
| Qwen3-VL-2B/4B-Instruct | mô hình | Apache-2.0, phiên bản ghim trong `fetch.py` |

Các tấm ảnh trong thư mục này chỉ dùng clip Mixkit *Stock Video Free License*. Giấy phép của từng clip Mixkit có cảnh báo nằm trong [`mixkit_licences.csv`](mixkit_licences.csv).

### Chạy lại

Chạy trong thư mục này. `cache/env` là môi trường riêng có transformers 5.27.1; `PY` là Python của repo.

```bash
PY=../../.venv/Scripts/python.exe
$PY fetch.py                      # video và mô hình
$PY generate.py --fresh           # chạy các demo
$PY collect.py --fresh            # alerts_fresh.csv
$PY pictures.py --fresh           # ảnh cho mô hình
cache/env/Scripts/python.exe ask.py 4b fresh --variants full late --styles direct
$PY score2.py                     # bảng kết quả, PASS hoặc FAIL
$PY contact.py                    # các tấm ảnh
```

`ask.py` bỏ qua câu đã có trong `answers2_4b_fresh.csv`; muốn hỏi lại từ đầu thì chuyển tệp đó đi chỗ khác. Chỉ chấm lại thì cần mỗi `score2.py`.

### Nếu làm thành demo

- **Mô hình:** Qwen3-VL-4B, khoảng 9 GB VRAM. transformers 5 chưa có trong `.venv` của repo.
- **Clip mẫu:** GMDCSA24 (MIT) cho ngã, Zenodo 839674 (CC BY 4.0) cho PPE. Vật bỏ quên cần clip khác có giấy phép.
- **Việc cần thêm:** với PPE, cắt hoặc làm mờ người bên cạnh rồi thử lại trên cảnh quay mới khác; quyết định có coi gục xuống giường là ngã hay không.

---

## Vòng 2 · Quy tắc khoá trước khi chạy mô hình trên cảnh báo mới

Phần này được viết sau khi thử trên tập phát triển, trước khi gán nhãn tập mới và trước khi mô hình thấy cảnh báo mới nào.

**Tập phát triển.** Toàn bộ 109 cảnh báo của vòng 1 (36 thật, 69 giả, 4 không rõ). Tập chấm cũ của vòng 1 đã bị nhìn thấy nên chỉ còn dùng để phát triển.

**Tập chấm mới.** Cảnh quay chưa ai trong thử nghiệm này xem, kê trong [`fresh.py`](fresh.py): GMDCSA24 (người ngã và sinh hoạt trong nhà, 20 clip đầu của mỗi người theo thứ tự xáo trộn), ABODA (vật bỏ quên), clip công trường và xe máy của Mixkit, clip công trường Zenodo 839674. Tên clip được đánh số lại để người gán nhãn không thấy nhãn "Fall"/"ADL" của nhà phát hành. Các demo chạy với cấu hình `loose` của vòng 1, cùng cách khử trùng lặp và giới hạn 8 cảnh báo mỗi clip.

**Nhãn mới.** Gán từ bảy thời điểm quanh cảnh báo, trước khi chạy mô hình. *Ngã*: `real` khi người đang ngã xuống hoặc đã nằm, ngồi bệt trên sàn vì ngã; chủ động ngồi hay nằm xuống sàn, giường, ghế là `false`. *Vật bỏ quên*: `real` khi trong hộp có đồ vật và chủ đã rời đi; đồ đang có người cầm, đứng sát, đồ đạc cố định hay nền trống là `false`. *Mũ, áo, mũ bảo hiểm*: theo thứ thực sự đang mặc; áo khoác phản quang tính là có áo. Không quyết được thì `ambiguous`, không tính vào tiêu chí. Gán lại lần hai với số thứ tự xáo trộn, không nhìn nhãn lần một.

**Nhãn đã khoá trước khi chạy mô hình trên tập mới.** 258 cảnh báo: 135 đúng, 100 sai, 23 mơ hồ. `labels_fresh.csv` SHA-256 `af1e11c3b5b2481219031cb642eb6dc938fc0b70eb51e4af748705701cbd8409`, `alerts_fresh.csv` SHA-256 `107d668accce24c4fd427a4272440e4b988fa91a698031956f11b1d16eb2315a`. Quy ước thêm khi gán: chỉ thấy chân, tay hoặc bóng đen thì `ambiguous`; người đổ gục xuống giường (4 cảnh báo) là `ambiguous` vì cảnh báo nói "ngã xuống sàn"; ngã bắt đầu trong khoảng 1,5 giây sau cảnh báo vẫn tính `real`.

**Câu hỏi.** Mô hình không được biết có cảnh báo hay cảnh báo nói gì. Nó chỉ trả lời câu trắc nghiệm trung tính về thứ nhìn thấy (trên đầu có gì, tư thế nào, trong hộp có gì) trong [`questions.py`](questions.py), SHA-256 `c7f71dded0b7493b593d0319d0b8ed3a6c588452b1636203815d7792bd2fb96a`. Mã nguồn quyết định phương án nào mâu thuẫn với cảnh báo.

**Gạt cảnh báo** chỉ khi mọi câu trả lời đều mâu thuẫn với cảnh báo: thứ tự phương án xuôi và ngược, và với cảnh báo ngã thì cả khung lúc báo lẫn khung 2 giây sau. "Không thấy rõ" luôn giữ cảnh báo.

**Cấu hình đã chọn** bằng `score2.py --dev` ([`choice.json`](choice.json)): Qwen3-VL-4B, khung hình đầy đủ có hộp mảnh, thêm khung sau 2 giây cho cảnh báo ngã, hỏi thẳng, không thêm ngưỡng xác suất. Quy tắc chọn: trong các cấu hình gạt không quá 5 % và không quá 2 báo thật trên tập phát triển, lấy cấu hình gạt nhiều báo giả nhất. Trên tập phát triển: gạt 45/69 báo giả, 0/36 báo thật. Câu hỏi đã sửa một lần, chỉ dựa trên tập phát triển; bản đầu chỉ chạy với 2B và 109 cảnh báo cũ.

**Đối chứng.** Một ngưỡng trên một số đo của bộ phát hiện cho mỗi demo, chỉnh trên cùng 109 cảnh báo, ghi trong `choice.json`: gạt 13/69 báo giả, 1/36 báo thật. Nếu trên tập mới nó vượt giới hạn báo thật thì không tính là đối thủ. Kèm theo, để tham khảo, là ngưỡng tốt nhất khi được chỉnh ngay trên tập mới.

**Đạt** khi trên tập mới: gạt ít nhất một nửa báo giả; gạt không quá 5 % và không quá 2 báo thật; gạt nhiều báo giả hơn đối chứng hợp lệ. Mục tiêu cỡ mẫu là 30 báo thật và 30 báo giả, từ ít nhất 2 loại cảnh báo; kết quả đi kèm khoảng tin cậy nhị thức chính xác 95 %.

## Vòng 3 · Quy tắc khoá trước khi có tập chấm mới

Viết ngày 22/12/2026, khi tập chấm vòng 3 chưa làm xong và chưa ai ở phía demo nhìn thấy nó. Toàn bộ 315 cảnh báo ngã và PPE của vòng 1, vòng 2 nay là dữ liệu phát triển.

**Khác vòng 2:**

- Gục xuống giường hay ghế dài là ngã thật. "Nằm trên giường" không còn đủ để gạt cảnh báo.
- Khi người khác che hơn 2 % hộp, người đó bị tô xám và mô hình được hỏi thêm một lần. Không ai khớp hộp (IoU dưới 0,5) thì giữ cảnh báo.
- Một câu trả lời chỉ chống lại cảnh báo khi các phương án "không đúng" có tổng xác suất từ 0,9.
- Chỉ còn ngã, mũ bảo hộ và áo phản quang.

**Trên dữ liệu phát triển** (chỉnh trên chính nó, nên không phải bằng chứng): gạt 89/134 báo giả, 0/158 báo thật, 0/23 ca không rõ.

**Tập chấm:** do một tác tử khác dựng và gán nhãn trong `round3/`, không được chạy hay đọc kết quả của mô hình.

**Đạt** khi chạy một lần bằng [`check_demo.py`](check_demo.py): gạt ít nhất một nửa báo giả; gạt không quá 5 % và không quá 2 báo thật; không gạt ca gục xuống giường nào.

Mã đã khoá (SHA-256):

```
088d239e6078cb3ee3dd0a4777e0c11e408c191e8d65b13d53d6a440542e4010  logic.py
7f40b5db1c6d0d0a21cd4da26a0df85e4ecba0b41a33f37461423b8d3b85776f  vlm.py
8005b5ba2866c61996f342317cf4d8348bb699091268804bd5a6a64e6019dfc4  config.yaml
6ae21f205ef9cd823fc8225987b85a2d67318e6969e7a00fa4a714321394d2d9  config-ppe.yaml
9b9790a66063b8761366141dd181b88fa2df9fb8729969e9053b5489abbdf603  pipeline.py: mark, paint_out, Reviewer
```

**Chốt thêm trước khi chấm** (tập chấm đã xong, chưa mô hình nào chạy trên nó):

- Tập có 489 cảnh báo; `alerts.csv` 92ae096a…cc9f, `labels.csv` a4bb1eb5…4a8d (đủ băm trong [`round3/README.md`](round3/README.md)). Không video nào trùng với dữ liệu phát triển.
- Hai nhãn đáng ngờ, `fall-ca038-00018-1` và `fall-gm3x25-00024-1`, giữ là báo giả trong số chính. Nếu ca nào bị gạt, nêu thêm kết quả khi tính nó là ngã thật.
- Khoảng tin cậy tính theo clip, vì nhiều cảnh báo đến từ cùng một clip.

**Kết quả: lần chấm đầu không đạt vì lỗi trong mã chấm; sau khi sửa mã chấm thì đạt.**

| Loại | Báo giả bị gạt | Báo thật bị gạt, lần đầu | Báo thật bị gạt, sau khi sửa mã chấm |
|---|---:|---:|---:|
| Ngã | 33/83 (40 %) | **14/102** | 0/102 |
| Mũ bảo hộ | 54/58 (93 %) | 0/28 | 0/28 |
| Áo phản quang | 40/45 (89 %) | 0/134 | 0/134 |
| **Cộng** | **127/186 (68 %, khoảng 59–76 %)** | **14/264** | **0/264** |

- **Lỗi:** 36 cảnh báo ngã có clip hết trước mốc 2 giây. Khi đó demo xem khung cuối của clip, còn `check_demo.py` lại đưa cho mô hình đúng khung lúc báo. Cả 14 ca sai đều là UR Fall và đều thuộc nhóm này; xem bằng mắt thì đều là ngã thật, khung cuối thấy rõ người nằm trên sàn.
- **Cách sửa:** chỉ sửa `check_demo.py`, không sửa mã đã khoá, rồi chấm lại 36 cảnh báo đó. Chạy trọn demo thật trên 36 clip này và `ca038` cho kết quả giống hệt (37/37).
- **Mức tin cậy:** việc sửa diễn ra sau khi đã thấy kết quả, nên bằng chứng yếu hơn một lần chấm sạch. Trong lần đầu, ở các cảnh báo ngã có đủ 2 giây sau, 0/75 báo thật bị gạt.
- **0 không có nghĩa là không bao giờ:** 0 lỗi trên 141 clip có báo thật vẫn cho phép tới 2,6 % số clip bị sai (tin cậy 95 %); riêng ngã là 3,7 % (97 clip).
- **Riêng ngã, gạt chưa tới một nửa báo giả.** Ở 48/50 ca còn lại, mô hình trả lời "nằm trên giường", "nằm trên sàn" hoặc "ngồi trên sàn". Các câu trả lời đó không được phép gạt cảnh báo.
- **Giường:** cả 4 ca gục xuống giường đều được giữ, nhưng quá ít để kết luận.
- **Hai nhãn đáng ngờ:** `fall-gm3x25-00024-1` được giữ. `fall-ca038-00018-1` bị gạt; nếu tính là ngã thật thì có 1/265 báo thật bị gạt, vẫn trong mức cho phép. Ở clip này bộ phát hiện cũng không báo lại khi người đó ngã thật.
- **Ca không rõ:** 7/39 bị gạt (ngã 1, mũ 1, áo 5).

Số liệu: [`round3/result_locked.csv`](round3/result_locked.csv) (lần đầu), [`round3/result.csv`](round3/result.csv) (sau khi sửa), tính lại bằng `python score_round3.py round3/result.csv`.

## Vòng 1 · Quy tắc đã khoá trước khi chạy mô hình

Phần này được viết khi chưa có câu trả lời nào của mô hình.

**Đơn vị.** Một *cảnh báo* là một mệnh đề người trực phải kiểm tra. Sự kiện PPE thiếu hai món được tách thành hai cảnh báo. Lặp lại cùng mệnh đề trên cùng người hoặc vật chỉ tính một lần.

**Nhãn.** Gán tay từ các khung hình quanh thời điểm cảnh báo, trước khi mô hình chạy: `real` (mệnh đề đúng), `false` (mệnh đề sai), `ambiguous` (không quyết được bằng mắt). Nhóm `ambiguous` để riêng, không tính vào tiêu chí.

**Chia tập.** Theo cảnh quay, không theo khung. Mỗi clip CAVIAR, clip aikido, clip pin mặt trời và từng cảnh trong hai video mẫu là một cảnh. Xếp cảnh theo (số báo giả, số cảnh báo, tên) giảm dần; lần lượt đưa vào bên đang có ít báo giả của các demo đó hơn, hoà thì ít báo giả tổng hơn, rồi ít cảnh báo hơn, rồi vào tập chấm (`score.py`). Mọi clip CAVIAR dùng chung một camera, nên tập phát triển và tập chấm không độc lập về góc nhìn.

**Câu trả lời.** `real`, `false alarm` hoặc `unsure`. Chỉ `false alarm` mới gạt cảnh báo. Câu không đọc được thì giữ cảnh báo.

**Chọn cấu hình trên tập phát triển.** Ứng viên là (2B hoặc 4B) × (`full`, `crop`, `frames`) với câu hỏi gốc. Trong số cấu hình gạt không quá 5 % báo thật và không quá 2 sự kiện, chọn cấu hình gạt được nhiều báo giả nhất; hoà thì ít gạt nhầm hơn, rồi mô hình nhỏ hơn, rồi đầu vào đơn giản hơn. `overlay` (ảnh chụp có hộp đỏ và chữ của demo) chỉ để đo thiên lệch. Phép thử phụ: gạt khi xác suất token đầu của `false` không nhỏ hơn một ngưỡng chọn trên tập phát triển; kết luận dựa vào câu trả lời, không dựa vào phép thử phụ.

**Đối chứng.** Với từng demo, một ngưỡng tốt nhất trên một số đo của bộ phát hiện (độ tin cậy, thời lượng, chiều cao hộp, tỷ lệ phiếu), chọn trên tập phát triển với cùng giới hạn gạt nhầm. Thời lượng tính đến hết sự kiện, tức đối chứng được biết thêm tương lai.

**Đạt** khi trên tập chấm: gạt được ít nhất một nửa báo giả, gạt không quá 5 % và không quá 2 báo thật, và gạt được nhiều báo giả hơn đối chứng.

### Bổ sung trước khi chạy mô hình trên cảnh báo

Vẫn chưa có câu trả lời nào của mô hình về một cảnh báo.

- **Khử trùng lặp.** Camera CAVIAR đứng yên nên hai cảnh báo ngã chồng nhau (IoU > 0,3) trong 15 giây được tính một (video aikido cầm tay: 2 giây). Vật bỏ quên cùng chỗ tính một lần trong cả clip.
- **Người gán nhãn** là tác tử AI (Claude) viết thử nghiệm này, nhìn bằng mắt, không phải người. `labels.csv` được chốt ở SHA-256 `9abb4cba6e30ae8e8bc1386a7ea4c05650a273c92224a36221c055e4ccc30f32`.
- **Điều đã thấy khi chia tập.** Toàn bộ clip aikido (16 báo thật) rơi vào tập chấm; tập phát triển chỉ có 6 báo thật nên không được gạt nhầm cái nào. Đối chứng "thời lượng ngắn" sạch trên tập phát triển nhưng gạt 21/30 báo thật trên tập chấm. Vì so "gạt nhiều báo giả hơn" với một luật đã phá giới hạn là vô nghĩa, kết quả được báo theo cả hai cách đọc: theo chữ của quy tắc trên, và theo cách "đối chứng phá giới hạn thì không tính là đối thủ". Cách chia tập giữ nguyên.

## Vòng 1 · Kết quả (dừng giữa chừng, đã thay bằng vòng 2)

Mới chạy 259/1308 câu hỏi, chỉ bản 2B với khung đầy đủ. Trên phần tập chấm đã chạy, câu hỏi gốc gạt 1/30 báo giả và 6/19 báo thật ([`partial.csv`](partial.csv)). Mô hình thường mô tả đúng ảnh rồi kết luận ngược, vì câu hỏi có hai lớp phủ định. Chỉ đổi thứ tự hay cách viết đã làm đổi câu trả lời. Các cảnh báo này nay là dữ liệu phát triển của vòng 2.
