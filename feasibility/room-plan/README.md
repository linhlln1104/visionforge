# Mặt bằng phòng từ video điện thoại · Thử khả thi

**Không đạt.** Trên bốn phòng chấm, quy tắc đã khóa chỉ tìm được 6/24 tường chính (cần 80%). Khâu ghép dùng để chấm có lỗi, nhưng sau khi sửa vẫn chỉ được 12/24 tường, và những tường tìm được sai trung vị 26,4%. Cho trước một độ dài thật cũng không cứu được.

![Mặt bằng theo lần chấm đã khóa](plans.png)

## Kết quả trên bốn phòng chấm

| Cách | Lần chấm | Tường tìm được | Sai số tường (trung vị) | Khi biết một độ dài | Diện tích trong 15% |
|---|---|---:|---:|---:|---:|
| Dựng tường | đã khóa | 6/24 | 12,2% trên 6 tường | 37,0% | 3/4 phòng |
| Hình chữ nhật bao | đã khóa | 5/24 | 15,0% trên 5 tường | 39,2% | 2/4 phòng |
| Dựng tường | sửa khâu ghép | 12/24 | 26,4% trên 12 tường | 34,0% | 3/4 phòng |
| Hình chữ nhật bao | sửa khâu ghép | 11/24 | 14,7% trên 11 tường | 19,4% | 2/4 phòng |

Diện tích đúng trong 15% ở 3/4 phòng là tiêu chí duy nhất đạt. Nó không có nghĩa là hình dạng đúng: phòng 422018 sai diện tích 1% nhưng chỉ khớp 1/6 tường, vì phần thiếu và phần thừa bù nhau.

### Lỗi của khâu ghép

Để chấm, mỗi đám mây điểm được đặt lên bản quét laser với tỷ lệ tự do từ 0,6 đến 1,5. Hàm điểm chỉ đếm phần *ước lượng* được phủ, nên thu nhỏ luôn có lợi. Ba phòng (466192, 422014, 466183) bị thu còn khoảng 0,55-0,6 và đặt sai chỗ, trong khi trần nhà chỉ lệch 3-8%. [rescore.py](rescore.py) giới hạn tỷ lệ trong 15% quanh tỷ số chiều cao trần. Lần chấm này viết **sau** khi đã thấy kết quả khóa, nên chỉ dùng để giải thích. Thuật toán, tham số và cách chia phòng không đổi.

![Sau khi sửa khâu ghép. Đỏ: tham chiếu, xanh: ước lượng, xám: hình chữ nhật bao](plans-rescored.png)

### Từng phòng, sau khi sửa khâu ghép

- **466192, phòng tắm hẹp.** Khớp 2/3 tường, sai 5%. Mất hẳn hốc phía dưới.
- **422014, phòng ngủ nhiều góc.** Khớp 5/9 tường, sai 46,7%. Góc trên bên trái bị lấp, phía dưới mọc thêm một khối.
- **422018, phòng khách.** Khớp 1/6 tường. Mất cả hai hốc, mặt bằng xoay lệch vài độ.
- **466183, phòng làm việc.** Khớp 4/6 tường, sai 31,8%. Mọc thêm một khối phía trên không có trong phòng.

Hai phòng phát triển khớp 8/8 tường, nhưng cả hai gần như là hình chữ nhật. Tham số chỉnh trên đó không áp dụng được cho phòng nhiều góc. Hai phòng là quá ít để chỉnh bảy tham số.

## Thời gian và bộ nhớ

RTX 5070 Ti, máy đang bận: 50 khung mất 16-37 giây, đỉnh 9,0 GB VRAM; 25 khung mất 10-16 giây, 6,9 GB. Nạp model 23-68 giây. Chưa đo CPU. [Số đo](timings.json).

## Muốn thử lại thì cần gì

Bỏ việc tự suy ra tường. Cho người dùng bấm góc phòng trên ảnh nhìn từ trên xuống của đám mây điểm, rồi nhập một độ dài. Đây là ý tưởng khác, cần tiêu chí và phòng chấm mới, vì bốn phòng này đã bị xem kết quả.

## Nguồn

- Dữ liệu: [ARKitScenes](https://github.com/apple/ARKitScenes) của Apple. LICENSE cho dùng, sửa và phân phối lại **phi thương mại**. Hai hình trên chỉ chứa vạch tường và điểm quét.
- Model: [facebook/map-anything-apache](https://huggingface.co/facebook/map-anything-apache), Apache 2.0, bản `00f9c24`. Không dùng bản CC BY-NC.
- Chưa có clip phòng nào được phép kèm vào repo kèm số đo thật.

## Chạy lại

```bash
cache/env/Scripts/python.exe score.py      # lần chấm đã khóa, khoảng 8 phút
cache/env/Scripts/python.exe rescore.py    # lần chấm chẩn đoán
```

Cần `cache/`, tạo bằng `fetch.py` rồi `infer.py 50 <phòng>`.

## Quy tắc chốt trước khi chấm

Viết trước lần chạy chấm đầu tiên. Bốn phòng chấm chưa được đưa qua phần dựng mặt bằng lúc viết mục này.

- **Chia tập theo phòng.** Phát triển: 466803 (phòng khách), 422813 (phòng tắm). Chấm: 466192 (phòng tắm), 422014 (phòng ngủ), 422018 (phòng khách), 466183 (phòng làm việc).
- **Đầu vào.** Chỉ khung hình RGB, mỗi giây một khung (khung khóa), tối đa 50 khung cách đều. Không dùng độ sâu LiDAR, tư thế ARKit hay thông số ống kính.
- **Tường tham chiếu.** Vạch bằng mắt trên điểm quét laser FARO rồi ép vào điểm (`reference.py`). Cửa đi và cửa sổ được khép ngang mặt tường. Hốc tường chạm sàn (hốc bên ống khói, hốc giữa tủ âm) được tính. Đồ gỗ âm tường cao tới trần tính là tường.
- **Tường chính** dài từ 1 m. Một tường chính được coi là tìm thấy khi có cạnh ước lượng lệch hướng không quá 15°, cách giữa tường không quá 0,4 m và phủ ít nhất nửa chiều dài. Ghép một–một.
- **Đạt:** không cho trước độ dài nào, trên bốn phòng chấm: trung vị sai số chiều dài tường (gộp mọi tường ghép được) không quá 10%, tìm được ít nhất 80% tường chính, sai số diện tích sàn không quá 15% ở ít nhất 3 trên 4 phòng.
- **Đạt nếu thay đổi:** các ngưỡng trên chỉ đạt khi người dùng cho một độ dài thật (tường tham chiếu dài nhất đã ghép được; tường đó bị loại khỏi điểm).
- **Đường cơ sở:** hình chữ nhật bao nhỏ nhất của cùng đám mây điểm, chỉnh trên cùng hai phòng phát triển.
