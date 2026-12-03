# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO), dùng cho baseline và mọi vòng. Cấu hình: 50 epoch, ảnh 640, `freeze=23`.
- **Bộ test:** 30 ảnh từ 3 đoạn ghi (R04, R05, R06), 96 box: `car` 77, `truck` 9, `pedestrian` 10.
- **Cách tôi chọn 20 ảnh vòng 0:** tôi giữ nguyên danh sách của `al.py init --seed 42`. Danh sách trải đều trên 7 đoạn ghi của pool (2 đến 3 ảnh mỗi đoạn), nên tập train đầu có nhiều bối cảnh và ánh sáng khác nhau. Các đoạn này không trùng với đoạn của bộ test. Kết quả là 35 `car`, 4 `truck`, 5 `pedestrian`, tức là rất ít `truck` và `pedestrian`. Đây là điểm yếu của cách chọn ngẫu nhiên.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Giá nóc gắn liền thân xe thì tôi tính vào box. Thanh hoặc thang nhô ra xa thân xe thì không kéo box theo.
  - Pickup thùng hở thấp (kể cả có giá) là `car`. Pickup lắp thùng dụng cụ cao ngang cabin là `truck`.
  - Xe shuttle cỡ lớn có dãy cửa kính dọc thân thì tôi bỏ, không đổi thành `truck`.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.672 | 0.786 | 0.802 | 0.794 | 0.905 | 0.387 | 0.725 |
| round0 | 20 | 0.692 | 0.839 | 0.812 | 0.825 | 0.915 | 0.491 | 0.670 |
| round1 | 35 | 0.742 | 0.847 | 0.865 | 0.856 | 0.946 | 0.541 | 0.739 |
| round2 | 50 | 0.770 | 0.808 | 0.875 | 0.840 | 0.943 | 0.628 | 0.741 |

Tất cả được đo trên cùng 30 ảnh test (SHA-256 không đổi).

## 3. Từng vòng active learning

| Vòng | Đã duyệt / được chọn | Giữ / chỉnh / đổi lớp / thêm / xóa | Ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 43 / 22 / 1 / 8 / 9 | `d19_271`, `d19_177`: đường dài, xe đỗ ở xa rất nhỏ, nửa nắng nửa bóng cây. Tôi đoán vật nhỏ và ánh sáng loang làm độ tin cậy quanh 0,5. |
| round2 | 15 / 15 | 13 / 16 / 0 / 2 / 9 | `d19_129`: ngược sáng, tối, nhiều xe đỗ sát nhau nên model khó tách từng xe và phân vân `car`/`truck`. `d19_057`, `d19_061`: model không dự đoán box nào. |

Cả hai vòng tôi đều duyệt hết 15 ảnh model chọn. Ở vòng 1, model gợi ý nhiều box sai nên tôi phải sửa và xóa khá nhiều. Sang vòng 2, tôi vẫn xóa 9 box, chủ yếu là box thừa ở vùng xe xa.

## 4. Phân tích

- **So với baseline COCO:** mAP50 tăng đều từ 0,672 lên 0,770 sau 3 lượt train. Theo lớp: `car` 0,905 → 0,943, `truck` 0,387 → 0,628, `pedestrian` 0,725 → 0,741. Tuy vậy precision và F1 giảm nhẹ ở vòng 2 (F1 0,856 → 0,840), nên không phải chỉ số nào cũng tăng.
- **Lớp tăng nhiều nhất, kém nhất:** `truck` tăng nhiều nhất (+0,24). Tôi đoán vì guideline của tôi tách `truck` và `car` khác COCO (pickup là `car`, xe dịch vụ thùng cao là `truck`), nên train trên nhãn của mình chỉnh đúng ranh giới này. Dù vậy `truck` vẫn kém nhất vì tập train chỉ có 4, 6 và 1 box `truck` ở ba vòng. `pedestrian` giảm ở vòng 0 (0,670) rồi hồi lại, và `car` chỉ dao động nhẹ. Test chỉ có 10 `pedestrian`, nên chênh vài phần trăm tương đương một hoặc hai box.
- **Lỗi theo ID ảnh** (model vòng 2, conf ≥ 0,25):
  - **Nhận nhầm:** `d19_024` có 3 `truck`, model chỉ nhận đúng 1. Hai xe nhỏ còn lại bị đoán thành `car` dù vị trí đúng, nên vừa thành bỏ sót `truck` vừa thành `car` thừa. Tôi đoán xe quá nhỏ (cao 16 đến 24 px) nên không đủ chi tiết thùng hàng để phân biệt. Ngược lại `d19_070` (xe dịch vụ trắng) sai ở vòng 1 nhưng đúng ở vòng 2, vì xe này lớn hơn.
  - **Bỏ sót:** `d19_266` có 5 người đi bộ, model chỉ thấy 2. Tôi đoán vì họ nhỏ và đứng sát nhau, trong khi tập train chỉ có 4 đến 5 người mỗi vòng. `d19_042` cũng bỏ sót một người và một xe tải ở xa.
- **Ảnh model chọn so với ảnh tôi chọn ở vòng 0:** vòng 0 trải đều các đoạn ghi, còn model dồn vào một số đoạn (5 trong 15 ảnh vòng 1 từ R07). Ảnh model chọn thường là cảnh dài với nhiều xe xa, ngược sáng hoặc nửa bóng cây, loại ảnh tôi ít tự chọn nhưng lại cần chỉnh nhiều nhất. Model chọn theo độ bất định chứ không theo lớp còn thiếu, nên vòng 2 vẫn chỉ thêm 1 box `truck`.

## 5. Giới hạn

- **Bộ test nhỏ:** 30 ảnh từ 3 đoạn ghi, chỉ 9 `truck` và 10 `pedestrian`, nên chênh lệch nhỏ giữa các vòng chưa đủ kết luận. Mỗi vòng tôi chỉ chạy một lần, không đo được độ biến thiên giữa các lần train. Tôi cũng không có nhánh chọn ảnh ngẫu nhiên cùng số ảnh để đối chứng, nên chưa tách được lợi ích của active learning khỏi lợi ích của việc có thêm dữ liệu.
- **Điểm dừng:** tôi dừng ở vòng 2. Model đã chọn sẵn 15 ảnh cho vòng 3 nhưng tôi không làm vì vòng 3 không tính điểm. Nếu có thêm hai giờ, tôi sẽ chạy nhánh chọn ngẫu nhiên để so sánh, bổ sung ảnh `truck` và `pedestrian` có chủ đích, và lặp lại mỗi vòng với vài seed.
