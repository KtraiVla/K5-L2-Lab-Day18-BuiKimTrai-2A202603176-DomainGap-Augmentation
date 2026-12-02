# Báo cáo Day 18

Mã số: 2A202603176
Link fork GitHub: https://github.com/KtraiVla/K5-L2-Lab-Day18-BuiKimTrai-2A202603176-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (local), CPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả đối chiếu với nhãn gán sẵn từ lệnh `python scripts/lab.py labels` như sau: tập `test_real` (24 ảnh, tổng `104 car` và `21 person`) giữ nguyên `124`, chỉnh `1`, thêm `0`, xóa `18` box; tập `real_train` (30 ảnh, tổng `135 car` và `14 person`) giữ nguyên `144`, chỉnh `1`, thêm `4`, xóa `32` box.

Lỗi phổ biến nhất ở nhãn gán sẵn là gán nhầm phần nắp ca-pô/bảng táp-lô phản chiếu ở mép dưới ảnh của chính xe gắn camera thành `car` (như ở `r019`, `r030`, `r045`, `r047`, `r050`, `r053`), gán nhầm người đang đi xe đạp trên vỉa hè thành `person` (hai người đi xe đạp bên phải trong `r011`), và bỏ sót một số vật thể rõ ở ảnh tập train (đã vẽ bổ sung xe tải ở `r053` và 3 người đi bộ ở `r058`, đồng thời chỉnh gọn box xe ở xa trên `r026`). Trường hợp khó quyết định là các vật thể ở rất xa hoặc đứng sát nhau dưới bóng râm (như nhóm xe/người ở `r028`, `r014`, `r058`): khó xác định chính xác ranh giới phần nhìn thấy và cần cân nhắc ngưỡng kích thước khoảng 12×12 px (người đứng mảnh có chiều rộng dưới 12 px nhưng chiều cao lớn nên diện tích vẫn ≥ 144 px²).

Lần rà cuối đã xóa box `car` tại `(40, 268, 308, 300)` ở `r060`, vì box này bao quanh nắp ca-pô của chính xe gắn camera. Sau khi xuất lại nhãn YOLO, cả hai baseline và tám thử nghiệm được train lại từ trọng số khởi tạo với cùng `seed: 0`. Toàn bộ số liệu bên dưới thuộc bộ nhãn đã sửa.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 39.5 | 62.2 | 16.9 | 76.2 |
| synth_only | 34.9 | 49.1 | 20.6 | 99.8 |

Model `synth_only` đạt `99.8` AP50 trên tập mô phỏng (`test_synth`) và `34.9` AP50 trên ảnh thật (`test_real`), tạo ra domain gap **64.9 điểm AP50**. Theo dự đoán ở ngưỡng tin cậy 0.25 và [results/synth_only_misses.jpg](results/synth_only_misses.jpg), ảnh `r028` bỏ sót 13 vật (9 `car`, 4 `person`) trong bãi đỗ/lề đường có nhiều vật thể sát nhau; ảnh `r020` bỏ sót 10 vật và ảnh `r011` bỏ sót 7 vật. Khác biệt rõ giữa hai miền dữ liệu (xem [results/synth_only_batch.jpg](results/synth_only_batch.jpg) và [results/test_labels.jpg](results/test_labels.jpg)) là tập CARLA có `224/448` ảnh ban đêm, `224/448` ảnh mưa và `112/448` ảnh sương mù, với bề mặt đồ họa mịn; ảnh thật chủ yếu chụp ban ngày, có bóng cây tương phản gắt, xe đậu chồng chéo và người đi bộ ở xa.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong cả 8 lượt thử (`thu1`–`thu8`), mình giữ cố định `iterations: 400`, `imgsz: 480`, `freeze: 10`, `seed: 0`. Ở các lượt `thu1`–`thu4` và `thu6`–`thu8`, ảnh mô phỏng được lấy ngẫu nhiên từ toàn bộ 448 ảnh CARLA (mức `200` ảnh ở `thu1` gồm 100 đêm, 95 mưa, 49 sương; mức `100` ảnh ở các lượt còn lại gồm 54 đêm, 46 mưa, 29 sương và có đủ 4 bản đồ nhưng chưa đồng đều: `Town03: 20`, `Town04: 38`, `Town05: 21`, `Town10HD: 21`). Ở `thu5`, mình thử lọc điều kiện `night: 0, rain: 0` còn 112 ảnh ban ngày trời quang rồi lấy 100 ảnh.

- **Lượt 1 (`thu1`, `30+200+0`):**
  - *Giả thuyết:* Bổ sung 200 ảnh synthetic vào 30 ảnh thật giúp model có thêm mẫu `car`/`person` để tăng AP50 thật so với `real_only`.
  - *Thay đổi:* Đặt `real: 1`, `synth.count: 200`, chưa dùng augmentation.
  - *Kết quả:* AP50 thật đạt **`44.4`** (`car: 64.1`, `person: 24.7`, Recall `53.6`, Precision `77.0`), chênh `+4.9` điểm so với `real_only`. Trên [results/thu1_misses.jpg](results/thu1_misses.jpg), `r028` còn sót 12 vật, `r020` sót 6 vật và `r015` sót 4 vật.
  - *Quyết định:* Tiếp tục kiểm tra ảnh hưởng của số lượng synthetic bằng cấu hình 100 ảnh ở `thu2`.
- **Lượt 2 (`thu2`, `30+100+0`):**
  - *Giả thuyết:* Giảm số ảnh synthetic xuống `100` giúp cân bằng hơn với 30 ảnh thật, giảm áp đảo của miền mô phỏng.
  - *Thay đổi:* Giảm `synth.count` từ `200` xuống `100`.
  - *Kết quả:* AP50 thật đạt **`48.3`** (`car: 66.4`, `person: 30.2`, Recall `56.8`, Precision `75.5`), chênh `+3.9` điểm so với `thu1`. Trên [results/thu2_batch.jpg](results/thu2_batch.jpg), ảnh và box giữ dạng gốc; trên [results/thu2_misses.jpg](results/thu2_misses.jpg), `r028` còn sót 13 vật.
  - *Quyết định:* Giữ cấu hình trộn `30+100` làm đối chứng cho `fliplr` ở `thu3`.
- **Lượt 3 (`thu3`, `30+100+0`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Lật ngang ngẫu nhiên giúp model học thêm hướng nhìn đối xứng của xe và người bên lề đường mà không làm biến dạng màu sắc hay kết cấu ảnh thật.
  - *Thay đổi:* Từ `thu2`, bật `augment: {"fliplr": 0.5}`.
  - *Kết quả:* AP50 thật đạt **`56.1`** (`car: 72.4`, `person: 39.7`, Recall `58.4`, Precision `78.5`), chênh `+7.8` điểm so với `thu2`. Trên [results/thu3_batch.jpg](results/thu3_batch.jpg), ảnh lật ngang và box đi theo vật thể; [results/thu3_misses.jpg](results/thu3_misses.jpg) cho thấy `r028` còn sót 10 vật.
  - *Quyết định:* Dùng `thu2` làm đối chứng riêng cho mosaic ở `thu4`, và dùng `thu3` làm đối chứng cho các lượt mở rộng.
- **Lượt 4 (`thu4`, `30+100+0`, `augment.mosaic: 0.5`):**
  - *Giả thuyết:* Ghép 4 ảnh bằng `mosaic` có thể giúp model quen với nhiều tỷ lệ vật thể nhỏ hơn trong cùng khung hình.
  - *Thay đổi:* Từ `thu2`, bật `augment: {"mosaic": 0.5}`.
  - *Kết quả:* AP50 thật đạt **`46.9`** (`car: 65.6`, `person: 28.3`, Recall `56.8`, Precision `69.6`), chênh `-1.4` điểm so với `thu2`. Trên [results/thu4_batch.jpg](results/thu4_batch.jpg), một số ảnh mosaic có đường nối giữa các cảnh và box bị cắt sát biên. Đây có thể là một yếu tố ảnh hưởng kết quả, nhưng một lượt chạy chưa tách được nguyên nhân của chênh lệch AP50.
  - *Quyết định:* Tiếp tục xét bộ lọc thời tiết trên nền `thu3` ở `thu5`.
- **Lượt 5 (`thu5`, `30+100+0`, lọc `synth.night: 0, synth.rain: 0`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Vì ảnh thật toàn bộ chụp ban ngày trời quang, lọc bỏ ảnh đêm và mưa sẽ giảm domain gap ánh sáng so với `thu3`.
  - *Thay đổi:* Từ `thu3`, thêm bộ lọc `"night": 0, "rain": 0` khi chọn 100 ảnh synthetic.
  - *Kết quả:* AP50 thật đạt **`46.4`** (`car: 71.7`, `person: 21.1`, Recall `58.4`, Precision `76.8`), chênh `-9.7` điểm so với `thu3`. [results/thu5_batch.jpg](results/thu5_batch.jpg) và `datasets/thu5/train.txt` cho thấy nhóm đã lọc gồm `71` ảnh `Town10HD`, `22` ảnh `Town03`, `7` ảnh `Town05` và không có `Town04`. Lọc ánh sáng đồng thời làm thay đổi phân bố bối cảnh nên chưa thể quy chênh lệch hoàn toàn cho ngày/đêm hay mưa. Trên [results/thu5_misses.jpg](results/thu5_misses.jpg), `r028` còn sót 12 vật.
  - *Quyết định:* So sánh tiếp với biến đổi phong cách FDA trên nhóm synthetic không lọc, ở `thu6`.
- **Lượt 6 (`thu6`, `30+100+130`, `offline: {copies: 1, apply_to: "all", style: "fda"}`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Dùng `fda` mượn phổ biên độ tần số thấp từ `real_train` giúp màu sắc/ánh sáng ảnh mô phỏng tiệm cận ảnh thật.
  - *Thay đổi:* Từ `thu3`, thêm `offline` với `copies: 1`, `apply_to: "all"`, `style: "fda"`.
  - *Kết quả:* AP50 thật đạt **`40.6`** (`car: 65.6`, `person: 15.6`, Recall `56.8`, Precision `68.3`), chênh `-15.5` điểm so với `thu3`. [results/thu6_augmented.jpg](results/thu6_augmented.jpg) và [results/thu6_batch.jpg](results/thu6_batch.jpg) minh họa các quầng màu/ánh sáng sau FDA. Cấu hình cũng thêm 130 bản sao vào train, nên tác động đo được bao gồm cả đổi phong cách và thay đổi số ảnh.
  - *Quyết định:* So sánh tiếp với dán người vào bản sao ảnh thật trên nền `thu3`, ở `thu7`.
- **Lượt 7 (`thu7`, `30+100+30`, `offline: {copies: 1, apply_to: "real", paste_person: 2}`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Tập `real_train` chỉ có 14 nhãn `person`; dán thêm người cắt từ simulator lên bản sao ảnh thật giúp tăng mẫu `person` trên nền đường thật và nâng tỷ lệ ảnh thật từ `30/130` lên `60/160`.
  - *Thay đổi:* Từ `thu3`, thêm `offline` với `copies: 1`, `apply_to: "real"`, `paste_person: 2`.
  - *Kết quả:* AP50 thật đạt **`50.2`** (`car: 67.1`, `person: 33.3`, Recall `60.0`, Precision `74.3`), chênh `-5.9` điểm so với `thu3`; AP50 synth đạt `100.0`. [results/thu7_augmented.jpg](results/thu7_augmented.jpg) và [results/thu7_batch.jpg](results/thu7_batch.jpg) minh họa người simulator được dán vào bản sao ảnh thật, với khác biệt viền/ánh sáng có thể nhìn thấy. Trên [results/thu7_misses.jpg](results/thu7_misses.jpg), `r028` còn sót 2 `person`. Cấu hình đồng thời thêm bản sao ảnh thật nên chưa tách riêng tác động của dán người và tăng tỷ lệ ảnh thật.
  - *Quyết định:* Đánh giá thêm tổ hợp lặp ảnh thật và co giãn tỷ lệ ở `thu8`.
- **Lượt 8 (`thu8`, `60+100+0`, `real: 2`, `augment: {fliplr: 0.5, scale: 0.2}`):**
  - *Giả thuyết:* Lặp 2 lần 30 ảnh thật sạch (`60` ảnh thật + `100` ảnh synth) kèm `fliplr: 0.5` và `scale: 0.2` giúp học vật thể đa tỷ lệ mà không tạo nhiễu biên.
  - *Thay đổi:* Từ `thu3`, tăng `real: 2` và thêm `scale: 0.2`.
  - *Kết quả:* AP50 thật đạt **`49.5`** (`car: 67.9`, `person: 31.1`, Recall `58.4`, Precision `70.2`), chênh `-6.6` điểm so với `thu3`. [results/thu8_batch.jpg](results/thu8_batch.jpg) minh họa co giãn tỷ lệ cùng viền xám và box tương ứng. Vì thay đồng thời `real: 2` và `scale: 0.2`, kết quả chỉ cho biết hiệu quả của tổ hợp này, chưa cho biết tác động riêng của từng yếu tố.
  - *Quyết định:* Đối chiếu toàn bộ bảng kết quả mới và chọn cấu hình có AP50 thật cao nhất ở mục 4.

## 4. Kết quả và kết luận

> Bảng từ `python scripts/lab.py compare`, dùng bộ nhãn sau khi sửa `r060`.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 39.5 | 62.2 | 16.9 | 51.2 | 68.8 | 76.2 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.9 | 49.1 | 20.6 | 32.8 | 87.2 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 56.1 | 72.4 | 39.7 | 58.4 | 78.5 | 99.8 |
| thu7 | 30+100+30 | 400 | 480 | 10 | 50.2 | 67.1 | 33.3 | 60.0 | 74.3 | 100.0 |
| thu8 | 60+100+0 | 400 | 480 | 10 | 49.5 | 67.9 | 31.1 | 58.4 | 70.2 | 99.8 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.3 | 66.4 | 30.2 | 56.8 | 75.5 | 100.0 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 46.9 | 65.6 | 28.3 | 56.8 | 69.6 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 46.4 | 71.7 | 21.1 | 58.4 | 76.8 | 99.6 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 44.4 | 64.1 | 24.7 | 53.6 | 77.0 | 99.8 |
| thu6 | 30+100+130 | 400 | 480 | 10 | 40.6 | 65.6 | 15.6 | 56.8 | 68.3 | 97.4 |

Cấu hình được chọn theo AP50 thật cao nhất là **`thu3`**, với `{"real": 1, "synth": {"count": 100}, "augment": {"fliplr": 0.5}, "offline": {}}`. Sau khi sửa nhãn `r060` và train lại, cấu hình này đạt **`56.1` AP50 thật**, so với **`39.5`** của `real_only`, chênh **+16.6 điểm AP50**. AP50 `car` thay đổi từ `62.2` thành `72.4`; AP50 `person` từ `16.9` thành `39.7`. Ở ngưỡng tin cậy 0.25, cấu hình chọn tìm đúng `7/21` người (Recall person `33.3%`), nên phát hiện người đi bộ vẫn là điểm cần cải thiện.

Giới hạn của bằng chứng là tập `test_real` chỉ có **24 ảnh** (`104 car`, `21 person`) và được dùng để so cả 10 cấu hình/lượt chạy lại với cùng `seed: 0`. Việc chọn cấu hình trên cùng tập nhỏ có thể thiên về đặc thù của tập này; kết quả có thể đổi theo seed hoặc nhóm synthetic được lấy. Các cấu hình mở rộng có thêm bản sao, đổi tỷ lệ nguồn ảnh hoặc đổi nhiều yếu tố nên không tách hết nguyên nhân của chênh lệch. Mức cải thiện ở đây chưa chứng minh mức cải thiện trên tập riêng của Coach.
