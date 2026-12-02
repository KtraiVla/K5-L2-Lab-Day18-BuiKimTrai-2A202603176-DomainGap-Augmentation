# Báo cáo Day 18

Mã số: 2A202603176
Link fork GitHub: https://github.com/KtraiVla/K5-L2L3-Lab-Day18-BuiKimTrai-2A202603176-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (local), CPU

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả đối chiếu với nhãn gán sẵn từ lệnh `python scripts/lab.py labels` như sau: tập `test_real` (24 ảnh, tổng `104 car` và `21 person`) giữ nguyên `124`, chỉnh `1`, thêm `0`, xóa `18` box; tập `real_train` (30 ảnh, tổng `136 car` và `14 person`) giữ nguyên `145`, chỉnh `1`, thêm `4`, xóa `31` box.

Lỗi phổ biến nhất ở nhãn gán sẵn là gán nhầm phần nắp ca-pô/bảng táp-lô phản chiếu ở mép dưới ảnh của chính xe gắn camera thành `car` (như ở `r019`, `r030`, `r045`, `r047`, `r050`, `r053`), gán nhầm người đang đi xe đạp trên vỉa hè thành `person` (hai người đi xe đạp bên phải trong `r011`), và bỏ sót một số vật thể rõ ở ảnh tập train (đã vẽ bổ sung xe tải ở `r053` và 3 người đi bộ ở `r058`, đồng thời chỉnh gọn box xe ở xa trên `r026`). Trường hợp khó quyết định là các vật thể ở rất xa hoặc đứng sát nhau dưới bóng râm (như nhóm xe/người ở `r028`, `r014`, `r058`): khó xác định chính xác ranh giới phần nhìn thấy và cần cân nhắc ngưỡng kích thước khoảng 12×12 px (người đứng mảnh có chiều rộng dưới 12 px nhưng chiều cao lớn nên diện tích vẫn ≥ 144 px²).

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 64.9

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 38.4 | 62.8 | 14.1 | 81.5 |
| synth_only | 34.9 | 49.1 | 20.6 | 99.8 |

Model `synth_only` đạt `99.8` AP50 trên tập mô phỏng (`test_synth`) nhưng chỉ đạt `34.9` AP50 trên ảnh thật (`test_real`), tạo ra domain gap là **64.9 điểm AP50** (`99.8 - 34.9`). Quan sát [results/synth_only_misses.jpg](results/synth_only_misses.jpg), ở ảnh `r028` model bỏ sót tới 13 vật (9 `car`, 4 `person`) tại bãi đỗ và lề đường có nhiều xe xếp sát nhau, đồng thời khung dự đoán vàng cho xe bán tải trắng ở gần bị lệch; ở `r020` model bỏ sót 10 `car` kích thước nhỏ ở hai bên ngã tư, và ở `r011` bỏ sót cả xe tải lớn lẫn các xe ở xa. Khác biệt rõ giữa hai miền dữ liệu (xem [results/synth_only_batch.jpg](results/synth_only_batch.jpg) và [results/test_labels.jpg](results/test_labels.jpg)) là tập synthetic từ CARLA có tỷ lệ lớn ảnh ban đêm (`224/448`), mưa phản chiếu mặt đường (`224/448`) và sương mù (`112/448`) với bề mặt đồ họa mịn, đường thưa vật thể; trong khi ảnh thật chủ yếu chụp ban ngày có bóng cây tương phản gắt, nhiều xe đậu chồng chéo và người đi bộ ở xa.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Trong cả 8 lượt thử (`thu1`–`thu8`), mình giữ cố định `iterations: 400`, `imgsz: 480`, `freeze: 10`, `seed: 0`. Ở các lượt `thu1`–`thu4` và `thu6`–`thu8`, ảnh mô phỏng được lấy ngẫu nhiên từ toàn bộ 448 ảnh CARLA (mức `200` ảnh ở `thu1` gồm 100 đêm, 95 mưa, 49 sương; mức `100` ảnh ở các lượt còn lại gồm 54 đêm, 46 mưa, 29 sương và phân bố đều qua cả 4 bản đồ `Town03`/`Town04`/`Town05`/`Town10HD`). Ở `thu5`, mình thử lọc điều kiện `night: 0, rain: 0` còn 112 ảnh ban ngày trời quang rồi lấy 100 ảnh.

- **Lượt 1 (`thu1`, `30+200+0`):**
  - *Giả thuyết:* Bổ sung 200 ảnh synthetic vào 30 ảnh thật giúp model có thêm mẫu `car`/`person` để tăng AP50 thật so với `real_only`.
  - *Thay đổi:* Đặt `real: 1`, `synth.count: 200`, chưa dùng augmentation.
  - *Kết quả:* AP50 thật tăng từ `38.4` lên `44.1` (`car: 66.0`, `person: 22.3`). Tuy nhiên trên [results/thu1_misses.jpg](results/thu1_misses.jpg), `r028` vẫn sót 12 vật và `r020`, `r015` sót 5 vật/ảnh.
  - *Quyết định:* Lượng ảnh synth gấp gần 7 lần ảnh thật làm lệch phân phối về miền mô phỏng, nên giảm `synth.count` xuống `100` ở lượt sau.
- **Lượt 2 (`thu2`, `30+100+0`):**
  - *Giả thuyết:* Giảm số ảnh synthetic xuống `100` giúp cân bằng hơn với 30 ảnh thật, giảm áp đảo của miền mô phỏng.
  - *Thay đổi:* Giảm `synth.count` từ `200` xuống `100`.
  - *Kết quả:* AP50 thật tăng từ `44.1` lên `48.4` (`car: 65.4`, `person` tăng mạnh lên `31.4`, Recall `56.8`, Precision `71.7`). Trên [results/thu2_batch.jpg](results/thu2_batch.jpg), ảnh và box giữ nguyên dạng gốc; trên [results/thu2_misses.jpg](results/thu2_misses.jpg), vẫn sót 13 vật ở `r028` và lệch box người ở `r024`.
  - *Quyết định:* Giữ tỷ lệ `30+100` và thử riêng augmentation đơn giản `fliplr` để tăng đa dạng hướng trái–phải.
- **Lượt 3 (`thu3`, `30+100+0`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Lật ngang ngẫu nhiên giúp model học thêm hướng nhìn đối xứng của xe và người bên lề đường mà không làm biến dạng màu sắc hay kết cấu ảnh thật.
  - *Thay đổi:* Từ `thu2`, bật `augment: {"fliplr": 0.5}`.
  - *Kết quả:* AP50 thật đạt **`54.2`** (`car: 71.9`, `person: 36.5`, Recall `57.6`, Precision `79.1`), tăng `+5.8` điểm so với `thu2`. Soi [results/thu3_batch.jpg](results/thu3_batch.jpg) (như `train-s-01-0056.jpg`, `r059.jpg`), ảnh lật ngang tự nhiên, vật thể rõ nét và bounding box lật khớp chính xác theo xe/người; trên [results/thu3_misses.jpg](results/thu3_misses.jpg), số vật sót ở `r028` giảm xuống còn `9`.
  - *Quyết định:* Thử thêm augmentation nâng cao (`mosaic`) trên nền `thu2` để đánh giá riêng tác động của việc ghép ảnh.
- **Lượt 4 (`thu4`, `30+100+0`, `augment.mosaic: 0.5`):**
  - *Giả thuyết:* Ghép 4 ảnh bằng `mosaic` có thể giúp model quen với nhiều tỷ lệ vật thể nhỏ hơn trong cùng khung hình.
  - *Thay đổi:* Từ `thu2`, bật `augment: {"mosaic": 0.5}`.
  - *Kết quả:* AP50 thật giảm xuống `47.1` (`car: 67.0`, `person: 27.2`). Quan sát [results/thu4_batch.jpg](results/thu4_batch.jpg) cho thấy một số ảnh ghép (`r046.jpg`, `train-s-01-0030.jpg`, `val-s-02-0004.jpg`) bị cắt ghép lặp biên và tạo ra các box hẹp sát mép ảnh (box `0` sát rìa trái ở `train-s-01-0030.jpg`, box `1` sát góc dưới phải ở `val-s-02-0004.jpg`), gây nhiễu khi dữ liệu thật ít.
  - *Quyết định:* Bỏ `mosaic`, quay lại nền tốt nhất `thu3` để thử chọn lọc ảnh synthetic theo điều kiện thời tiết.
- **Lượt 5 (`thu5`, `30+100+0`, lọc `synth.night: 0, synth.rain: 0`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Vì ảnh thật toàn bộ chụp ban ngày trời quang, lọc bỏ ảnh đêm và mưa sẽ giảm domain gap ánh sáng so với `thu3`.
  - *Thay đổi:* Từ `thu3`, thêm bộ lọc `"night": 0, "rain": 0` khi chọn 100 ảnh synthetic.
  - *Kết quả:* AP50 thật giảm xuống `45.4` (`car: 69.5`, `person` tụt từ `36.5` xuống `21.3`). Kiểm tra [results/thu5_batch.jpg](results/thu5_batch.jpg) (`train-s-03-0046.jpg`, `train-s-03-0064.jpg`, `train-s-03-0014.jpg`) và dữ liệu `datasets/thu5/train.txt` cho thấy khi lọc cứng `night=0, rain=0`, có tới `71/100` ảnh dồn vào một bản đồ `Town10HD` (`22` ở `Town03`, `7` ở `Town05`, `0` ở `Town04`), phần lớn lặp lại cùng bối cảnh xe buýt CARLA với 1 người đứng trước nên làm hẹp đa dạng cho lớp `person`; trên [results/thu5_misses.jpg](results/thu5_misses.jpg) `r028` lại tăng lên 12 vật sót.
  - *Quyết định:* Giữ lại 100 ảnh synth ngẫu nhiên đủ cả 4 bản đồ như `thu3`, và thử `offline` augmentation đổi phong cách (`style: "fda"`).
- **Lượt 6 (`thu6`, `30+100+130`, `offline: {copies: 1, apply_to: "all", style: "fda"}`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Dùng `fda` mượn phổ biên độ tần số thấp từ `real_train` giúp màu sắc/ánh sáng ảnh mô phỏng tiệm cận ảnh thật.
  - *Thay đổi:* Từ `thu3`, thêm `offline` với `copies: 1`, `apply_to: "all"`, `style: "fda"`.
  - *Kết quả:* AP50 thật giảm xuống `43.7` (`car: 66.0`, `person: 21.4`, Precision giảm xuống `68.6`). Soi [results/thu6_augmented.jpg](results/thu6_augmented.jpg) và [results/thu6_batch.jpg](results/thu6_batch.jpg) cho thấy `fda` tạo ra các quầng sáng màu gắt trên bầu trời, mặt đường và quanh người đi bộ (như `m062_c1.jpg`, `m076_c1.jpg`), làm nhiễu nhận diện đặc biệt ở lớp `person`.
  - *Quyết định:* Bỏ `fda`, thay bằng `offline` `paste_person` áp dụng riêng lên ảnh thật để tăng mẫu người đi bộ trong bối cảnh đường phố thật.
- **Lượt 7 (`thu7`, `30+100+30`, `offline: {copies: 1, apply_to: "real", paste_person: 2}`, `augment.fliplr: 0.5`):**
  - *Giả thuyết:* Tập `real_train` chỉ có 14 nhãn `person`; dán thêm người cắt từ simulator lên bản sao ảnh thật giúp tăng mẫu `person` trên nền đường thật và nâng tỷ lệ ảnh thật từ `30/130` lên `60/160`.
  - *Thay đổi:* Từ `thu3`, thêm `offline` với `copies: 1`, `apply_to: "real"`, `paste_person: 2`.
  - *Kết quả:* AP50 thật đạt **`50.0`** (`car: 66.6`, `person: 33.5`, `AP50 synth: 100.0`) và đạt **`Recall: 59.2`** — cao nhất trong các lượt đã chạy. Trên [results/thu7_augmented.jpg](results/thu7_augmented.jpg) (`r045`, `r055`) và [results/thu7_batch.jpg](results/thu7_batch.jpg) (`r058_c1.jpg`, `r063_c1.jpg`), người dán vào nền thật rõ nét theo phối cảnh, giúp số `person` sót ở `r028` trên [results/thu7_misses.jpg](results/thu7_misses.jpg) giảm xuống còn 2; tuy vậy người ghép từ CARLA có khác biệt viền/ánh sáng nhẹ khiến `Precision` giảm từ `79.1` xuống `70.5`.
  - *Quyết định:* Thử kết hợp tăng tỷ lệ ảnh thật sạch (`real: 2`) cùng `fliplr` và biến đổi tỷ lệ nhẹ `scale: 0.2` (tránh cắt mép như `mosaic` và tránh ghép vật thể nhân tạo).
- **Lượt 8 (`thu8`, `60+100+0`, `real: 2`, `augment: {fliplr: 0.5, scale: 0.2}`):**
  - *Giả thuyết:* Lặp 2 lần 30 ảnh thật sạch (`60` ảnh thật + `100` ảnh synth) kèm `fliplr: 0.5` và `scale: 0.2` giúp học vật thể đa tỷ lệ mà không tạo nhiễu biên.
  - *Thay đổi:* Từ `thu3`, tăng `real: 2` và thêm `scale: 0.2`.
  - *Kết quả:* AP50 thật đạt `49.6` (`car: 69.3`, `person: 30.0`, Recall `58.4`, Precision `73.7`). Trên [results/thu8_batch.jpg](results/thu8_batch.jpg) (`r066.jpg`, `r057.jpg`), vật thể và box co giãn sạch theo tỷ lệ kèm viền xám, không méo nhãn; tuy vậy kết quả vẫn chưa vượt qua cấu hình cân bằng đơn giản `thu3` (`54.2`).
  - *Quyết định:* Chốt chọn `thu3` (`30+100` + `fliplr: 0.5`) làm cấu hình tối ưu nhất.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 38.4 | 62.8 | 14.1 | 52.0 | 67.7 | 81.5 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.9 | 49.1 | 20.6 | 32.8 | 87.2 | 99.8 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 54.2 | 71.9 | 36.5 | 57.6 | 79.1 | 99.8 |
| thu7 | 30+100+30 | 400 | 480 | 10 | 50.0 | 66.6 | 33.5 | 59.2 | 70.5 | 100.0 |
| thu8 | 60+100+0 | 400 | 480 | 10 | 49.6 | 69.3 | 30.0 | 58.4 | 73.7 | 100.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 48.4 | 65.4 | 31.4 | 56.8 | 71.7 | 99.8 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 47.1 | 67.0 | 27.2 | 56.0 | 69.3 | 99.8 |
| thu5 | 30+100+0 | 400 | 480 | 10 | 45.4 | 69.5 | 21.3 | 56.8 | 76.3 | 99.4 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 44.1 | 66.0 | 22.3 | 53.6 | 67.7 | 99.8 |
| thu6 | 30+100+130 | 400 | 480 | 10 | 43.7 | 66.0 | 21.4 | 57.6 | 68.6 | 99.7 |

Cấu hình được chọn là **`thu3`** (`real: 1`, `synth.count: 100`, `augment.fliplr: 0.5`). So với baseline `real_only` (`38.4` AP50), `thu3` đạt **`54.2`** AP50 trên tập ảnh thật — **tăng +15.8 điểm AP50** (trong đó `car` tăng từ `62.8` lên `71.9`, `person` tăng từ `14.1` lên `36.5`, và giữ `99.8` AP50 trên ảnh mô phỏng).

Giới hạn của bằng chứng hiện tại là tập `test_real` chỉ gồm **24 ảnh thật** (`104 car`, `21 person`) và được dùng lặp lại cho toàn bộ 10 lần chạy (2 baseline và 8 cấu hình thử) với cùng `seed = 0`. Vì số mẫu `person` ít và việc chọn cấu hình tốt nhất diễn ra trực tiếp trên cùng một tập đánh giá nhỏ, mức cải thiện `+15.8` AP50 của `thu3` có thể mang một phần may mắn theo đặc thù của 24 ảnh này (hoặc theo nhóm 100 ảnh synthetic lấy ở `seed = 0`) và có thể dao động khi kiểm thử trên tập chấm riêng.
