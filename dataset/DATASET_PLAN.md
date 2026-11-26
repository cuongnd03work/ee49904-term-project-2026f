# KẾ HOẠCH XỬ LÝ VÀ SỬ DỤNG DATASET — BRIEF 2 (EXTENSION A)

**Môn học:** EE49904 AI-Native Networking (Fall 2026, KAIST)  
**Chủ đề:** Brief 2 — Split Inference · **Extension A:** Adaptive Split Policy  
**Thư mục dữ liệu gốc:** `../../dataset/` (`belgian4G_LTE/`, `beyondThroughput/`, `lumos5G/`)

---

## 1. MỤC TIÊU SỬ DỤNG DATASET TRONG DỰ ÁN

Hệ thống thực nghiệm của nhóm kết hợp **2 loại chuỗi băng thông (bandwidth traces)** để vừa kiểm soát được từng cơ chế điều khiển, vừa chứng minh tính tổng quát trên mạng không dây thực tế (theo đúng chuẩn của *Edgent* và *SPINN*):

1. **Synthetic Stress Traces (Chuỗi tổng hợp có kiểm soát):** Tách bạch từng hiệu ứng (*sụt băng thông đột ngột, dao động tuần hoàn, mất kết nối*) để đo chính xác **detection delay (Clause 4)**, **tần suất chuyển đổi / ping-pong**, và **ngưỡng kích hoạt fallback (Clause 5)**.
2. **Real-world Mobility Traces (Chuỗi đo thực tế từ 4 bộ dữ liệu đã tải):** Đánh giá chính sách thích ứng trên biến động mạng thật (*đi bộ, xe đạp, xe buýt, ô tô, tàu hỏa, 5G mmWave handover*) và kiểm chứng **khả năng tổng quát hóa ngoài tập hiệu chuẩn (Clause 1)**.

---

## 2. THỐNG KÊ ĐẶC ĐIỂM CÁC DATASET ĐÃ TẢI

Số liệu dưới đây được thống kê trực tiếp từ các file nén trong thư mục `dataset/`:

| Bộ dữ liệu | File nguồn | Số file / Số mẫu | Bước thời gian | Đại lượng đo & Dải giá trị (Mbps) | Đặc điểm nổi bật |
|---|---|---:|---:|---|---|
| **1. Belgian 4G/LTE** | `belgian4G_LTE/logs_all.zip` | 40 logs<br>(`18,036` mẫu) | ~`1.0 s` (`p50 = 1000 ms`, min `5 ms`, max `8999 ms`) | • **Tổng hợp:** `min=0.00`, `p5=5.00`, `p50=28.78`, `mean=30.22`, `p95=58.82`, `max=110.97`<br>• `bicycle`: `p50=26.78`, `p95=56.90`<br>• `bus`: `p50=28.83`, `p95=61.68`<br>• `car`: `p50=32.10`, `p95=59.83`<br>• `foot`: `p50=28.83`, `p95=56.79`<br>• `train`: `p5=0.32`, `p50=21.24`, `p95=49.54`<br>• `tram`: `p50=29.57`, `p95=57.48` | Phân bố `5–60 Mbps` **khớp hoàn toàn** với vùng chuyển chế độ (`all_local ↔ layer3/4 ↔ input`) và giới hạn pacer (`≤ 100 Mbps`). |
| **2. BeyondThroughput 4G (Real)** | `beyondThroughput/4G/LTE_Dataset.zip` | 135 CSV<br>(`174,523` dòng) | `1.0 s` | • **DL (non-idle):**<br>  - `bus`: `p5=0.34`, `p50=6.42`, `p95=33.98`, `max=87.87`<br>  - `car`: `p5=0.46`, `p50=9.32`, `p95=42.31`, `max=147.93`<br>  - `pedestrian`: `p5=0.19`, `p50=6.58`, `p95=40.46`<br>  - `static`: `p5=0.78`, `p50=3.21`, `p95=48.12`<br>  - `train`: `p5=0.00`, `p50=2.78`, `p95=32.55`, `max=173.02`<br>• `10.5%` số dòng bằng `0` (trạng thái Idle `State=I` hoặc mất sóng). | Băng thông thấp hơn Belgian (`p50 ~ 3–9 Mbps`), chứa nhiều đoạn rớt xuống dưới `1 Mbps` — rất tốt để test vùng `all_local ↔ layer3/4`. Kèm `Speed`, `RSRP`, `RSRQ`, `SNR`, `CQI`. |
| **3. BeyondThroughput 4G (`ns-3`)** | `beyondThroughput/4G/ns3_dataset.zip` | 200 CSV (100 file `1s`, 100 file `250ms`) | `250 ms` và `1.0 s` | • **Mẫu 20 file (`THR` đổi từ `bps → Mbps`):**<br>  `min=0.00`, `p5=0.12`, `p50=1.39`, `mean=2.09`, `p95=6.55`, `max=17.53` | Có độ phân giải **sub-second (`250 ms`)** ở dải băng thông thấp–trung bình (`0.1–17 Mbps`), khớp với chu kỳ quyết định nhanh per-frame/sub-second ở Q1. |
| **4. BeyondThroughput 5G (Production)** | `beyondThroughput/5G/5G-production-dataset.zip` | 83 CSV<br>(`188,711` dòng) | `1.0 s` | • **NetworkMode:** `5G` (`136,403`), `LTE` (`35,212`), `HSPA+` (`15,880`), khác (`1,216`).<br>• **Download/Driving DL (>0):** `p50=8.61`, `mean=28.82`, `p95=164.36`, `max=532.90`<br>• **Download/Static DL (>0):** `p50=31.84`, `mean=68.71`, `p95=229.49`, `max=333.07`<br>• **`PINGAVG` (3,208 mẫu):** `min=64`, `p50=75`, `mean=86.97`, `p95=137`, `max=889 ms` | Chứa chuyển vùng thực tế `5G ↔ LTE ↔ HSPA+` khi lái xe và dữ liệu **Ping/RTT thật** (`p50=75 ms`, `p95=137 ms`). |
| **5. Lumos5G (mmWave 5G)** | `lumos5G/Lumos5G-v1.0.zip` (`Lumos5G-v1.0.csv`) | 1 CSV (`68,118` dòng; `46` driving + `72` walking runs) | `1.0 s` | • `driving`: `p5=12`, `p50=124`, `mean=343.29`, `p95=1140`, `max=1870`<br>• `walking`: `p5=8`, `p50=505`, `mean=555.50`, `p95=1420`, `max=1920` | Cực kỳ khắc nghiệt: có các cú sụt từ `>1000 Mbps` xuống `<10 Mbps` khi handover giữa 5G NR (`52,374` mẫu `CONNECTED`) và 4G (`15,667` mẫu `NOT_RESTRICTED`). |

---

## 3. CÁC CẠM BẪY DỮ LIỆU CẦN TRÁNH (DATA TRAPS)

Qua kiểm tra cấu trúc file thực tế, cần xử lý nghiêm ngặt 4 điểm sau trước khi đưa vào thử nghiệm:

1. **Không dùng cột `UL_bitrate` trong `LTE_Dataset.zip` và `5G-production-dataset.zip`:**
   * Các phép đo gốc trong hai bộ này chạy tác vụ **tải xuống (download / video streaming)** nên `UL_bitrate` thực tế chỉ đo lưu lượng **gói TCP ACK nhỏ** (`p50 = 0.06–0.17 Mbps`), *không phải* băng thông uplink tối đa của kênh vô tuyến.
   * **Giải pháp:** Dùng cột `DL_bitrate` (hoặc `Throughput` trong Lumos5G / Belgian) làm **hồ sơ dung lượng đường truyền giả lập (emulated bottleneck link profile)** và ghi rõ giả định này trong mục *Setup* của báo cáo (giống cách bài báo *Edgent* và *SPINN* tái sử dụng Belgian 4G traces).
2. **Không dùng nhóm `Netflix` và `Amazon_Prime` trong `5G-production-dataset.zip`:**
   * Các file streaming bị giới hạn lưu lượng theo buffer ứng dụng video (`p50 = 0.01–5.94 Mbps`) chứ không phản ánh băng thông mạng. Chỉ trích xuất từ nhóm **`Download/Driving`** và **`Download/Static`**.
3. **Phân biệt Idle (`State=I` / `0 Mbps`) với mất sóng thật:**
   * Trong `LTE_Dataset.zip` (`10.5%` dòng bằng `0`) và `5G-production`, nhiều đoạn `0 Mbps` xuất hiện do ứng dụng tạm dừng tải (`State=I`), không phải đứt mạng. Khi cắt trace con, chỉ lấy các cửa sổ liên tục đang hoạt động (`State=D` hoặc lọc bỏ đoạn `0` kéo dài do idle).
4. **Giới hạn của Userspace Pacer trên Live Harness (`≤ 100 Mbps`):**
   * Theo kết quả calibrate trên server 48-core (`logs/smoketest1.txt`), pacer theo sát mục tiêu tới `100 Mb/s` (`97.3 Mb/s`).
   * **Phân chia vai trò thực nghiệm rõ ràng:**
     * **Live Harness (`split_serve.py`) + Scenario Model:** Dùng các trace nằm trong vùng `0.5–100 Mbps` (`Belgian 4G/LTE`, `BeyondThroughput 4G`, `ns3 250ms`, và đoạn `<100 Mbps` của `5G Download/Driving`).
     * **Scenario Model (`8x/20x`) chuyên biệt:** Chạy toàn bộ `Lumos5G` (`8–1920 Mbps`) và `5G-production` dải cao (`>100 Mbps`) để kiểm thử **Acceptance Clause 1** và nêu rõ trong báo cáo rằng vùng `>100 Mbps` là *model-only* do giới hạn pacing userspace (đúng yêu cầu minh bạch của `BRIEF.md`).

---

## 4. KẾ HOẠCH SỬ DỤNG & PHÂN TẬP TRAIN/TEST (CHỐNG DATA LEAKAGE)

Để trả lời thuyết phục **Acceptance Test Clause 1** (*"holds on conditions not seen before"*), bộ trace được chia thành 2 tập tách biệt hoàn toàn:

### Tập A — Tập Hiệu chuẩn / Thiết kế (Tuning & Sanity Set)
Dùng để thiết kế ngưỡng EMA $\alpha$, ngưỡng Hysteresis $\theta$, và trigger fallback:
* **`syn_step_drop`**: `50 → 2 → 50 Mbps` (mô phỏng vào thang máy / mất sóng tạm thời, 120 bước).
* **`syn_sine_fading`**: Dao động hình sin `5 ↔ 40 Mbps` (mô phỏng fading liên tục, 120 bước).
* **`syn_outage_stall`**: `25 → 0.2 → 25 Mbps` (ép kích hoạt fallback `all_local` và khôi phục *route-back*, 100 bước).
* **2 trace mẫu Belgian 4G:** `belgian_foot_01` và `belgian_bus_01`.

### Tập B — Tập Kiểm thử Ẩn (Held-out Evaluation Set — *Chưa từng dùng khi chỉnh tham số*)
Giữ nguyên tham số $(\alpha, \theta)$ từ Tập A để đánh giá tổng quát hóa:
* **Belgian 4G/LTE (di chuyển đa tốc độ):** `car`, `train` (có cú rớt `0.32 Mbps`), `tram`, `bicycle` (mỗi chế độ 2–3 đoạn 100–150 bước).
* **BeyondThroughput 4G (băng thông thấp & `250 ms`):** `pedestrian`, `train` từ `LTE_Dataset` + 2 trace `ns3_dataset` (`250ms`).
* **BeyondThroughput 5G (`Download/Driving`):** 2–3 đoạn chuyển giao `5G ↔ LTE` (kèm biến thể dùng `PINGAVG` thực tế cho kịch bản RTT biến thiên).
* **Lumos5G (`driving` & `walking`):** 4 runs (`2 driving`, `2 walking`) có sự kiện handover `nrStatus: CONNECTED ↔ NOT_RESTRICTED` — chạy trên Scenario Model để kiểm thử biên cực đoan (`8–1870 Mbps`).

---

## 5. QUY TRÌNH TIỀN XỬ LÝ & SCHEMA CHUẨN HÓA

### 5.1. Định dạng CSV chuẩn đầu ra (`split-inference/traces/<trace_name>.csv`)
Mọi trace sau khi trích xuất sẽ được lưu chung một schema duy nhất để cả **Scenario Simulator** lẫn **Live Harness** đọc trực tiếp:

```csv
step_idx,elapsed_s,bw_mbps,rtt_ms,dataset,scenario,mobility_mode,source_file
0,0.0,32.10,20.0,belgian4G,heldout_test,car,report_car_0001.log
1,1.0,28.45,20.0,belgian4G,heldout_test,car,report_car_0001.log
```

### 5.2. Quy tắc chuẩn hóa cho từng nguồn dữ liệu
1. **Belgian 4G/LTE (`logs_all.zip`):**
   * Đọc cột 5 (`bytes_received`) và cột 6 (`duration_ms`).
   * Tính `bw_mbps = (bytes_received * 8.0) / (duration_ms * 1000.0)`.
   * Nội suy hoặc lấy mẫu về lưới thời gian đều `1.0 s`, kẹp biên dưới `0.1 Mbps` (tránh chia cho 0 khi tính `bytes / bw`), cắt thành các đoạn liên tục `120–150` bước có biến thiên rõ rệt (độ lệch chuẩn cao).
2. **BeyondThroughput 4G (`LTE_Dataset.zip`) & 5G (`5G-production-dataset.zip`):**
   * Lọc chỉ lấy các file trong thư mục đích (4G: `pedestrian/car/train/bus`; 5G: `Download/Driving`, `Download/Static`).
   * Lọc các cửa sổ `State == 'D'` liên tiếp (độ dài $\ge 100$ giây, tỷ lệ mẫu bằng `0` dưới `10%`).
   * Chuyển `DL_bitrate` từ `kbps → Mbps` (`dl_kbps / 1000.0`). Nếu trích RTT thật cho 5G, nội suy `PINGAVG` (ms) theo từng bước, bỏ giá trị `-`.
3. **BeyondThroughput 4G `ns-3` (`ns3_dataset.zip`):**
   * Chọn thư mục `sampling_interval/250ms/`.
   * Đọc cột `THR` (`bps → Mbps`: `THR / 1e6`), loại bỏ `NaN` ở giây khởi động ban đầu, trích đoạn `200` bước (`50 giây` ở chu kỳ `250 ms`).
4. **Lumos5G (`Lumos5G-v1.0.csv`):**
   * Nhóm theo `(mobility_mode, run_num)`.
   * Ưu tiên chọn các `run_num` có chuyển đổi trạng thái `nrStatus` (`CONNECTED ↔ NOT_RESTRICTED`) để đảm bảo trace chứa các cú rớt handover thực tế.

---

## 6. KẾ HOẠCH THỰC HIỆN GẮN VỚI MILESTONE

| Giai đoạn | Việc cần làm với Dataset | Đầu ra cụ thể | Người phụ trách |
|---|---|---|---|
| **16/11 – 19/11** *(Trước Progress Report 20/11)* | Viết script `prepare_traces.py` giải nén có chọn lọc, tạo **Tập A (Synthetic + 2 Belgian traces)** và trích thống kê phân phối. | Thư mục `traces/` + file metadata `traces/manifest.csv` + mô tả bộ trace sẵn sàng cho mục *What remains* của Progress Report. | **Cuong** (chính) & **Nghia** (review) |
| **21/11 – 26/11** *(Xây Extension A)* | Xây `SplitInferenceEnv` đọc `traces/*.csv`, tích hợp chạy trên Tập A để tinh chỉnh $(\alpha, \theta, \text{fallback trigger})$. | Module `traces` + `SplitEnv` chạy được cho cả Scenario Model và Live Harness (`split_serve.py`). | **Kyuhee** & **Cuong** |
| **27/11 – 03/12** *(Chạy thực nghiệm & Clause 1–5)* | Mở khóa **Tập B (Held-out: Belgian car/train, BeyondThroughput 4G/5G/ns3, Lumos5G)**; chạy đủ 5 runs/trace và tổng hợp `p50/p95/p99`, `regret`, `detection delay`. | Toàn bộ CSV kết quả + bảng verdict 5 Clauses cho Final Report. | **Cả 3 thành viên** |
| **04/12 – 06/12** *(Reproducibility)* | Đóng gói script tải/trích xuất trace (hoặc lưu sẵn bộ `traces/*.csv` nhẹ vào repo GitHub) để người ngoài chạy lại ngay. | Kiểm tra tái hiện độc lập thành công trên môi trường sạch. | **Kyuhee** (chạy kiểm tra chéo) |
