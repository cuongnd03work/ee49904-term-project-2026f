# KẾ HOẠCH XÂY DỰNG TẬP SYNTHETIC BANDWIDTH TRACES — BRIEF 2 (EXTENSION A)

**Môn học:** EE49904 AI-Native Networking (Fall 2026, KAIST)  
**Tài liệu liên quan:** [`DATASET_PLAN.md`](./DATASET_PLAN.md), [`HUONG_DAN_EXTENSION_A_ADAPTIVE_POLICY.md`](./HUONG_DAN_EXTENSION_A_ADAPTIVE_POLICY.md), [`starter/results.csv`](./starter/results.csv)

---

## 1. VAI TRÒ CỦA TẬP SYNTHETIC & CĂN CỨ CHỌN DẢI BĂNG THÔNG

### 1.1. Tại sao phải xây dựng tập Synthetic trước Real-world Traces?
Dữ liệu mạng thật (`Belgian 4G/LTE`, `BeyondThroughput`, `Lumos5G`) gộp chung nhiều yếu tố cùng lúc (nhiễu ngẫu nhiên, sụt sóng, thay đổi RTT, idle). Tập **Synthetic** cho phép **cô lập từng kịch bản điều khiển** để kiểm tra rành mạch từng cơ chế của `AdaptiveSplitClient`:
* Đo chính xác **độ trễ phát hiện trôi dạt (detection delay — Clause 4)** khi băng thông sụt bậc thang.
* Đo mức độ chống **ping-pong switching** của bộ lọc EMA ($\alpha$) và Hysteresis ($\theta$) ngay sát ngưỡng ranh giới.
* Ép hệ thống kích hoạt **Fallback `all_local` và khôi phục *route-back* (Clause 5)** khi mạng tắc nghẽn vượt ngưỡng deadline.

### 1.2. Căn cứ định lượng từ máy chủ lab (`starter/results.csv`)
Phân tích trực tiếp bảng profile trên server 48-core (`4 threads`, `RTT = 20 ms`, `tail_speedup = 20.0`, `ResNet-18 NCHW`) từ `starter/results.csv` cho thấy:
* Thời gian chạy 1x toàn mạng `ResNet-18` trên server là **`29.68 ms`** (`all_local` ở `device_slowdown=8.0` là **`237.41 ms`**; ở `device_slowdown=20.0` là **`593.53 ms`**).
* Ranh giới đổi ngôi (*crossover*) của `ResNet-18 NCHW`:
  * Tại `device_slowdown = 8.0`: chuyển từ `all_local` sang `input` ở **`~22.3 Mbps`**.
  * Tại `device_slowdown = 20.0`: chuyển từ `all_local` sang `input` ở **`~8.5 Mbps`**.
* **Hệ quả thiết kế trace:** Tập synthetic **bắt buộc phải quét xuyên qua cả vùng thấp (`0.2–10 Mbps`), vùng ranh giới (`8–35 Mbps`), và vùng cao (`40–100+ Mbps`)** để đảm bảo tạo ra nhiều pha chuyển đổi chế độ cho cả `ResNet-18` lẫn `MobileNetV3-Large` (và cả cấu hình `--channels-last` NHWC).

---

## 2. CHIẾN LƯỢC TẠO & ĐẶC TẢ TOÁN HỌC 6 KỊCH BẢN SYNTHETIC

Tất cả trace sử dụng **hạt giống ngẫu nhiên cố định (`seed = 42`)** để tái hiện 100%, bước thời gian chuẩn $\Delta t = 1.0\text{ s}$ (mỗi bước tương ứng 1 request/cửa sổ đánh giá trong vòng lặp client).

### S1 — `syn_step_drop_recovery.csv` (Bước nhảy — "Đi thang máy / Vào hầm")
* **Mục đích:** Đo khả năng bám bước nhảy lớn, **detection delay (Clause 4)** và **regret** qua 3 chế độ mạng (Cao $\rightarrow$ Thấp $\rightarrow$ Trung bình $\rightarrow$ Hồi phục).
* **Công thức tạo ($N = 120$ bước):**
  $$B_t = \text{clip}\Big(B_{\text{base}}(t) \cdot (1 + \epsilon_t),\; 0.5,\; 100.0\Big), \quad \epsilon_t \sim \mathcal{N}(0, 0.05^2)$$
  trong đó $B_{\text{base}}(t)$ phân thành 4 pha (`RTT = 20 ms` cố định):
  * $t \in [0, 29]$: `50.0 Mbps` (High regime — `input` thắng).
  * $t \in [30, 59]$: `2.0 Mbps` (Low regime — `all_local` thắng).
  * $t \in [60, 89]$: `15.0 Mbps` (Transition / Intermediate regime — test chuyển giữa `8x` vs `20x` và `MobileNetV3`).
  * $t \in [90, 119]$: `50.0 Mbps` (Recovery — kiểm tra quay lại offload).
* *(Tạo thêm bản không nhiễu `S1a_clean` với $\epsilon_t = 0$ để đo chính xác số bước trễ phát hiện mà không bị ảnh hưởng bởi dao động ngẫu nhiên).*

### S2 — `syn_sinusoidal_fading.csv` (Dao động hình sin — Di chuyển & Fading liên tục)
* **Mục đích:** Mô phỏng kênh truyền biến thiên trơn nhưng đổi chiều liên tục qua vùng ranh giới (`5 ↔ 40 Mbps`), dùng để tinh chỉnh hệ số làm mịn EMA ($\alpha$) và đo **p50/p95/p99** (**Clause 2**).
* **Công thức tạo ($N = 160$ bước, `RTT = 20 ms`):**
  $$B_t = \text{clip}\left(22.5 + 17.5 \sin\left(\frac{2\pi t}{P}\right) + \epsilon_t,\; 1.0,\; 100.0\right), \quad \epsilon_t \sim \mathcal{N}(0, 1.5^2)$$
  * **Bản chuẩn (`S2a_slow_sine`):** Chu kỳ $P = 40$ bước (4 chu kỳ đầy đủ).
  * **Bản dao động nhanh (`S2b_fast_sine`):** Chu kỳ $P = 16$ bước (10 chu kỳ) — kiểm tra độ trễ pha của EMA khi kênh đổi nhanh.

### S3 — `syn_boundary_jitter.csv` (Nhiễu ngay sát ranh giới — Ping-Pong Stress Test)
* **Mục đích:** Ép băng thông dao động đúng quanh điểm chuyển chế độ để tạo tình huống **khắc nghiệt nhất cho hiện tượng Ping-Pong / Flapping**. Chứng minh vai trò của **Hysteresis ($\theta$)** và đo **Cost of Re-planning (Clause 3)**.
* **Công thức tạo ($N = 120$ bước, `RTT = 20 ms`):**
  * Hai dải mục tiêu tương ứng 2 mức `device_slowdown`:
    * `S3a_jitter_22mbps` (quanh ngưỡng `8x` của ResNet-18): $B_t = \text{clip}(22.0 + \epsilon_t,\; 10.0,\; 35.0)$ với $\epsilon_t \sim \mathcal{N}(0, 4.0^2)$.
    * `S3b_jitter_10mbps` (quanh ngưỡng `20x` / vùng MobileNetV3): $B_t = \text{clip}(10.0 + \epsilon_t,\; 3.0,\; 20.0)$ với $\epsilon_t \sim \mathcal{N}(0, 3.0^2)$.

### S4 — `syn_outage_fallback.csv` (Nghẽn / Mất sóng sâu — Clause 5 Fallback & Route-back)
* **Mục đích:** Kiểm thử bắt buộc **Acceptance Clause 5** (*fallback không chết cùng mô hình chính, có trigger tường minh và route-back*).
* **Cấu hình ($N = 120$ bước):**
  * $t \in [0, 29]$: `30.0 Mbps`, `RTT = 20 ms` (Offload bình thường).
  * $t \in [30, 69]$: `0.25 Mbps` (nhiễu $\pm 0.05$), `RTT = 250 ms` (Sụt sóng & trễ cực lớn $\rightarrow$ gửi ảnh/tensor vượt deadline `500–1000 ms`, kích hoạt fallback **`all_local`**).
  * $t \in [70, 119]$: `35.0 Mbps`, `RTT = 20 ms` (Mạng hồi phục $\rightarrow$ kiểm tra cơ chế thăm dò nhẹ / cooldown *route-back* quay lại offload).

### S5 — `syn_markov_two_state.csv` (Chuỗi Markov 2 trạng thái — Biến động ngẫu nhiên)
* **Mục đích:** Mô phỏng chuyển trạng thái bất định kiểu kênh vô tuyến tốt/xấu (lấy cảm hứng từ *Autodidactic Neurosurgeon, arXiv:2102.02638*), giữ làm **tập kiểm thử không tuần hoàn** ngoài `S1–S2`.
* **Công thức tạo ($N = 150$ bước, `RTT = 20 ms`):**
  * Hai trạng thái: $S_{\text{fast}} \sim \mathcal{N}(50.0, 4.0^2)$ và $S_{\text{slow}} \sim \mathcal{N}(3.5, 0.8^2)$ (kẹp trong `[1.0, 80.0]`).
  * Xác suất chuyển trạng thái giữa mỗi bước:
    * `S5a_markov_p05`: $P(\text{switch}) = 0.05$ (trung bình ~20 bước đổi trạng thái 1 lần).
    * `S5b_markov_p15`: $P(\text{switch}) = 0.15$ (chuyển nhanh, trung bình ~6–7 bước đổi 1 lần).

### S6 — `syn_ood_multi_regime.csv` (Điều kiện hỗn hợp ngoài dải hiệu chuẩn — Clause 1 OOD)
* **Mục đích:** Kiểm thử **Acceptance Clause 1** (*holds on conditions not seen before*): kết hợp **cả băng thông ngoài dải `S1–S5`** lẫn **RTT biến thiên đồng thời** (5 ms Edge BTS $\leftrightarrow$ 20 ms Metro $\leftrightarrow$ 50 ms Cloud).
* **Cấu hình ($N = 150$ bước):**
  * `S6a_ood_live` (nằm trong trần pacer `≤ 100 Mbps`, chạy được cả **Live Harness** và **Scenario Model**): đi qua các nấc `0.8 → 95 → 4 → 75 → 12 → 90 Mbps` kèm RTT thay đổi `50 → 5 → 35 → 10 → 25 → 5 ms`.
  * `S6b_ood_model_only` (mô phỏng cực đại lên tới `180 Mbps`, chạy trên **Scenario Model**): `0.5 → 180 → 3 → 140 → 8 → 160 Mbps` kèm RTT `50 ↔ 5 ms`.

---

## 3. BẢNG THỐNG KÊ THIẾT KẾ CỦA TẬP SYNTHETIC

Bảng thống kê thông số kỳ vọng cho 6 kịch bản cốt lõi (tính từ phân phối thiết kế với `seed = 42`, bước $\Delta t = 1.0\text{ s}$):

| Trace ID | Số bước ($N$) | Dải BW mục tiêu (Mbps) | Mean / p50 (Mbps) | p5 / p95 (Mbps) | RTT (ms) | Số pha chuyển chế độ | Vai trò (Tuning / Test & Clause) |
|---|---:|---|---:|---:|---:|---:|---|
| **`S1` (`step_drop`)** | 120 | `2.0 – 50.0` ($\pm 5\%$) | `~29.3 / 32.5` | `~1.9 / 52.5` | `20` | 3 lần chuyển lớn | **Tuning:** Đo *detection delay* (**Clause 4**) & *regret* |
| **`S2a` (`sine_slow`)** | 160 | `5.0 – 40.0` ($\sigma=1.5$) | `~22.5 / 22.5` | `~5.8 / 39.2` | `20` | 8 lần qua ngưỡng | **Tuning:** Chọn $\alpha$ cho EMA, đo `p95/p99` (**Clause 2**) |
| **`S3a` (`jitter_22`)** | 120 | `10.0 – 35.0` ($\sigma=4.0$) | `~22.0 / 22.0` | `~15.4 / 28.6` | `20` | Liên tục quanh biên | **Test:** Chứng minh Hysteresis giảm *ping-pong* (**Clause 3**) |
| **`S4` (`outage`)** | 120 | `0.25 – 35.0` | `~22.2 / 30.0` | `~0.22 / 35.5` | `20 ↔ 250` | 2 lần (sập & hồi phục) | **Test:** Fallback `all_local` & *route-back* (**Clause 5**) |
| **`S5a` (`markov_05`)** | 150 | `3.5 ↔ 50.0` | phụ thuộc chuỗi | `~3.0 / 54.0` | `20` | Ngẫu nhiên ($p=0.05$) | **Test (Held-out):** Biến động bất định không tuần hoàn |
| **`S6a` (`ood_live`)** | 150 | `0.8 – 95.0` | `~46.1 / 43.5` | `~0.8 / 95.0` | `5 ↔ 50` | 5 lần đổi nấc + RTT | **Test (Held-out):** Đổi đồng thời BW & RTT (**Clause 1**) |

*(Lưu ý: Ngoài bảng tổng hợp thiết kế trên, khi sinh file CSV thực tế từ script Python, script sẽ xuất kèm `traces/synthetic_stats.csv` ghi lại con số `min, p5, p50, mean, p95, max, std` thực tế của từng file đã sinh).*

---

## 4. QUY TRÌNH TẠO & KIỂM ĐỊNH CHẤT LƯỢNG (SANITY CHECKS)

### 4.1. Schema CSV thống nhất
Lưu tại `split-inference/traces/synthetic/<trace_id>.csv` với đúng schema dùng chung cho tập Real-world:
```csv
step_idx,elapsed_s,bw_mbps,rtt_ms,dataset,scenario,mobility_mode,source_file
0,0.0,50.12,20.0,synthetic,tuning,step_drop,generate_synthetic_traces.py
```

### 4.2. Phân tách Tuning vs. Evaluation (Tránh Overfitting tham số)
* **Tập hiệu chuẩn ($\alpha$, $\theta$, trigger):** Chỉ dùng **`S1_step_drop_recovery`** và **`S2a_sinusoidal_fading`**.
* **Tập kiểm thử ẩn (Held-out Synthetic):** Đánh giá bằng **`S3`** (ping-pong), **`S4`** (outage/fallback), **`S5`** (Markov), và **`S6`** (OOD + RTT biến thiên) trước khi chuyển sang bộ Real-world traces.

### 4.3. 4 bước kiểm định tự động ngay sau khi sinh CSV
Script sinh dữ liệu (`generate_synthetic_traces.py`) phải chạy 4 kiểm tra sau và chỉ báo `PASS` khi đạt toàn bộ:
1. **Tính hợp lệ số học:** Không có `NaN`, không có `bw_mbps <= 0` hoặc `rtt_ms < 0`.
2. **Tương thích Pacer:** Toàn bộ các trace đánh dấu chạy trên Live Harness (`S1`, `S2`, `S3`, `S4`, `S5`, `S6a`) phải có `max(bw_mbps) <= 100.0`.
3. **Kiểm tra đổi ngôi bằng Oracle (Crucial Check):** Chạy *Non-causal Oracle* dựa trên stage profile thực tế của máy (`splitlib.profile_stages`) qua từng trace `S1–S6` và xác nhận:
   * Mọi trace **bắt buộc phải có ít nhất $\ge 2$ điểm cắt tối ưu khác nhau** xuất hiện trong nghiệm của Oracle (`all_local` và `input` hoặc stage trung gian).
   * Nếu một trace nào chỉ cho ra duy nhất 1 điểm cắt ở kịch bản thử nghiệm (`8x/20x` hoặc `20x/20x`), phải điều chỉnh lại dải băng thông của trace đó ngay — tránh rơi vào bẫy *"optimal cut never changing across the trace"* mà nhóm đã tự cảnh báo trong Execution Plan.
4. **Kiểm tra chéo trên 2 mô hình:** Xác nhận tập `S1–S6` kích hoạt chuyển chế độ rõ ràng trên **cả `resnet18` và `mobilenet_v3_large`**.
