# LAB 22 · Serving Trợ lý Vận hành LogiX-VN

Nhóm 3ConVit · Đo ngày 08/12/2026 · Windows 11 x86-64 · AMD Ryzen 5 5625U, RAM 16 GiB, Radeon tích hợp

Cả bốn checkpoint dùng Qwen3-0.6B trên CPU với llama.cpp b13071 (commit `309dc3403`). Bản CPU cho Windows lấy từ bản phát hành chính thức. [llama.cpp b13071](https://github.com/ggml-org/llama.cpp/releases/tag/b13071)

CP1 và CP2 được đo lại trên máy Ryzen. Số đo Intel trước đó của nhóm vẫn có trong commit `8c06603`.

## Khuyến nghị

Dùng llama.cpp b13071 với **Qwen3-0.6B-Q8_0** và prompt đặt phần tĩnh ở đầu cho demo cục bộ. Chọn **1 slot** cho demo vì cấu hình này có goodput cao nhất trong sweep, **0,069 req/s** ở tải 0,158 req/s với 9/20 request đạt cả hai ngưỡng. Hoãn triển khai theo SLO đã đặt vì không cấu hình nào có knee trong dải đo.

| Hạng mục | Giá trị |
|---|---|
| Bản quant khuyến nghị | `Qwen3-0.6B-Q8_0.gguf`, qua gate với 22/30 câu đúng |
| Số slot cho demo | `-np 1` |
| Knee dưới SLO | Chưa quan sát thấy trong dải 0,158–0,396 req/s |
| SLO ghi trước khi đo CP4 | TTFT p95 ≤ 2 s và ITL p95 ≤ 100 ms |

## 1 · KV calculator

Với Qwen3 attention thông thường, KV f16 mỗi token bằng `2 × số layer × số KV head × head dimension × 2 byte`. Hệ số đầu đếm cả key và value. Với q8_0 và q4_0, chi phí mỗi phần tử gồm cả scale của mỗi block 32 phần tử, lần lượt là 34/32 và 18/32 byte.

| Model | KV f16 (KiB/token) | KV f16 tại 4.096 token (MiB) |
|---|---:|---:|
| Qwen3-0.6B | 112 | 448 |
| Qwen3-1.7B | 112 | 448 |
| Qwen3-4B | 144 | 576 |
| Qwen3-8B | 144 | 576 |
| Qwen3-14B | 160 | 640 |

Đối chiếu `Qwen3-0.6B-Q8_0.gguf` với một slot tại `-c 4096`. Công thức và log server lần lượt đều cho 448 MiB (f16), 238 MiB (q8_0) và 126 MiB (q4_0), lệch 0,00% trong cả ba lần. Số này chỉ tính vùng đệm KV. Tổng RAM khi phục vụ còn gồm trọng số và bộ nhớ tính toán.

## 2 · Thứ tự prompt

Dự đoán trước lần đo trên Ryzen, dựa trên checkpoint Intel của nhóm: A sẽ giữ phần lớn prompt trong cache và có TTFT thấp hơn B. B với reuse 256 sẽ vẫn phải tính lại phần lớn prompt vì token giờ thay đổi gần đầu.

| Bố cục | TTFT trung vị | `cache_n` trung vị | `prompt_n` trung vị |
|---|---:|---:|---:|
| A · reuse 0 | 1062 ms | 2990 | 42,5 |
| B · reuse 0 | 16597 ms | 14 | 3018,5 |
| B · reuse 256 | 16981 ms | 14 | 3018,5 |

Mỗi biến thể chạy 10 lượt với Q4_K_M, một slot, context 8.192 và tối đa 4 token đầu ra. A giảm TTFT trung vị 93,6% so với B ở reuse 0. B với reuse 256 giữ nguyên `cache_n` và `prompt_n` ở cả 10 lượt tương ứng. Token giờ đổi gần đầu làm phần prefix khớp chỉ còn 14 token trung vị, nên server phải prefill lại khoảng 3.019 token. Với A, server tính lại khoảng 43 token. Chênh lệch TTFT nhỏ giữa hai lượt B xuất hiện dù số token cần tính lại giống nhau.

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

Ngưỡng có trước lần đo trong `submission/gate.json` (08/12/2026, 19:15 ICT). Mean KLD ≤ 0,10, same-top ≥ 85% và điểm tiếng Việt giảm tối đa 5 điểm phần trăm so với bản lớn nhất trong ladder. Giới hạn này kiểm tra cả sai lệch phân phối lẫn kết quả tác vụ trên bộ 30 câu.

| Bản quant | GiB | Prefill pp512 (token/s) | Decode tg128 (token/s) | Mean KLD | Same-top | PPL/base | LogiX đúng | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen3-0.6B-Q4_K_M.gguf | 0,369 | 331,9 ± 3,8 | 70,7 ± 0,7 | 0,059193 | 85,392% | 1,045577 | 17/30 (56,7%) | Trượt cửa 3 |
| Qwen3-0.6B-Q8_0.gguf | 0,596 | 164,7 ± 2,9 | 45,0 ± 0,3 | 0,001329 | 97,598% | 1,000778 | 22/30 (73,3%) | Qua |

Cả hai bản được lượng tử hoá bằng `llama-quantize` từ cùng Qwen3-0.6B BF16 đã kiểm SHA-256. Đo tốc độ bằng `llama-bench -p 512 -n 128 -r 3`, bảng ghi trung bình ± độ lệch chuẩn. Dùng cùng logits BF16 trên 8 chunk × 512 token từ `data/logix/kld_text.txt` cho cửa 1. Cửa 3 chạy tham lam cùng 30 câu, giới hạn 32 token đầu ra, so với Q8_0 là bản lớn nhất trong ladder. Cả 60 request đều trả kết quả.

Q4_K_M qua giới hạn KLD và same-top nhưng hụt 5/30 câu, tương đương 16,7 điểm phần trăm, vượt ngưỡng 5 điểm. Trên CPU Ryzen này, Q4_K_M so với Q8_0 nhanh hơn khoảng 57% ở decode và 101% ở prefill. Kết quả prefill khác nhận định tổng quát trong đề và phản ánh hai kiểu lượng tử cụ thể trên CPU này. Q8_0 được chọn cho CP4 vì qua cả hai cửa bắt buộc. Cửa 2 về context dài chưa đo.

![Quant ladder](../results/quant.svg)

## 4 · Knee

Giả thuyết trước khi đo: thêm slot có thể giảm chờ ở các đợt request đến gần nhau, đồng thời có thể tăng ITL do các request chia sẻ CPU. Đo Q8_0 với `-np 1 2 4`, 20 request ở mỗi mức, tải open-loop với khoảng cách đến Poisson chuẩn hoá theo rate và cùng seed 22. Warm-up hai đợt ở mỗi slot, prefix chung khoảng 3.000 token, context 4.096 token mỗi slot và 32 token đầu ra (`ignore_eos`). ITL p95 lấy phân vị 95 của ITL trung bình theo từng request. Bốn mức rate đầu lấy từ phép đo một request với một slot, sau đó dừng theo tiêu chí quá tải của script.

| Tải đưa vào (req/s) | 1 slot TTFT p95 / ITL p95 | 2 slot TTFT p95 / ITL p95 | 4 slot TTFT p95 / ITL p95 |
|---:|---:|---:|---:|
| 0,158 | 6,55 s / 89 ms | 10,78 s / 258 ms | 3,39 s / 329 ms |
| 0,237 | 10,46 s / 93 ms | 11,04 s / 232 ms | 2,28 s / 262 ms |
| 0,316 | 9,96 s / 72 ms | 8,77 s / 169 ms | 3,13 s / 270 ms |
| 0,396 | 20,60 s / 96 ms | 12,08 s / 176 ms | 2,94 s / 261 ms |

Knee của 1, 2 và 4 slot đều chưa quan sát được. Ở 0,237 req/s, 4 slot giảm TTFT p95 từ 10,46 xuống 2,28 s so với 1 slot, đồng thời đẩy ITL p95 từ 93 lên 262 ms. Ở 0,396 req/s, 4 slot tăng throughput từ 0,267 lên 0,353 req/s, nhưng goodput giảm từ 0,027 xuống 0,000 req/s. Goodput cao nhất của 1, 2 và 4 slot lần lượt là 0,069, 0,031 và 0,058 req/s. Goodput đếm số request riêng lẻ đạt cả hai ngưỡng mỗi giây, còn knee đòi hỏi p95 của toàn mức tải đạt cả hai ngưỡng và hàng chờ ổn định.

![Knee](../results/sweep.svg)

## Giới hạn

Số đo áp dụng cho tier Qwen3-0.6B chạy CPU, 30 tác vụ LogiX synthetic và prompt có prefix chung. CP2 dùng 10 lượt mỗi biến thể theo phương án rút gọn của đề. CP4 dùng một seed và 20 request mỗi mức nên p95 nhạy với vài cụm request đến gần nhau. Kết quả chỉ bao phủ dải tải 0,158–0,396 req/s. Nhiệt độ và tải nền của Windows chưa được ghi. Điểm 22/30 và gate tương đối của Q8_0 chưa đủ để xác nhận độ chính xác cho luồng vận hành thực tế.

Codex chạy các phép đo trên Ryzen, đối chiếu với checkpoint Intel đã có và soạn báo cáo.
