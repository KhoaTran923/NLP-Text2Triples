# Log huấn luyện của các run tạo ra mô hình cuối

Chuyển từ `train_log.jsonl` và `result.json` của từng run (chỉ giữ cột số, không có văn bản WebNLG hay đường dẫn).
Nguồn: SFT full ở Notebook E (seed 13) và Notebook F2 (seed 2, 3); GRPO v2 full ở Notebook F2.

| File | `run_id` | Nội dung |
|---|---|---|
| `e2_qwen3_4b_lora_full_s{13,2,3}_train.csv` | `e2_qwen3_4b_lora_full_s{13,2,3}` | SFT Qwen3-4B LoRA trên `full`, 3 epoch; ghi mỗi 20 optimizer step |
| `f2_grpo_v2_full_s{13,2,3}_train.csv` | `f2_grpo_v2_full_s{13,2,3}` | GRPO v2 trên `full`, 160 step, khởi tạo từ adapter `e2_*` cùng seed; ghi mỗi step |
| `val_history.csv` | cả 6 run | điểm val dùng để chọn checkpoint |

Cột của file SFT:
- `step`: optimizer step (effective batch 16); `loss`: cross-entropy trung bình trên phần câu trả lời của các batch kể
  từ lần ghi trước; `lr`: learning rate sau step; `minutes`: thời gian train tính từ đầu (không gồm thời gian chấm val).
- Seed 13 dừng ở step 5,541/6,645 do giới hạn `max_minutes = 120`; seed 2 và 3 chạy đủ 6,645 step.

Cột của file GRPO (trung bình trên 16 prompt × 8 rollout của step đó):
- `reward`: reward trung bình; `f1`: F1 triple của từng rollout so với gold, lấy trung bình (mỗi entity viết nguyên văn
  trong prompt được đổi tên với xác suất 0.5, nên số này không so được với val);
- `signal`: tỉ lệ nhóm rollout có reward không đồng đều (nhóm có tín hiệu gradient);
- `len`: số token trung bình của rollout; `unparse`: tỉ lệ rollout không parse được; `hit_max`: tỉ lệ rollout chạm
  `max_new_tokens`;
- `loss`: loss GRPO; `kl`: KL tới policy SFT ban đầu; `nll`: negative log-likelihood trung bình mỗi token của các
  rollout được cập nhật; `grad_norm`: chuẩn gradient trước khi clip; `lr`: learning rate;
- `resample_rounds`: số vòng lấy mẫu lại nhóm không có tín hiệu (DAPO dynamic sampling); `minutes`: thời gian từ đầu.

Cột của `val_history.csv`:
- `unit` / `at`: `epoch` (SFT) hoặc `step` (GRPO, `step 0` là adapter SFT ban đầu);
- `val_n`: số văn bản val được chấm (SFT: toàn bộ 4,464; GRPO: 1,000 văn bản cố định, `eval_seed 0`);
- `val_micro_p` / `val_micro_r` / `val_micro_f1` / `val_exact_set_acc` / `val_unparse_rate`: metric `kgt.eval`
  (`quotes="strip"`); log SFT theo epoch không ghi P/R nên để trống;
- `selected`: `1` ở checkpoint được giữ (val micro-F1 cao nhất).

Checkpoint GRPO được chọn sau đó còn được chấm lại trên toàn bộ 4,464 văn bản val; số đó nằm ở
[`../summary.md`](../summary.md) mục 2.
