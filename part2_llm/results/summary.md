# Tổng hợp kết quả Bài 2 (SFT LLM < 6B)

Mọi con số dưới đây lấy từ [`metrics/*.json`](metrics/) và
[`metrics/registry_part2.csv`](metrics/registry_part2.csv) (các dòng registry run được dẫn, kèm `run_id`). Mean ±
std là **độ lệch chuẩn mẫu** (ddof = 1) qua 3 seed `{13, 2, 3}`. Metric là micro-F1 trên **triple đầy đủ**
`(subject, predicate, object)` sau chuẩn hoá (`kgt.eval`, `quotes="strip"`).

- Test: GEM `web_nlg` (en) test, `n = 5,150` văn bản (1,779 triple set, 16,440 triple vàng). `seen = 2,789`
  văn bản thuộc 16 category có trong train; `unseen = 2,361` văn bản thuộc 3 category không có trong train
  (MusicalWork 838, Film 779, Scientist 744).
- Test GEM chỉ chạy **một lần** (Notebook T, 2026-12-04), với ngưỡng vote `τ = 0.625` đã khoá trên val từ trước.
- Val: toàn bộ validation chính thức, `n = 4,464`.
- File số liệu đi kèm: [`metrics/`](metrics/) (JSON kết quả của các run) và [`predictions/`](predictions/) (dự đoán test của 6
  run Qwen3-4B).

## 1. Test (`n = 5,150`) — bảng chính

| Cấu hình | Seeds | Micro-F1 | Micro-P | Micro-R | Macro-F1 | Exact-set | Seen-F1 | Unseen-F1 | Unparse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GRPO v2 full + Consensus** (`τ = 0.625`, K = 8) — **mô hình chính** | 3 | **0.6359 ± 0.0099** | 0.6634 ± 0.0143 | 0.6106 ± 0.0062 | **0.6113 ± 0.0068** | 0.3908 ± 0.0053 | **0.8216 ± 0.0173** | **0.3570 ± 0.0058** | 0.0001 ± 0.0001 |
| GRPO v2 full, greedy | 3 | 0.6094 ± 0.0080 | 0.6004 ± 0.0088 | 0.6186 ± 0.0072 | 0.6083 ± 0.0063 | **0.3942 ± 0.0056** | 0.8087 ± 0.0184 | 0.3340 ± 0.0077 | 0.0006 ± 0.0005 |
| SFT (LoRA) full + Consensus (`τ = 0.625`, K = 8) | 3 | 0.6023 ± 0.0006 | 0.6344 ± 0.0058 | 0.5733 ± 0.0056 | 0.5713 ± 0.0061 | 0.3626 ± 0.0027 | 0.7803 ± 0.0028 | 0.3325 ± 0.0077 | 0.0001 ± 0.0002 |
| SFT (LoRA) full, greedy | 3 | 0.5679 ± 0.0050 | 0.5533 ± 0.0050 | 0.5832 ± 0.0050 | 0.5687 ± 0.0068 | 0.3637 ± 0.0040 | 0.7618 ± 0.0018 | 0.3032 ± 0.0101 | 0.0005 ± 0.0002 |
| Flan-T5-large full, greedy (tham chiếu, *) | **1** (s13) | 0.5358 | 0.5388 | 0.5329 | 0.5284 | 0.3280 | 0.7108 | 0.2916 | 0.0037 |

`run_id` và micro-F1 từng seed (thứ tự s13 / s2 / s3):

| Cấu hình | `run_id` | Micro-F1 |
|---|---|---|
| GRPO v2 full + Consensus | `t1_grpo_v2_full_s{13,2,3}_cons_k8` | 0.6413 / 0.6419 / 0.6244 |
| GRPO v2 full greedy | `t1_grpo_v2_full_s{13,2,3}_greedy` | 0.6128 / 0.6151 / 0.6002 |
| SFT full + Consensus | `t2_sft_full_s{13,2,3}_cons_k8` | 0.6016 / 0.6027 / 0.6025 |
| SFT full greedy | `t2_sft_full_s{13,2,3}_greedy` | 0.5623 / 0.5695 / 0.5719 |
| Flan-T5-large full | `t3_flan_t5_large_full_s13` | 0.5358 |

Ghi chú:
- Nguồn: Micro-F1, Macro-F1, Exact-set, Seen/Unseen, Unparse lấy từ khoá `part2_agg` của
  [`metrics/notebook_T_summary_part2.json`](metrics/notebook_T_summary_part2.json); Micro-P/R tính từ các dòng
  `t1_*`, `t2_*`, `t3_*` của [`metrics/registry_part2.csv`](metrics/registry_part2.csv).
- Backbone của bốn dòng đầu là `Qwen/Qwen3-4B` (4.02B tham số) + LoRA r16 (33.03M tham số train), huấn luyện
  trên toàn bộ train (`full`), chọn checkpoint theo val.
- Consensus: K = 8 mẫu từ cùng một checkpoint (T = 0.65, top-p 0.9, top-k 20), giữ triple có tỉ lệ phiếu ≥ τ; không
  triple nào đạt τ thì giữ triple phiếu cao nhất.
- (*) Flan-T5-large trên test chỉ có **1 seed**; không được ghép với số val 3 seed của nó (0.9150, mục 2). So
  cùng điều kiện (SFT greedy s13 − Flan s13) chênh **+0.0265**. Flan-T5 đã thấy WebNLG train trong quá trình
  instruction tuning (FLAN), xem [`docs/lessons_learned.md`](../docs/lessons_learned.md).
- Unparse = tỉ lệ output không parse được thành triple nào.
- Scorer: `kgt.eval` (`quotes="strip"`, chuẩn hoá kiểu WebNLG). Scorer strict `src/eval/metrics.py` của nhóm cho
  số thấp hơn khoảng 0.005 (val) / 0.012 (val_hard) trên cùng dự đoán, xem
  [`docs/scorer_crosscheck.md`](../docs/scorer_crosscheck.md).

### 1.1. Theo số triple vàng và theo category unseen (test, micro-F1, 3 seed)

Lấy từ `breakdown` (`by_size`, `by_category`) trong [`metrics/t{1,2}_*/consensus_summary.json`](metrics/) của các run
`t1_grpo_v2_full_s{13,2,3}` và `t2_sft_full_s{13,2,3}`; Consensus là `best_vote` ở τ = 0.625.

| Cấu hình | 1 triple (n = 1,013) | 2 triple (n = 1,026) | ≥ 3 triple (n = 3,111) | MusicalWork (838) | Film (779) | Scientist (744) |
|---|---:|---:|---:|---:|---:|---:|
| **GRPO v2 + Consensus** | **0.5475 ± 0.0081** | **0.6642 ± 0.0079** | **0.6387 ± 0.0107** | **0.1596 ± 0.0067** | **0.4216 ± 0.0121** | **0.4973 ± 0.0027** |
| GRPO v2 greedy | 0.5408 ± 0.0074 | 0.6491 ± 0.0051 | 0.6086 ± 0.0089 | 0.1448 ± 0.0090 | 0.4070 ± 0.0166 | 0.4807 ± 0.0071 |
| SFT + Consensus | 0.5120 ± 0.0110 | 0.6156 ± 0.0022 | 0.6077 ± 0.0011 | 0.1375 ± 0.0087 | 0.4044 ± 0.0177 | 0.4578 ± 0.0068 |
| SFT greedy | 0.5034 ± 0.0134 | 0.5961 ± 0.0061 | 0.5686 ± 0.0042 | 0.1222 ± 0.0099 | 0.3798 ± 0.0213 | 0.4402 ± 0.0085 |

Cách đọc: văn bản chỉ có 1 triple có F1 thấp nhất (≈ 0.55 so với ≈ 0.64–0.66), nhưng một phần là do thành phần
category: 66% văn bản 1 triple thuộc category unseen (671/1,013, so với 46% trên toàn test). Tách theo seen/unseen
(tính lại từ `results/predictions/`, GRPO v2 + Consensus, 3 seed), xu hướng khác nhau: ở category seen, 1 triple
vẫn thấp nhất (0.710 / 0.819 / 0.827 cho 1 / 2 / ≥ 3 triple); ở category unseen thì ngược lại (0.467 / 0.430 / 0.329). Consensus tăng nhiều
nhất ở nhóm ≥ 3 triple (+0.030 với GRPO, +0.039 với SFT) và ít nhất ở nhóm 1 triple (+0.007 / +0.009). Ba category
unseen chênh nhau rất lớn: MusicalWork chỉ ≈ 0.16 trong khi Scientist ≈ 0.50.

## 2. Validation (`n = 4,464`, toàn bộ val chính thức)

| Cấu hình | `run_id` (s13 / s2 / s3) | Micro-F1 từng seed | Micro-F1 | Macro-F1 | Exact-set |
|---|---|---|---:|---:|---:|
| GRPO v2 full + Consensus (`τ = 0.625`) | `h1b_grpo_v2_full_s{13,2,3}_cons_k8` | 0.9537 / 0.9535 / 0.9520 | 0.9531 ± 0.0009 | 0.9527 ± 0.0009 | 0.8486 ± 0.0020 |
| GRPO v2 full greedy | `f2_grpo_v2_full_s{13,2,3}` | 0.9509 / 0.9506 / 0.9511 | 0.9509 ± 0.0003 | 0.9522 ± 0.0007 | 0.8513 ± 0.0018 |
| SFT full + Consensus (`τ = 0.625`) | `h1c1_sft_full_s{13,2,3}_cons_k8` | 0.9525 / 0.9541 / 0.9525 | 0.9530 ± 0.0009 | 0.9532 ± 0.0004 | 0.8483 ± 0.0018 |
| SFT full greedy | `e2_qwen3_4b_lora_full_s{13,2,3}` | 0.9506 / 0.9516 / 0.9507 | 0.9510 ± 0.0006 | 0.9523 ± 0.0003 | 0.8502 ± 0.0010 |
| Flan-T5-large full greedy | `b_flan_t5_large_full_s{13,2,3}` | 0.9123 / 0.9170 / 0.9157 | 0.9150 ± 0.0024 | 0.9138 ± 0.0028 | 0.7934 ± 0.0047 |

Cách đọc: val gần như chỉ có entity đã thấy (mọi category đều có trong train), nên các cấu hình Qwen3-4B bão hoà
ở ~0.95 và **không phân biệt được** GRPO với SFT. Khác biệt chỉ lộ ra ở `val_hard` (tập tự dựng, mục 4) và ở phần
unseen của test. Bảng trên dùng greedy của chính run huấn luyện; các run Consensus đo lại greedy trên GPU khác
(RTX PRO 6000 96 GB) và chỉ dùng số đó để so cặp vote với greedy.

## 3. Kiểm định trên test

### 3.1. Paired t theo seed (df = 2, ghép theo seed 13/2/3, trên micro-F1 test)

| So sánh (A − B) | Δ từng seed (s13 / s2 / s3) | Mean Δ | p (hai phía) | Seed dương |
|---|---|---:|---:|---:|
| GRPO+Cons − SFT+Cons | +0.0397 / +0.0392 / +0.0219 | +0.0336 ± 0.0101 | 0.029 | 3/3 |
| GRPO greedy − SFT greedy | +0.0505 / +0.0456 / +0.0283 | +0.0415 ± 0.0117 | 0.025 | 3/3 |
| GRPO+Cons − GRPO greedy | +0.0285 / +0.0268 / +0.0242 | +0.0265 ± 0.0022 | 0.002 | 3/3 |
| SFT+Cons − SFT greedy | +0.0393 / +0.0332 / +0.0306 | +0.0344 ± 0.0045 | **0.006** | 3/3 |
| GRPO+Cons − SFT greedy | +0.0790 / +0.0724 / +0.0525 | +0.0680 ± 0.0138 | 0.013 | 3/3 |

(Δ tính từ số registry đã làm tròn 4 chữ số; p chính xác cho df = 2: `p = 1 − |t| / sqrt(2 + t²)`, đã đối chiếu
với `scipy.stats.ttest_rel`.)

### 3.2. Paired bootstrap theo văn bản ([`metrics/notebook_T_bootstrap.json`](metrics/notebook_T_bootstrap.json), 2,000 lần, seed 0)

| So sánh (A vs B) | s13: Δ [CI 95%] | s2: Δ [CI 95%] | s3: Δ [CI 95%] |
|---|---|---|---|
| GRPO+Cons vs SFT+Cons | +0.0397 [+0.0340, +0.0456] | +0.0391 [+0.0334, +0.0448] | +0.0219 [+0.0176, +0.0267] |
| GRPO greedy vs SFT greedy | +0.0505 [+0.0449, +0.0565] | +0.0456 [+0.0397, +0.0513] | +0.0284 [+0.0240, +0.0330] |
| GRPO+Cons vs GRPO greedy | +0.0285 [+0.0251, +0.0319] | +0.0267 [+0.0237, +0.0301] | +0.0242 [+0.0212, +0.0271] |
| SFT+Cons vs SFT greedy | +0.0393 [+0.0358, +0.0430] | +0.0332 [+0.0298, +0.0367] | +0.0307 [+0.0273, +0.0339] |
| GRPO+Cons vs SFT greedy | +0.0790 [+0.0730, +0.0853] | +0.0723 [+0.0662, +0.0783] | +0.0526 [+0.0480, +0.0573] |

**Lưu ý:** trường `win_rate_a` trong file JSON, trường `p_better` trong các `consensus_summary.json` (và chữ `p=`
mà `kgt.llm.eval_consensus`, Notebook F1/H1 in ra), cùng cột `win(A>B)` của Notebook T, đều là **tỉ lệ lần resample
mà A > B**, **không phải p-value**. Kiểm định thống kê ở cấp seed là paired t ở mục 3.1. Bootstrap theo văn bản chưa tính đến việc 5,150 văn bản chỉ có 1,779 triple set (các
văn bản cùng triple set không độc lập). Lấy mẫu lại theo cụm triple set trên cùng dự đoán (2,000 lần, seed 0) cho
hai so sánh GRPO+Cons vs SFT+Cons và GRPO+Cons vs GRPO greedy ở 3 seed: CI rộng hơn 10–36% nhưng vẫn không chứa 0
ở cả 6 phép so (ví dụ s3, GRPO+Cons vs SFT+Cons: [+0.0176, +0.0267] thành [+0.0169, +0.0275]); các so sánh khác
chưa đo lại theo cụm.

### 3.3. Cách đọc

- **GRPO v2 > SFT** trên test, 3/3 seed, cả greedy (p = 0.025) lẫn khi có Consensus (p = 0.029). Theo ablation
  trên val_hard (mục 4 và [`docs/approach.md`](../docs/approach.md)), GRPO không EntitySwap (Δ +0.0057) và SFT có
  EntitySwap (Δ −0.0068) đều không tạo ra mức tăng tương tự. Điều này **gợi ý** vai trò của EntitySwap khi làm prompt
  RL, chưa xác nhận tính cần thiết hoặc tương tác RL × EntitySwap (cả hai ablation chỉ có 1 seed).
- **Consensus > greedy** cho cả hai backbone, 3/3 seed (GRPO p = 0.002, SFT p = 0.006). Đổi lại, Consensus tốn
  khoảng **8× suy luận** (K = 8 mẫu), macro-F1 chỉ tăng +0.0030 (GRPO) / +0.0026 (SFT), và **exact-set giảm** ở
  3/3 seed với GRPO (−0.0039 / −0.0033 / −0.0029). Vì vậy Consensus không tốt hơn trên mọi metric (xem thêm §9).
- **GRPO × Consensus bổ trợ nhưng sub-additive**: Consensus tăng +0.0344 trên SFT nhưng chỉ +0.0265 trên GRPO;
  tương tác = −0.0079 (theo seed −0.0108 / −0.0064 / −0.0064). Phần lợi của hai kỹ thuật chồng lên nhau một phần.
- Khoảng cách seen/unseen rất lớn (0.82 vs 0.36): mô hình chủ yếu mạnh ở category đã thấy; khó khăn chính còn lại
  là đặt tên predicate mới và entity lạ (xem [`docs/lessons_learned.md`](../docs/lessons_learned.md)).

## 4. Thí nghiệm sau khi khoá test (†) — **chỉ val, không thay mô hình chính**

Notebook I chạy **sau** lần test duy nhất, với quy tắc quyết định ghi trước khi chạy, chỉ chấm `val` (1,000 văn bản, `eval_seed 0`, **khác**
tập 4,464 ở mục 2) và `val_hard`. Recipe a2 trên `fit` (LoRA r16 α32, lr 2e-4, batch 16, 2 epoch); so sánh bằng
greedy đo cùng đường `eval_consensus` với i0 (adapter a2). Lần 1: seed 13; lần 2: seed 2 và 3 cho cả hai cánh của i1.

| † Thí nghiệm | `run_id` | Kết quả |
|---|---|---|
| SFT + EntitySwap 0.5 | `i2_qwen3_4b_sft_swap05_fit_s13`, `i2c_qwen3_4b_sft_swap05_cons_k8` | val_hard 0.5037 so với i0 0.5106 (−0.0068, 1 seed): EntitySwap trong SFT không tái tạo mức tăng của GRPO |
| Qwen3-4B-Instruct-2507, cùng recipe | `i1_*`, `i1c_*` (lần 1); `i1b_*`, `i1bc_*` (lần 2) | val_hard +0.0231 / +0.0275 / +0.0421 → **+0.0309 ± 0.0100, 3/3 seed, p = 0.033**; val +0.0059 ± 0.0038, p = 0.117 |
| 5-shot, không train (n = 300) | `i3_probe_qwen3_4b_5shot`, `i3_probe_qwen3_4b_instruct2507_5shot` | val 0.3062 / 0.2986, val_hard 0.2748 / 0.2731: không có dấu hiệu đã thuộc WebNLG |

Theo quy tắc đặt trước, **Instruct-2507 tốt hơn trên val_hard**. Đây là bằng chứng val thu được sau khi khoá
test; mô hình chính **không** đổi vì không còn test sạch để chấm lại. Số greedy cùng đường nằm ở
`metrics/i*/consensus_summary.json` (khoá `splits.<split>.greedy`); số vote và SFT của từng run `i*` ở
[`metrics/registry_part2.csv`](metrics/registry_part2.csv).

## 5. Ngưỡng τ và các lựa chọn khoá trước test

- τ = 0.625 (5/8 phiếu) chọn trên val/val_hard trước khi mở test. Quy tắc đặt trước: chỉ chuyển sang τ = 0.750 nếu
  val_hard cao hơn ở 3/3 seed với mean ≥ +0.004; kết quả +0.0062 / +0.0068 / −0.0031 → không đạt, giữ 0.625.
- Notebook T truyền đúng một giá trị `--taus 0.625`, không quét τ trên test
  ([`metrics/notebook_T_summary_part2.json`](metrics/notebook_T_summary_part2.json) ghi `locked_tau = 0.625`).

## 6. Thời gian GPU của mô hình cuối

Cột "Train" và GPU khớp cột `train_minutes`, `gpu` của [`metrics/registry_part2.csv`](metrics/registry_part2.csv);
"Wall" (chỉ ghi cho các run test) lấy từ `wall_minutes` trong `consensus_summary.json`: toàn bộ tiến trình gồm tải
model, sinh greedy và K mẫu, chấm điểm. "Train" là thời gian của vòng huấn luyện (không gồm chấm val giữa chừng).

| Bước | `run_id` | GPU | Train (phút) | Wall (phút) |
|---|---|---|---:|---:|
| SFT LoRA full, 3 epoch | `e2_qwen3_4b_lora_full_s13` | A100-SXM4-40GB (bs 8 × grad-accum 2, gradient checkpointing; dừng ở 5,541/6,645 step) | 120.0 | — |
| | `e2_qwen3_4b_lora_full_s2` | A100-SXM4-80GB (bs 16) | 55.8 | — |
| | `e2_qwen3_4b_lora_full_s3` | A100-SXM4-80GB (bs 16) | 55.8 | — |
| GRPO v2 full, 160 step | `f2_grpo_v2_full_s13` | A100-SXM4-80GB | 112.4 | — |
| | `f2_grpo_v2_full_s2` | A100-SXM4-80GB | 115.1 | — |
| | `f2_grpo_v2_full_s3` | A100-SXM4-80GB | 118.6 | — |
| Test: greedy + K = 8 mẫu, GRPO v2 | `t1_grpo_v2_full_s{13,2,3}` | A100-SXM4-80GB | — | 70.1 / 72.4 / 69.1 |
| Test: greedy + K = 8 mẫu, SFT | `t2_sft_full_s13` | A100-SXM4-80GB | — | 75.6 |
| | `t2_sft_full_s{2,3}` | RTX PRO 6000 96GB | — | 21.6 / 20.2 |

- Mỗi seed của mô hình chính: SFT 55.8 phút train (A100-80GB; 120 phút trên A100-40GB) cộng GRPO v2 112–119 phút
  train.
- Trên test, riêng phần sinh K = 8 mẫu tốn gấp 6.7–7.4 lần phần greedy với các run GRPO trên A100-80GB
  (`k_sample_seconds` 3,597–3,734 s so với `greedy_gen_seconds` 492–555 s trong `consensus_summary.json`), khớp với ước
  lượng ~8× chi phí suy luận của Consensus.
- Nhật ký loss / reward / val theo step của 6 run huấn luyện ở [`logs/`](logs/README.md).

## 7. Dự đoán

[`predictions/`](predictions/README.md) chứa dự đoán greedy và vote của 6 run Qwen3-4B ở mục 1, đúng các dự đoán đã
cho ra số trong bảng.

## 8. Hạn chế đã biết

- **val_hard:** 18 triple set xuất hiện ở cả `fit` và phần held-out (khác category), chiếm 7/1,000 mẫu val_hard; bỏ
  chúng thì micro-F1 giảm 0.0011–0.0012 ở mọi run đo được, chênh lệch giữa các cấu hình đổi dưới 0.0001.
- **EntitySwap:** ánh xạ thay theo từng từ, nên một entity không có nguyên văn trong văn bản nhưng chung từ với entity
  được chọn cũng bị đổi tên (`United_States` thành `Atlted_States` trong khi văn bản ghi "US"). Một kiểm tra heuristic
  đánh dấu 775/27,561 lượt swap trên train (có dương tính giả); tác động lên mô hình đã huấn luyện chưa đo.
- **Scorer:** quy tắc bỏ ngoặc cuối object (theo script chính thức) có thể tính đúng triple khác qualifier với gold;
  mức ảnh hưởng trên test chưa đo chặt.
- **Đối chứng SFT tiếp** (`approach.md` §4): 4,800 mẫu, bằng ngân sách prompt *dự kiến* của GRPO (300 step × 16);
  GRPO thực tế dừng ở 158 step (158 × 16 = 2,528 lượt prompt danh nghĩa, chưa tính lọc và lấy mẫu lại), và hai bên
  không cùng thời gian GPU.
- **Ablation trên `fit`:** noswap, oldrew, i2 chỉ 1 seed; các run GRPO trên `fit` không hoàn toàn cùng cấu hình.
- **Consensus trên val:** `best_tau` được chọn trên chính dữ liệu đang chấm, nên số Consensus trên val là giá trị tốt
  nhất trên lưới τ (lạc quan nhẹ). Test chỉ dùng τ = 0.625 khoá trước.
- **Tái lập:** base model không ghim revision (xem README, mục Cài đặt).

## 9. Test Text-to-RDF chính thức WebNLG+ 2020 (đánh giá bổ sung)

Cùng 6 adapter ở mục 1, giữ nguyên K = 8, T, top-p, τ = 0.625 và prompt, chấm trên test Text-to-RDF chính thức
WebNLG+ 2020 (2,155 văn bản; 606 Seen, 457 Unseen Entities, 1,092 Unseen Categories; gần như không trùng test GEM:
27/745 triple set) bằng script đánh giá chính thức (`WebNLG/WebNLG-Text-to-triples`, commit `6a40950`). Chạy một
lần trên A100-80GB (4.6 giờ cho 6 run × greedy/Consensus và phần chấm điểm). Số liệu đầy đủ (Strict / Partial /
Ent_type, P / R, từng seed): [`metrics/official2020_test_summary.json`](metrics/official2020_test_summary.json).

Exact F1 của script chính thức là metric **theo phần tử** (subject / predicate / object được ghép cặp và chấm riêng),
không so trực tiếp với micro-F1 triple đầy đủ ở mục 1. Script xử lý dấu `"` không đối xứng giữa dự đoán và gold, nên
báo hai cách xuất: bỏ dấu `"` khỏi output (cách chính; gold làm dự đoán đạt 0.9997) và giữ nguyên output (gold đạt
0.9774).

| Cấu hình (3 seed) | Exact F1, bỏ `"` | Seen | Unseen Ent. | Unseen Cat. | Exact F1, giữ `"` | Micro-F1 `kgt.eval` |
|---|---:|---:|---:|---:|---:|---:|
| **GRPO v2 + Consensus** (mô hình chính) | **0.7392 ± 0.0032** | 0.9297 ± 0.0036 | 0.7607 ± 0.0051 | 0.5821 ± 0.0073 | 0.7150 ± 0.0027 | **0.6296 ± 0.0070** |
| GRPO v2 greedy (*) | **0.7583 ± 0.0043** | 0.9315 ± 0.0027 | 0.7924 ± 0.0075 | 0.6142 ± 0.0080 | 0.7337 ± 0.0038 | 0.6064 ± 0.0098 |
| SFT + Consensus | 0.7113 ± 0.0091 | 0.9284 ± 0.0034 | 0.6948 ± 0.0202 | 0.5518 ± 0.0098 | 0.6870 ± 0.0093 | 0.5934 ± 0.0051 |
| SFT greedy (*) | 0.7307 ± 0.0070 | 0.9248 ± 0.0068 | 0.7507 ± 0.0053 | 0.5813 ± 0.0123 | 0.7061 ± 0.0065 | 0.5631 ± 0.0089 |

Cách đọc:
- **GRPO v2 > SFT** cũng đúng trên test này: GRPO+Cons − SFT+Cons = +0.0307 / +0.0198 / +0.0332 (s2 / s3 / s13).
- **Consensus thấp hơn greedy trên Exact F1** ở 3/3 seed cho cả hai mô hình (s2 / s3 / s13: GRPO −0.0214 / −0.0141 / −0.0218;
  SFT −0.0263 / −0.0112 / −0.0209), trong khi micro-F1 triple đầy đủ vẫn tăng (+0.018 đến +0.034). Consensus sinh ít
  triple hơn (6,181–6,488 so với 6,945 triple vàng; greedy 7,086–7,284). Giả thuyết: triple bị bỏ được 0 điểm,
  còn triple gần đúng (đúng subject/object, sai predicate) vẫn được điểm một phần trên metric phần tử, nên bộ lọc
  thiên về precision bị phạt. Kết luận về Consensus vì vậy phụ thuộc metric; mô hình chính không đổi.
- Unseen Categories (0.58) vẫn là phần yếu nhất, cùng xu hướng với test GEM.

(*) Ở greedy seed 2, script chính thức không chạy xong trên file full và Unseen Entities: một văn bản có 13 (GRPO) /
19 (SFT) triple dự đoán làm bước duyệt mọi hoán vị bùng nổ. 8 file điểm này được chấm bằng cùng script, chỉ thay bước
duyệt hoán vị bằng cách tìm tương đương (bỏ các hoán vị trùng nhau của phần đệm); cách này cho kết quả trùng khớp với
script gốc trên 96 file điểm còn lại.
