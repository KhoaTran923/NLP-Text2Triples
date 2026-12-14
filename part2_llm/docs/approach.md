# Phương pháp — Bài 2: SFT một LLM < 6B cho Text-to-Triples

Ký hiệu mức bằng chứng: **[đã đo]** = có số trong registry/log của run; **[giả thuyết]** = suy luận hoặc giải thích
chưa được kiểm chứng bằng thí nghiệm riêng. Số liệu đầy đủ kèm `run_id` ở [`../results/summary.md`](../results/summary.md);
các dòng registry được dẫn ở [`../results/metrics/registry_part2.csv`](../results/metrics/registry_part2.csv).

## 1. Bài toán và định dạng output

- **Input:** một đoạn văn tiếng Anh (WebNLG+ 2020, bản GEM `web_nlg` cấu hình `en`).
- **Output:** tập triple `(subject, predicate, object)` theo dạng DBpedia, ví dụ
  `Agremiação_Sportiva_Arapiraquense | league | Campeonato_Brasileiro_Série_C`.
- Định dạng sinh: `gem`, một triple một dòng `subject | predicate | object` (`kgt.llm.format.linearize`).
- Prompt (chat template của Qwen3, `enable_thinking=false`, lý do ở mục 2.1): system message lấy nguyên văn từ
  `kgt.llm.format.instruction`, user message là đoạn văn. Prompt lúc train và lúc sinh do cùng một hàm tạo ra
  (`encode_prompt`).

  > Extract every knowledge-graph triple (subject, predicate, object) that the text states. Write entities like
  > Wikipedia page titles and predicates like DBpedia properties in camelCase (for example birthPlace). Write one
  > triple per line as: subject | predicate | object. Output only the triples, nothing else.
- Độ dài: lúc train, prompt + câu trả lời tối đa `max_length = 512` token (mẫu dài hơn bị bỏ chứ không cắt; với
  Qwen3-4B trên `full` không mẫu nào bị bỏ); lúc sinh tối đa `max_new_tokens = 224` token. Trên val 4,464 của
  `e2_qwen3_4b_lora_full_s13`, output greedy trung bình 46.6 token và không văn bản nào chạm trần **[đã đo,
  `result.json` của run]**.
- **Vì sao chọn `gem` (A1):** so ba định dạng trên cùng Qwen3-0.6B full FT, `fit`, 2 epoch với trần 40 phút trên L4,
  1 seed (`g2_a1_{gem,rebel,json}_s13`) **[đã đo]**:

  | Định dạng | val | val_hard | Token output trung bình (val) | Step chạy được trong 40 phút |
  |---|---:|---:|---:|---:|
  | **`gem`** `s \| p \| o` mỗi dòng | **0.8188** | 0.2813 | **45.4** | **3,198 / 3,720** |
  | `rebel` `<triplet> s <subj> o <obj> p` | 0.8032 | 0.2836 | 53.1 | 2,645 / 3,720 |
  | `json` danh sách object | 0.8058 | 0.2934 | 84.9 | 2,434 / 3,720 |

  `gem` có val cao nhất và output ngắn nhất (ngắn hơn `json` gần 1.9×), nên rẻ hơn cho rollout GRPO (16 × 8 mẫu mỗi
  step) và cho K = 8 mẫu của Consensus; mỗi dòng là một triple nên parse và vote theo triple đơn giản. `json` cao hơn
  0.012 trên val_hard, nhưng chỉ 1 seed và ba run dừng ở số step khác nhau, nên đây không phải so sánh chặt.
- **Metric** (`kgt.eval`, chuẩn hoá khoá trước run đầu tiên, `quotes="strip"`): micro P/R/F1 trên triple đầy đủ,
  macro-F1 theo văn bản, exact-set accuracy, tỉ lệ unparse, tách seen/unseen category và số triple 1/2/≥3.
- **Dữ liệu:** train 35,426 mẫu (một văn bản một mẫu); val 4,464; test 5,150. Ngoài val chính thức, nhóm dựng
  `val_hard`: giữ hai category WrittenWork + Politician khỏi train (5,681 mẫu), train trên phần còn lại (`fit`,
  29,745 mẫu) và chấm trên phần giữ lại. Lý do: val chính thức gần như không có entity lạ, còn test có 3 category
  hoàn toàn mới (MusicalWork, Film, Scientist; 2,361/5,150 văn bản) **[đã đo]**. `val_hard` chỉ dùng để chọn
  thiết kế/ablation; mô hình cuối train trên toàn bộ train và chọn checkpoint theo val chính thức.

## 2. Chọn backbone: Qwen3-4B + LoRA

So sánh trên `fit`, 2 epoch, 1 seed, 1,000 val + 1,000 val_hard (micro-F1) **[đã đo]**:

| Model | Tham số | val | val_hard | Ghi chú |
|---|---:|---:|---:|---|
| Qwen3-0.6B full FT | 0.60B | 0.8188 | 0.2813 | |
| Qwen2.5-1.5B full FT | 1.54B | 0.8375 | 0.3376 | |
| Qwen3-1.7B full FT / LoRA | 1.72B | 0.8417 / 0.8327 | 0.3457 / 0.4133 | LoRA giữ val_hard tốt hơn full FT |
| Qwen2.5-3B-Instruct LoRA | 3.12B | 0.8660 | 0.5306 | chạy sau khi đã chọn backbone, 1 seed; +0.021 val_hard so với Qwen3-4B chưa kiểm 3 seed; license Qwen Research, không phải Apache-2.0 |
| Flan-T5-large full FT | 0.78B | 0.8755 | 0.6715 (*) | (*) không hợp lệ: nhiễm FLAN, xem dưới |
| t5-v1_1-large full FT (đối chứng không FLAN) | 0.78B | 0.7688 / 0.7889 | 0.3713 / 0.2432 | hai cấu hình lr/epoch |
| **Qwen3-4B LoRA r16 — chọn** | 4.02B (+33.0M LoRA) | 0.8672 | 0.5099 | unparse 0.0000 |
| Qwen3-4B LoRA r32 | | 0.8616 | 0.4723 | r32 chỉ chạy 2,853/3,720 step do giới hạn thời gian, 1 seed: chưa phải so sánh công bằng |

Lý do chọn (khoá trước test):
- **Dưới 6B** theo yêu cầu đề; giấy phép Apache-2.0.
- **Flan-T5 bị loại khỏi vai trò mô hình chính**: Flan-T5 đã học WebNLG train trong bộ dữ liệu FLAN (đọc từ paper
  và mã nguồn FLAN, kiểm thêm bằng probe zero-shot: Flan-T5-large gốc trả nguyên văn 89.3% triple vàng của
  val_hard, n = 300) **[đã đo]**. Vì vậy val_hard của mọi biến thể Flan-T5 không đo được tổng quát hoá. Đối chứng
  t5-v1_1-large (cùng kiến trúc, không FLAN) chỉ còn 0.24–0.37 trên val_hard **[đã đo]**. Ngoài ra tokenizer T5
  không viết được ký tự có dấu: 5.6% mẫu val có `<unk>` **[đã đo]**.
- Trên toàn bộ val (4,464), Qwen3-4B SFT full (0.9510 ± 0.0006) hơn Flan-T5-large full (0.9150 ± 0.0024), 3 seed
  mỗi bên **[đã đo]**.
- **LoRA thay vì full FT**: full FT 4B cần ~16 byte/tham số cho trọng số fp32 + gradient + 2 moment AdamW (~64 GB)
  trước cả activation **[giả thuyết, ước lượng số học]**; ở 1.7B, LoRA còn cho val_hard cao hơn full FT +0.0676
  **[đã đo, 1 seed]**.

### 2.1. Baseline không fine-tune và lý do tắt thinking

Chấm greedy trên 300 văn bản val / val_hard, không train, 1 seed **[đã đo]**:

| Model, cách prompt (`run_id`) | val | val_hard | Ghi chú |
|---|---:|---:|---|
| Qwen3-1.7B zero-shot, không thinking (`a4_nothink`) | 0.0893 | 0.0903 | unparse 12.3% trên val |
| Qwen3-1.7B zero-shot, thinking (`a4_think`) | 0.0700 | — | trung bình 819 token sinh mỗi văn bản, 12% chạm `max_new_tokens` |
| Qwen3-1.7B 5-shot, không thinking (`a4_nothink_5shot`) | 0.2408 | 0.2235 | |
| Qwen3-4B 5-shot (`i3_probe_qwen3_4b_5shot`, †) | 0.3062 | 0.2748 | chạy sau khi khoá test |
| Qwen3-4B-Instruct-2507 5-shot (`i3_probe_qwen3_4b_instruct2507_5shot`, †) | 0.2986 | 0.2731 | chạy sau khi khoá test |

- Không fine-tune thì kém xa SFT (Qwen3-4B LoRA trên `fit`: 0.8672 / 0.5099 ở bảng trên, đo trên 1,000 văn bản
  nên chỉ so được về độ lớn).
- **`enable_thinking=false`**: bật thinking không tăng F1 (0.0700 so với 0.0893) mà số token sinh tăng khoảng 20×
  (819 so với 42) **[đã đo]**. Chi phí đó nhân lên ở GRPO (8 rollout cho mỗi prompt) và Consensus (K = 8 mẫu), nên
  mọi run SFT/GRPO/Consensus đều tắt thinking.

## 3. Công thức SFT

- `Qwen/Qwen3-4B`, LoRA r = 16, α = 32, dropout 0.05 trên các projection `q/k/v/o/gate/up/down_proj`.
- Loss chỉ tính trên phần câu trả lời: nhãn của prompt là −100, answer kết thúc bằng **một** EOS.
- Thăm dò trên `fit`: 2 epoch, batch 16, lr 2e-4 (`configs/llm/a2_qwen3_4b_lora.yaml`).
- Mô hình cuối (`e2_qwen3_4b_lora_full_s{13,2,3}`): train `full` (35,426 mẫu), 3 epoch, effective batch 16, chấm
  toàn bộ 4,464 val sau mỗi epoch, giữ epoch tốt nhất theo val. Seed 13 chạy trên A100-40GB với bs 8 × grad-accum
  2 + gradient checkpointing và dừng ở 5,541/6,645 step do giới hạn thời gian; seed 2, 3 chạy đủ 6,645 step với
  bs 16 **[đã đo]**.
- Greedy decoding, `max_new_tokens = 224`; mọi tham số sinh được ghim (không dùng `generation_config` mặc định của
  Qwen vốn bật sampling).

## 4. Cải tiến 1: GRPO v2 với EntitySwap làm prompt RL

GRPO (Group Relative Policy Optimization, Shao et al. 2024, DeepSeekMath) tối ưu thẳng reward tính bằng metric của
dự án thay vì sao chép từng token của một chuỗi vàng (SFT). Với mỗi prompt, model lấy mẫu `G` câu trả lời, chấm
reward, lấy trung bình nhóm làm baseline và tăng xác suất các câu trả lời tốt hơn trung bình nhóm
(`src/kgt/llm/grpo.py`). Bản v2 dùng cho mô hình chính (`configs/llm/e_grpo_v2_qwen3_4b.yaml`, chạy với 160 step trên
`full`):

- **Khởi tạo** từ adapter SFT full của cùng seed (`e2_*`); 160 step × 16 prompt × 8 rollout; lr 1e-5, warm-up 10
  step; rollout T = 1.0, top-p 1.0.
- **Reward**: `0.85·F1_triple + 0.15·F1_pair(s,o) − 0.15·dup − 0.10·overgen`; trọng số F1 predicate riêng = 0 (tránh
  thưởng predicate bịa); output không parse được = −0.2. Mọi thành phần F1 gọi `kgt.eval`.
- **Dr. GRPO** (Liu et al. 2025): advantage `A_i = r_i − mean(r)`, không chia std.
- **DAPO dynamic sampling** (Yu et al. 2025): nhóm mà mọi reward bằng nhau (không có tín hiệu) được lấy mẫu lại, tối
  đa 2 vòng.
- **KL về policy SFT ban đầu**, β = 0.02, tính chính xác trên toàn vocab tại các vị trí đã sinh.
- **EntitySwap 0.5** (`kgt.augment.EntitySwapper`): mỗi entity viết nguyên văn trong prompt RL được đổi tên với xác
  suất 0.5, nhất quán trong cả văn bản và triple vàng, bằng tên bịa ghép từ từ vựng entity của train. Động cơ: SFT đã đạt ~97% F1 trên chính train nên
  nhiều nhóm rollout có reward bằng nhau và không cho gradient. Ở GRPO v1 trên Qwen3-1.7B (không EntitySwap, không
  dynamic sampling), tỉ lệ nhóm có tín hiệu (reward không đồng đều) trung bình chỉ 0.618 / 0.593 / 0.602
  (`c_grpo_s{13,2,3}`) **[đã đo]**; entity lạ buộc model phải chép entity từ văn bản thay vì nhớ. GRPO v2 full giữ tỉ
  lệ này ở 0.970 / 0.966 / 0.971 (`f2_grpo_v2_full_s{13,2,3}`, sau dynamic sampling) **[đã đo]**.
- Chọn checkpoint theo val (eval mỗi 80 step); checkpoint được chọn: step 80 / 80 / 160 cho seed 13 / 2 / 3
  **[đã đo]**.

Ablation trên `fit`, so với SFT, val_hard 1,000 mẫu (1 seed trừ khi ghi khác) **[đã đo]**:

| Cấu hình | val_hard | Δ so với SFT |
|---|---:|---|
| SFT (adapter a2, `a2_qwen3_4b_lora`) | 0.5099 | — |
| SFT tiếp thêm 4,800 mẫu (`f1c_sft_ctrl_qwen3_4b_s13`, ‡) | 0.5094 | −0.0005, không có ý nghĩa |
| GRPO v2 **không** EntitySwap (`g3_grpo_v2_noswap_s13`) | 0.5156 | +0.0057, không có ý nghĩa |
| GRPO v2 reward cũ, có EntitySwap (`g3_grpo_v2_oldrew_s13`) | 0.5393 | +0.0294 |
| **GRPO v2** (3 seed: `f1c_grpo_v2_qwen3_4b_s13`, `g3_grpo_v2_fit_s{2,3}`) | **0.5433 ± 0.0050** | thắng SFT ở 3/3 seed |
| SFT + EntitySwap 0.5 làm dữ liệu SFT (`i2`, †; greedy cùng đường `i2c`) | 0.5037 | −0.0068 so với greedy cùng đường của a2 (`i0`, 0.5106) |

‡ Số mẫu bằng ngân sách prompt *dự kiến* của GRPO (300 step × 16; thực tế GRPO dừng ở 158 step, tức 2,528 lượt
prompt danh nghĩa chưa tính lọc và lấy mẫu lại), **không** cùng thời gian GPU: SFT train 6.4
phút cho 300 step; GRPO v2 s13 train 110.7 phút và dừng ở 158/300 step do giới hạn thời gian (khoảng 17× thời gian
train). Đối chứng này chỉ cho biết lần SFT tiếp này không cải thiện, chưa loại trừ lợi ích của việc dùng thêm compute
nói chung **[đã đo]**.

Diễn giải: ba run GRPO v2 có EntitySwap đều cao hơn run GRPO noswap duy nhất (+0.024 đến +0.033), còn dùng
EntitySwap trong SFT (1 seed) không tăng. Kết quả **gợi ý** vai trò của EntitySwap khi làm prompt RL, **chưa xác nhận**
tính cần thiết hoặc tương tác RL × EntitySwap **[đã đo; noswap, oldrew, i2 chỉ 1 seed]**. Các run không hoàn toàn cùng
cấu hình: `f1c_grpo_v2_qwen3_4b_s13` dừng ở 158 step (`update_tokens` 2048), `g3_grpo_v2_fit_s{2,3}` chạy 160 step
(`update_tokens` 8192), còn noswap/oldrew s13 chạy theo cấu hình của g3 (160 step, 8192) nhưng được so với f1c
s13, nên chính phép so này cũng lệch cấu hình; mọi run trên `fit` khởi tạo từ cùng adapter SFT
seed 13, nên ± 0.0050 có thể đánh giá thấp phương sai. Hạn chế này chỉ áp dụng cho nhánh `fit`; bảng test dùng ba
adapter SFT riêng. Cơ chế (RL học hành vi "chép entity" trên phân phối lạ) là **[giả thuyết]**. Trên test, GRPO v2 > SFT ở 3/3 seed (greedy +0.0415, p = 0.025) **[đã đo]**.

## 5. Cải tiến 2: Test-Time Triple Consensus (self-consistency voting mức triple)

Với **một** checkpoint (không trộn các seed), sinh K = 8 mẫu (T = 0.65, top-p 0.9, top-k 20), parse từng mẫu thành
tập triple đã chuẩn hoá, tính tỉ lệ mẫu chứa mỗi triple, giữ các triple có tỉ lệ ≥ τ (`kgt.consensus.consensus_vote`).
Không triple nào đạt τ thì giữ triple phiếu cao nhất. Đây là self-consistency voting (Wang et al. 2023) áp dụng ở
mức từng triple, gần với góc nhìn MBR (Bertsch et al. 2023).

- **τ chọn trên val**, khoá trước test: τ = 0.625 (5/8 phiếu). Quy tắc đặt trước: chỉ lên 0.750 nếu val_hard tốt
  hơn ở 3/3 seed với mean ≥ +0.004 → không đạt (+0.0062 / +0.0068 / −0.0031) **[đã đo]**.
- Set-MBR (chọn tập tối đa kỳ vọng F1; bản cài đặt là **xấp xỉ**, chỉ tìm trên các tập tiền tố xếp theo tỉ lệ phiếu)
  thua vote τ = 0.625 trên mọi tập → loại **[đã đo]**.
- Trên test: Consensus tăng micro-F1 cho cả SFT (+0.0344, p = 0.006) và GRPO (+0.0265, p = 0.002) **[đã đo]**.
  Đổi lại: ~8× chi phí suy luận, macro-F1 chỉ +0.003, exact-set giảm ở 3/3 seed với GRPO **[đã đo]**. Chưa có baseline
  beam-8 cùng chi phí.
- **GRPO × Consensus: bổ trợ nhưng sub-additive.** Tương tác trên test −0.0079 (−0.0108 / −0.0064 / −0.0064)
  **[đã đo]**. Giải thích khả dĩ: GRPO đã làm policy "sắc" hơn nên còn ít phương sai để vote khai thác
  **[giả thuyết]**.

## 6. Protocol thực nghiệm

1. **Chọn trên val, test GEM chạy đúng một lần.** Backbone, checkpoint, recipe GRPO và τ đều chốt trên `val`/`val_hard`.
   Notebook T chạy test một lần (2026-12-04) với `--taus 0.625` đơn trị, không quét τ trên test. Đánh giá bổ sung trên test chính thức WebNLG+ 2020
   (`results/summary.md` §9) dùng nguyên cấu hình đã khoá và không dùng để chọn lại mô hình.
2. **3 seed** {13, 2, 3} cho mọi so sánh dùng để kết luận "tốt hơn"; báo cáo mean ± std (độ lệch chuẩn mẫu).
3. **Kiểm định:** paired t theo seed (df = 2) cho kết luận cấp cấu hình; paired bootstrap theo văn bản (2,000 lần)
   cho CI 95% của từng seed. **`win` của bootstrap không phải p-value**: nó là tỉ lệ lần resample mà A > B.
4. **Mỗi lần đổi một yếu tố** so với run tham chiếu; ghi mọi run, kể cả run thất bại.
5. **Chuẩn hoá metric khoá trước run đầu tiên**; mọi số (kể cả reward RL) đi qua `kgt.eval`.
6. **Thí nghiệm sau khi khoá test** (Notebook I) được đăng ký trước (giả thuyết, ngưỡng, ngân sách), chỉ chấm val,
   đánh dấu †, và không thay mô hình chính dù thắng.

## 7. Kết quả và cách đọc

Bảng số đầy đủ (test, val, kiểm định, chi phí) ở [`../results/summary.md`](../results/summary.md).

- Hai cải tiến đều có ý nghĩa thống kê ở 3/3 seed trên test, nhưng gộp lại nhỏ hơn tổng (sub-additive).
- Val chính thức bão hoà (~0.95) và không tách được các cấu hình; `val_hard` và phần unseen của test mới cho thấy
  khác biệt. val_hard chỉ là proxy một phần của test-unseen (ví dụ subject có ngoặc giải nghĩa chiếm 4.4% ở val_hard
  so với 58% ở MusicalWork của test) **[đã đo]**.
- Khoảng cách seen 0.82 / unseen 0.36 cho thấy lỗi chính là **predicate chưa thấy** (model đặt tên khác chuẩn
  DBpedia, ví dụ `issnNumber`→`issn`, `numberOfPages`→`pageCount`) và **bỏ sót triple** **[đã đo trên val_hard]**.
- Sau khi khoá test, Qwen3-4B-Instruct-2507 cùng recipe tốt hơn Qwen3-4B trên val_hard (+0.0309 ± 0.0100, 3/3 seed,
  p = 0.033) **[đã đo, †, chỉ val]**. Đây là hướng tiếp theo, không phải kết quả test.
- Flan-T5-large chỉ là tham chiếu 1 seed và đã thấy WebNLG train khi instruction-tuning (FLAN); so cùng điều kiện
  (greedy, s13) Qwen3-4B SFT hơn +0.0265 **[đã đo]**.
