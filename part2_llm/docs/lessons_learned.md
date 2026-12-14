# Bài học kinh nghiệm — Bài 2

Ký hiệu: **[đã đo]** = có số đo từ run/log; **[giả thuyết]** = giải thích hoặc suy luận chưa kiểm chứng riêng.
Các số "val_hard" dưới đây là trên 1,000 mẫu của hai category giữ lại (xem [`approach.md`](approach.md) mục 1).

## 1. Những hướng đã thử nhưng âm hoặc không đáng giữ

Mọi thử nghiệm ở mục này chỉ chạy trên val/val_hard (phần lớn là hậu xử lý 0-GPU trên các dự đoán đã có), không
chạm test.

| Hướng thử | Kết quả | Mức |
|---|---|---|
| Hậu xử lý khác trên dự đoán đã có: kéo entity về chuỗi trong câu nguồn, lọc predicate ngoài inventory của train, kết hợp greedy với K mẫu, vote có trọng số | không cải thiện val_hard ổn định qua 3 seed; không giữ, không kèm code | [đã đo] |
| K = 16 thay cho K = 8 | +0.0013, không đáng gấp đôi chi phí | [đã đo] |
| **Set-MBR** (bản xấp xỉ, chỉ tìm trên các tập tiền tố) thay cho vote | thua vote τ = 0.625 trên mọi tập; MBR giữ quá nhiều triple nhiễu khi gặp entity lạ | [đã đo] |
| τ = 0.750 thay cho 0.625 | val_hard +0.0062 / +0.0068 / −0.0031, không đạt quy tắc 3/3 seed; trên val 4,464 ngang F1 nhưng exact-set −0.0086 | [đã đo] |
| LoRA r = 32 thay cho r = 16 (Qwen3-4B) | val_hard 0.4723 vs 0.5099 (r32 chỉ chạy 2,853/3,720 step do giới hạn thời gian, 1 seed: chưa phải so sánh công bằng) | [đã đo, 1 seed] |
| SFT tiếp thêm 4,800 mẫu (bằng ngân sách prompt dự kiến của GRPO, không cùng thời gian GPU) | −0.0005 val_hard so với SFT: lần SFT tiếp này không giúp; chưa loại trừ lợi ích của việc dùng thêm compute | [đã đo, 1 seed] |
| GRPO v2 **không** EntitySwap | +0.0057 val_hard, nhỏ so với +0.0334 của GRPO v2 có EntitySwap | [đã đo, 1 seed] |
| EntitySwap làm **dữ liệu SFT** (không RL) | −0.0068 val_hard so với greedy cùng đường của a2 | [đã đo, 1 seed, †] |

Phần headroom còn lại nằm chủ yếu ở **predicate chưa thấy**: trên val_hard, nhiều triple sai có (s, o) đúng nhưng
predicate khác chuẩn DBpedia (ví dụ `issnNumber`→`issn`, `office`→`title`, `numberOfPages`→`pageCount`). Đổi cách vote
không sửa được loại lỗi này; chỉ đổi model/huấn luyện mới chạm tới được **[giả thuyết]**.

## 2. Flan-T5: đã thấy WebNLG train khi instruction-tuning (FLAN)

- Flan-T5 đã được instruction-tune trên WebNLG train trong bộ FLAN (đọc trong paper FLAN của Chung et al. 2022 và
  Wei et al. 2021, và trong mã nguồn danh sách task của FLAN) **[đã đọc nguồn]**.
- Probe zero-shot `google/flan-t5-large` gốc bằng template của FLAN: trả nguyên văn 89.3% triple vàng của val_hard
  (732/820, n = 300) **[đã đo]**. Hệ quả: **val_hard không đo được tổng quát hoá của Flan-T5**; điểm val_hard cao
  của Flan-T5-large (0.6715) không dùng được để so với Qwen.
- Đối chứng cùng kiến trúc không qua FLAN (`google/t5-v1_1-large`) chỉ đạt 0.24–0.37 val_hard **[đã đo]**.
- Tokenizer T5 không viết được ký tự có dấu: `<unk>` ở 5.6% mẫu val **[đã đo]**; 4.59% đáp án train chứa ký tự T5
  không biểu diễn được **[đã đo]**.
- Flan-T5-large trên test chỉ có 1 seed. Đừng ghép số val 3 seed (0.9150) với số test s13; so cùng điều kiện
  (greedy s13) Qwen3-4B SFT hơn +0.0265 **[đã đo]**.
- Bài học: trước khi so sánh một model pretrained mới, kiểm danh sách task instruction-tuning của nó và chạy một
  probe zero-shot rẻ. Với Qwen3-4B, probe 5-shot không train chỉ đạt ~0.3 (i3), không có dấu hiệu đã thuộc WebNLG
  **[đã đo]**.

## 3. Ghi chú kỹ thuật để kết quả tái lập được

- **Sinh tất định.** `generation_config` mặc định của Qwen bật lấy mẫu, nên `generate_batch` ghim mọi tham số sinh, và
  mọi decode đi qua `format.decode_ids` để không phụ thuộc phiên bản `transformers`.
- **So sánh cùng đường.** Cùng một adapter chấm trên GPU khác nhau lệch khoảng ±0.001 micro-F1 (bf16) **[đã đo]**,
  nên hai cấu hình chỉ được so khi chấm cùng code, cùng GPU, cùng batch (ví dụ i0 trong Notebook I).
- **Bộ nhớ.** Khi gặp OOM, chấm điểm tự giảm `gen_batch_size`, GRPO tự giảm `update_tokens`, SFT thử lại với batch
  nhỏ hơn và giữ nguyên effective batch.
- **Chạy dài trên Colab.** Notebook có giới hạn thời gian, tự lưu kết quả lên Google Drive sau mỗi job và chạy tiếp
  từ chỗ dừng khi mở phiên mới.

## 4. Bài học về phương pháp

- **Đăng ký trước (pre-registration).** Ngưỡng τ, quy tắc đổi τ, điều kiện để chạy Notebook I và quy tắc "Instruct-2507
  tốt hơn" đều được ghi **trước khi chạy**. Nhờ vậy kết quả âm (τ = 0.750 không đạt) và kết quả dương sau khoá test
  (Instruct-2507) đều được báo cáo đúng, không phải chọn lọc sau khi thấy số.
- **Không nhìn test.** Test GEM chạy đúng một lần với cấu hình đã khoá. Mọi ý tưởng nảy ra sau đó (sửa ngoặc DBpedia ở
  subject, đổi chuẩn hoá metric, model mới) đều không được chấm trên test; ý tưởng nào có động cơ từ việc đã thấy
  test (ví dụ subject có ngoặc chiếm 58% ở MusicalWork) thì bị loại vì không có dev sạch để kiểm.
- **Đủ seed.** Một seed chỉ để thăm dò: các ablation 1 seed ở mục 1 chỉ được viết là "không có ý nghĩa"/"gợi ý",
  không phải kết luận. Kết luận "tốt hơn" cần 3 seed và kiểm định cấp seed (paired t, df = 2).
- **`win` không phải p-value.** `paired_bootstrap` trả tỉ lệ lần resample mà A > B; kết luận "tốt hơn" dùng paired t
  theo seed. Bootstrap theo văn bản cũng bỏ qua việc nhiều văn bản dùng chung một triple set.
- **Đặt tên đúng điều đã đo.** GRPO và Consensus **bổ trợ nhưng sub-additive**; Consensus là self-consistency voting
  mức triple; ablation **gợi ý** vai trò của EntitySwap trong mức tăng của GRPO v2, chưa xác nhận tương tác
  RL × EntitySwap (ablation 1 seed).
- **Val chính thức không đủ.** Val gần như không có entity lạ nên bão hoà ~0.95; cần một tập giữ lại theo category
  (val_hard) để chọn thiết kế, đồng thời biết rằng nó chỉ là proxy một phần của test-unseen.
- **So cùng điều kiện.** Khi so hai hệ thống, giữ nguyên mọi yếu tố trừ một (ví dụ Flan-T5 vs Qwen: cùng greedy,
  cùng seed); không ghép số khác số seed hay khác tập đánh giá.
