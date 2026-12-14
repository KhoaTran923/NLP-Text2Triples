# Dự đoán trên test (Bài 2)

Sáu file, mỗi file là một run Qwen3-4B + LoRA trên **toàn bộ test GEM `web_nlg` (en), 5,150 văn bản**, chạy đúng
một lần trong Notebook T (2026-12-04):

| File | Run | Greedy = `run_id` | Vote = `run_id` |
|---|---|---|---|
| `t1_grpo_v2_full_s13_test.jsonl.gz` | GRPO v2 full, seed 13 | `t1_grpo_v2_full_s13_greedy` | `t1_grpo_v2_full_s13_cons_k8` |
| `t1_grpo_v2_full_s2_test.jsonl.gz` | GRPO v2 full, seed 2 | `t1_grpo_v2_full_s2_greedy` | `t1_grpo_v2_full_s2_cons_k8` |
| `t1_grpo_v2_full_s3_test.jsonl.gz` | GRPO v2 full, seed 3 | `t1_grpo_v2_full_s3_greedy` | `t1_grpo_v2_full_s3_cons_k8` |
| `t2_sft_full_s13_test.jsonl.gz` | SFT LoRA full, seed 13 | `t2_sft_full_s13_greedy` | `t2_sft_full_s13_cons_k8` |
| `t2_sft_full_s2_test.jsonl.gz` | SFT LoRA full, seed 2 | `t2_sft_full_s2_greedy` | `t2_sft_full_s2_cons_k8` |
| `t2_sft_full_s3_test.jsonl.gz` | SFT LoRA full, seed 3 | `t2_sft_full_s3_greedy` | `t2_sft_full_s3_cons_k8` |

## Định dạng

JSON Lines nén gzip, UTF-8, một dòng một văn bản, theo đúng thứ tự của test:

```json
{"id": "web_nlg_en-test-0#0", "category": "SportsTeam",
 "gold": [["Agremiação_Sportiva_Arapiraquense", "league", "Campeonato_Brasileiro_Série_C"], ...],
 "greedy_pred": [[s, p, o], ...],
 "vote_pred":   [[s, p, o], ...]}
```

- `id`: `<gem_id>#<chỉ số reference>`. Mỗi triple set của test có nhiều câu tham chiếu; mỗi câu là một mẫu.
- `category`: category DBpedia của triple set; dùng để tách seen/unseen (category có/không có trong train).
- `gold`: các triple vàng, dạng gốc của dataset (chưa chuẩn hoá).
- `greedy_pred`: output greedy đã parse thành triple; `null` nếu không parse được (tính là "unparse").
- `vote_pred`: Test-Time Triple Consensus, K = 8 mẫu (T = 0.65, top-p 0.9, top-k 20), giữ triple có tỉ lệ phiếu
  ≥ τ = 0.625; không triple nào đạt τ thì giữ triple phiếu cao nhất (`kgt.consensus.consensus_vote`).
- **Không có văn bản nguồn**: chỉ có id, category, triple. Muốn xem câu gốc thì tra `id` trong dataset.

Mỗi file ~3.1 MB khi giải nén, ~0.2 MB khi nén.

## Kết quả

Điểm của từng file ở [`../summary.md`](../summary.md) (mục 1 và 3), kèm `run_id`. Gộp một file thành knowledge graph:
`python -m kgt.kg_merge --input <file> --field vote_pred --out <thư mục>`.

## Cách tạo

Các file được dựng từ output của Notebook T: `greedy_pred` lấy từ `samples_k8_test.jsonl` (file K mẫu, có kèm
greedy), `vote_pred` lấy từ `predictions_test_vote_k8.jsonl` (đã kiểm `method = vote`, `k = 8`, `tau = 0.625`).
Khi ghép đã kiểm `id`, `gold`, `category` trùng nhau ở cả hai file và đủ 5,150 id không trùng.

## Nguồn dữ liệu và giấy phép

Triple vàng (`gold`) và `category` lấy từ **WebNLG+ 2020** qua bản GEM trên Hugging Face (`GEM/web_nlg`, cấu hình
`en`), giấy phép **CC BY-NC-SA 4.0** (https://creativecommons.org/licenses/by-nc-sa/4.0/; giấy phép của WebNLG gốc, thẻ
`GEM/web_nlg` ghi `cc-by-nc-4.0`): chỉ dùng phi thương mại, phải ghi nguồn, phân phối lại theo cùng giấy phép. Nguồn: Castro Ferreira và cộng sự, *The 2020 Bilingual, Bi-Directional WebNLG+ Shared Task: Overview and
Evaluation Results (WebNLG+ 2020)*, WebNLG+ 2020; bản GEM: Gehrmann và cộng sự, *The GEM Benchmark: Natural Language Generation, its Evaluation and Metrics* (arXiv:2102.01672, 2021). Repo này không chứa văn bản nguồn hay
file parquet của dataset; `kgt.data` tải chúng về thư mục cache cục bộ khi cần.
