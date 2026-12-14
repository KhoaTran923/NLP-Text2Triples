# part2_llm — Bài 2: Text-to-Triples bằng fine-tune LLM (< 6B)

Cho một đoạn văn tiếng Anh, sinh tập triple `(subject, predicate, object)` theo chuẩn WebNLG+ 2020 (DBpedia), rồi có
thể gộp triple của nhiều văn bản thành một knowledge graph. Thư mục này chứa **toàn bộ Bài 2**: supervised
fine-tuning (SFT) một LLM pretrained dưới 6 tỷ tham số, hai cải tiến (GRPO v2 và Test-Time Triple Consensus), các
notebook Colab đã dùng để chạy, kết quả, log huấn luyện và dự đoán trên test.

> **Bài 1** (Transformer encoder–decoder tự cài từ đầu) nằm ở **gốc repo** và do một thành viên khác thực hiện; thư
> mục `part2_llm/` độc lập và chỉ chứa code Bài 2.

## Kết quả chính (test GEM `web_nlg`, 5,150 văn bản, 3 seed, mean ± std)

| Cấu hình | Micro-F1 | Seen-F1 | Unseen-F1 |
|---|---:|---:|---:|
| **Qwen3-4B (4.02B tham số) LoRA + GRPO v2 + Consensus (K = 8, τ = 0.625)** | **0.6359 ± 0.0099** | 0.8216 ± 0.0173 | 0.3570 ± 0.0058 |
| Qwen3-4B LoRA + GRPO v2, greedy | 0.6094 ± 0.0080 | 0.8087 ± 0.0184 | 0.3340 ± 0.0077 |
| Qwen3-4B LoRA SFT + Consensus | 0.6023 ± 0.0006 | 0.7803 ± 0.0028 | 0.3325 ± 0.0077 |
| Qwen3-4B LoRA SFT, greedy | 0.5679 ± 0.0050 | 0.7618 ± 0.0018 | 0.3032 ± 0.0101 |
| Flan-T5-large full FT, greedy (1 seed, đã thấy WebNLG train khi instruction-tuning (FLAN)) | 0.5358 | 0.7108 | 0.2916 |

Consensus lấy K = 8 mẫu từ một checkpoint (T = 0.65, top-p 0.9, top-k 20) và giữ các triple có tỉ lệ phiếu ≥ τ.
Micro-F1 full triple chấm bằng `kgt.eval` (`quotes="strip"`, chuẩn hoá kiểu WebNLG). Scorer `src/eval/metrics.py`
(strict) của nhóm cho số thấp hơn khoảng 0.005 (val) / 0.012 (val_hard) trên cùng dự đoán; xem
[`docs/scorer_crosscheck.md`](docs/scorer_crosscheck.md).

Test GEM chạy đúng **một lần** với cấu hình đã khoá trên val. GRPO v2 và Consensus đều tốt hơn ở 3/3 seed (paired t
theo seed: GRPO > SFT (greedy) p = 0.025; Consensus > greedy p = 0.002 với GRPO, p = 0.006 với SFT), nhưng gộp
lại thì **sub-additive**. Bảng đầy đủ (precision/recall, macro-F1, exact-set, theo số triple và category unseen, val,
kiểm định, thời gian GPU, thí nghiệm sau khoá test †) ở [`results/summary.md`](results/summary.md).

**Test Text-to-RDF chính thức WebNLG+ 2020** (2,155 văn bản, khác test GEM; script chấm chính thức, giữ nguyên
adapter, K, τ và prompt): GRPO v2 + Consensus đạt Exact F1 (metric theo phần tử) **0.7392 ± 0.0032**, GRPO v2
greedy 0.7583 ± 0.0043. Trên metric này Consensus thấp hơn greedy, ngược với micro-F1 ở bảng trên. Chi tiết và
cách xử lý dấu `"` ở [`results/summary.md`](results/summary.md) §9.

**Adapter đã huấn luyện** (LoRA trên `Qwen/Qwen3-4B`, 6 adapter: SFT và GRPO v2 × 3 seed) ở Hugging Face Hub:
[`luongkien25/qwen3-4b-webnlg-text2triples-lora`](https://huggingface.co/luongkien25/qwen3-4b-webnlg-text2triples-lora)
(thư mục con `sft_s{13,2,3}` = `e2_qwen3_4b_lora_full_s*`, `grpo_v2_s{13,2,3}` = `f2_grpo_v2_full_s*`).

## Cấu trúc

```
part2_llm/
  src/kgt/
    data/          tải GEM/web_nlg (parquet), tạo mẫu (một văn bản = một mẫu), split fit / val_hard
    eval/          chuẩn hoá + metric (mọi số của Bài 2 chấm bằng module này), paired bootstrap, crosscheck
    llm/           prompt/định dạng, SFT (full hoặc LoRA), sinh + chấm, GRPO, eval_consensus
    augment.py     EntitySwapper: đổi tên entity nhất quán trong văn bản và triple (dùng cho prompt GRPO)
    consensus.py   self-consistency voting mức triple (Consensus) và Set-MBR (xấp xỉ)
    kg_merge.py    gộp triple của nhiều văn bản thành knowledge graph (JSON / GraphML / DOT)
  configs/llm/     YAML của mọi thí nghiệm (a1–a4, b_main, c_*, e_*, smoke test)
  tests/           pytest (CPU, không cần GPU)
  notebooks/       notebook Colab của pipeline cuối (E, F2, H1, T; không có output)
    exploration/   notebook thăm dò và ablation (A, C, F1, G, I)
  scripts/         pack_repo.py (đóng zip để đưa lên Colab), crosscheck_official.py
  results/         summary.md, metrics/ (JSON nhỏ + registry_part2.csv), predictions/ (dự đoán test, .jsonl.gz), logs/ (log huấn luyện, CSV)
  docs/            approach.md (phương pháp), lessons_learned.md (bài học), scorer_crosscheck.md (đối chiếu kgt.eval với scorer src/eval của nhóm)
```

## Cài đặt và chạy test

Python ≥ 3.10. Chạy trong thư mục `part2_llm/`:

```bash
pip install -e ".[llm,dev]"     # kgt + torch/transformers/peft + pytest
# chỉ cần metric/consensus/KG merge (không torch): pip install -e ".[dev]"

python -m pytest -q             # test thuần CPU
```

- Test dùng dữ liệu thật cần các file parquet: đặt `KGT_DATA_DIR` trỏ tới thư mục chứa `train.parquet`,
  `validation.parquet` (và `test.parquet` nếu có); thiếu thì các test đó tự skip. `kgt.data.load_samples` cũng tự
  tải split còn thiếu về `KGT_DATA_DIR` (mặc định `./data`, đã git-ignore).
- Test tải tokenizer thật từ Hugging Face chỉ chạy khi đặt `KGT_NET_TESTS=1`.
- Kết quả lần kiểm gần nhất (CPU, có train/validation, không có test.parquet): 254 passed, 12 skipped.
- Phiên bản thư viện của các run cuối (theo `result.json` của Notebook E/F2 và `adapter_config.json`): torch 2.14.1
  (CUDA 13.0), transformers 5.22.1, peft 0.21.2. Base model `Qwen/Qwen3-4B` được tải theo tên, không ghim revision
  (nhánh `main` trên HF là commit `1cfa9a72` suốt thời gian chạy; lần chấm test chính thức ghim đúng commit này).

Chạy thử đầu-cuối trên CPU trong vài giây (model tí hon ngẫu nhiên, chỉ để kiểm pipeline):

```bash
python -m kgt.llm.sft --config configs/llm/smoke_tiny.yaml
python -m kgt.llm.grpo --config configs/llm/smoke_tiny_grpo.yaml
```

Các lệnh thật (cần GPU):

```bash
# YAML mặc định là bản thăm dò trên 'fit' (SFT 2 epoch; GRPO 300 step). Mô hình cuối dùng các override sau
# (lấy theo Notebook E/F2 cho SFT và F2 cho GRPO; seed ∈ {13, 2, 3}):
#   SFT : --set train_split=full epochs=3 'eval_sets=["val"]' eval_samples=0 max_minutes=120
#   GRPO: --set train_split=full steps=160 eval_every=80 'eval_sets=["val"]' eval_samples=1000 max_minutes=125 init_adapter=<adapter SFT>
python -m kgt.llm.sft  --config configs/llm/a2_qwen3_4b_lora.yaml --set seed=13
python -m kgt.llm.grpo --config configs/llm/e_grpo_v2_qwen3_4b.yaml --set seed=13 init_adapter=<adapter SFT>
python -m kgt.llm.eval_consensus --help      # greedy + K mẫu + vote, hoặc chấm lại offline từ file mẫu
```

`--set` nhận nhiều cặp `key=value` sau một lần viết (ví dụ `--set seed=13 train_split=full epochs=3 …`). Trên GPU
dưới 64 GB, Notebook E/F2 thêm `batch_size=8 grad_accum=2 gradient_checkpointing=true` cho SFT (effective batch
vẫn 16).

Gộp dự đoán test thành knowledge graph (không cần GPU):

```bash
python -m kgt.kg_merge --input results/predictions/t1_grpo_v2_full_s13_test.jsonl.gz --field vote_pred --out outputs/kg
```

Với file trên: 5,150 văn bản, 14,985 triple, 2,169 triple duy nhất, 1,151 node, 383 predicate, 14 thành phần liên
thông.

## Notebook

Mọi thí nghiệm GPU chạy bằng notebook. Chữ cái theo thứ tự các đợt chạy (không liên tục); B là phần cuối của
Notebook A. Các config `configs/llm/e_*.yaml` (GRPO v2, SFT đối chứng)
được chạy ở F1, F2 và G, không phải ở Notebook E.

| Notebook | Nội dung | Ra số nào | GPU | Pipeline cuối? |
|---|---|---|---|---|
| `exploration/notebook_A` (+ B) | A1 định dạng output, A2 chọn LLM, A3 full FT vs LoRA, A4 zero-shot/thinking (1 seed, `fit`); B: Flan-T5-large full FT, 3 seed (chọn theo quy tắc của A lúc đó; sau bị loại vì đã thấy WebNLG trong FLAN, chỉ còn là baseline) | `approach.md` §2, §2.1 (`a2_*`, `a3_*`, `a4_*`); val Flan-T5-large (`b_flan_t5_large_full_s*`) | H100 (thuê) | không; B cấp model Flan-T5-large cho T3 |
| `exploration/notebook_C` | GRPO v1 trên Qwen3-1.7B (3 seed), Flan-T5-xl LoRA | `c_grpo_s*` (`approach.md` §4) | H100 (thuê) | không |
| `notebook_E` | E1 đối chứng `t5-v1_1-large` (kiểm nhiễm FLAN); E2 SFT Qwen3-4B LoRA full, **seed 13** | `e1_*` (`approach.md` §2), `e2_qwen3_4b_lora_full_s13` | A100-40GB | có (SFT s13) |
| `exploration/notebook_F1` | Thăm dò Consensus (vote, Set-MBR, K = 8/16) và cổng GRPO v2 trên `fit` (kèm đối chứng SFT tiếp thêm 4,800 mẫu, không cùng thời gian GPU) | `f1c_*` (`approach.md` §4) | A100-40GB | không |
| `notebook_F2` | F2a GRPO v2 + Consensus trên `fit`; F2b SFT full **seed 2, 3**; F2c GRPO v2 full 3 seed + chấm lại trên toàn bộ val | `e2_*_s{2,3}`, `f2_*` (`summary.md` §2, §6, `logs/`) | A100-80GB | có (SFT s2/s3, GRPO v2) |
| `exploration/notebook_G` | G2 đối chứng định dạng (Qwen3-0.6B) và T5 không FLAN; G3 GRPO v2 thêm seed 2, 3, bỏ EntitySwap, reward cũ; G4 LoRA r32, Qwen2.5-3B | `g2_*`, `g3_*`, `g4_*` (`approach.md` §1, §2, §4) | L4, RTX PRO 6000 | không |
| `notebook_H1` | Consensus 3 seed trên val (`fit` và `full`) để **khoá τ** trước khi mở test | `h1*` (`summary.md` §2, §5) | RTX PRO 6000 | có (khoá τ) |
| `notebook_T` | **Chấm test đúng một lần**: GRPO v2 và SFT × {greedy, Consensus τ = 0.625} × 3 seed, Flan-T5-large 1 seed | `t1_*`, `t2_*`, `t3_*` (`summary.md` §1, §3, `predictions/`) | A100-80GB, RTX PRO 6000 | có |
| `exploration/notebook_I` | † Thí nghiệm sau khoá test, chỉ val: SFT + EntitySwap, Qwen3-4B-Instruct-2507 (3 seed), probe 5-shot | `i*` (`summary.md` §4) | RTX PRO 6000, A100-80GB | không |

Notebook A và C chạy trên một máy H100 thuê; các notebook còn lại chạy trên Colab. Trước khi chạy một notebook:
1. Đóng gói code: `python scripts/pack_repo.py` → `dist/kg-text2triples.zip`. Tên zip giữ là
   `kg-text2triples.zip` (tên thư mục code cũ) **có chủ ý**, vì mọi notebook tìm đúng file này và giải nén vào thư
   mục cùng tên.
2. Đưa lên **thư mục trên Google Drive** mà notebook khai báo ở cell đầu (`DRIVE_DIR`, `REPO_ZIP`, …): file zip; các
   file parquet `train`/`validation`; và
   các adapter LoRA do notebook trước sinh ra (ví dụ T cần 6 adapter `e2_*`/`f2_*`, tải được từ HF Hub ở trên, và
   model Flan-T5-large đã fine-tune). Danh sách chính xác nằm ở ô markdown đầu của từng notebook.
3. Chọn GPU theo cột GPU ở bảng trên, chạy từ trên xuống. Notebook có `MODE = "dry"` để chạy thử trên CPU với model
   tí hon và có giới hạn thời gian chạy. F2, H1, T (và G, I trong `exploration/`) tự khôi phục kết quả từ Drive khi
   sang runtime mới; E, F1 chỉ bỏ qua run đã xong trong cùng một runtime; A, C không có resume.

Ghi chú:
- Mã ADR-xxx trong notebook và comment là quyết định thiết kế nội bộ; nội dung cần thiết đã có trong
  [`docs/approach.md`](docs/approach.md).
- Các dòng registry run được dẫn trong docs nằm ở [`results/metrics/registry_part2.csv`](results/metrics/registry_part2.csv)
  (run_id, ngày, track, config, seed, các cột số, GPU).
- Trường `p_better` trong `consensus_summary.json`, và chữ `p=` mà `kgt.llm.eval_consensus`, Notebook F1/H1 in ra,
  là **tỉ lệ lần resample mà A > B** (`win`), **không phải p-value**. Tên trường được giữ nguyên như lúc chạy để
  khớp với file kết quả.

## Dữ liệu và giấy phép

Dữ liệu là WebNLG+ 2020 bản GEM (`GEM/web_nlg`, cấu hình `en`) trên Hugging Face, giấy phép **CC BY-NC-SA 4.0** (giấy phép của WebNLG gốc; thẻ `GEM/web_nlg` ghi
`cc-by-nc-4.0`). Repo
**không** chứa dữ liệu gốc; `results/predictions/` chỉ chứa id, category, triple vàng và triple dự đoán (không có
văn bản nguồn). Chuẩn hoá metric được cài lại theo mô tả bước tiền xử lý của script đánh giá chính thức WebNLG 2020
Text-to-RDF. Bản thân script (GPL-3.0) không được đưa vào repo; số trên test chính thức (`results/summary.md` §9)
chấm bằng bản gốc của script (clone riêng, commit `6a40950`), và `scripts/crosscheck_official.py` chỉ gọi nó nếu
bạn tự clone.

## Tài liệu

- [`docs/approach.md`](docs/approach.md): bài toán, prompt và định dạng output, baseline không fine-tune, chọn
  Qwen3-4B + LoRA, công thức SFT, GRPO v2, Consensus, protocol thực nghiệm.
- [`docs/lessons_learned.md`](docs/lessons_learned.md): các hướng âm, Flan-T5 đã thấy WebNLG train khi
  instruction-tuning, ghi chú kỹ thuật, bài học phương pháp.
- [`docs/scorer_crosscheck.md`](docs/scorer_crosscheck.md): đối chiếu `kgt.eval` với `src/eval/metrics.py` của
  repo nhóm trên cùng predictions val/val_hard.
- [`results/summary.md`](results/summary.md): toàn bộ bảng số kèm `run_id`.
- [`results/logs/README.md`](results/logs/README.md): log loss / reward / val theo step của 6 run huấn luyện mô
  hình cuối.
- [`results/predictions/README.md`](results/predictions/README.md): định dạng file dự đoán.
