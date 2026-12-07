# Đối chiếu hai scorer trên cùng predictions (chỉ val / val_hard)

- **K** = `kgt.eval` (Bài 2), mặc định `quotes="strip"`, chuẩn hoá theo bước tiền xử lý của script chính thức WebNLG+ 2020.
- **S** = `src/eval/metrics.py` của repo nhóm (Bài 1), số chính là **strict**.

Chấm cùng 25 hệ thống (Qwen3-4B và Qwen3-4B-Instruct-2507, LoRA SFT; greedy, vote, Set-MBR) trên cùng 1,000
văn bản val và 1,000 văn bản val_hard; id và gold của hai phía khớp 1000/1000 ở cả hai split. Không dùng test.

## Quy tắc chuẩn hoá

| Khía cạnh | K (`strip`) | S strict |
|---|---|---|
| `_` → khoảng trắng, gộp khoảng trắng, cắt hai đầu | có | có |
| Hoa/thường | hạ hết về chữ thường | phân biệt |
| camelCase | tách `aB` → `a b` ở cả ba trường | giữ nguyên |
| Dấu `"` | xoá mọi `"` | chỉ bỏ cặp `"` bao ngoài |
| Ngoặc `(...)` | bỏ một cụm ở **cuối object** | giữ |
| Định nghĩa metric (tập triple, micro / macro / exact, văn bản nhiều reference) | giống nhau | giống nhau |

Mọi chênh lệch về số đều đến từ chuẩn hoá chuỗi, không từ định nghĩa metric.

## Kết quả

| | val | val_hard |
|---|---:|---:|
| Δ micro-F1 (K − S strict), trung bình [min, max] trên 25 hệ thống | +0.0046 [+0.0028, +0.0062] | +0.0123 [+0.0085, +0.0161] |
| Phần do bỏ ngoặc cuối object (điểm F1 × 100) | +0.36 | +0.97 |
| Phần do hạ chữ thường (điểm F1 × 100) | +0.10 | +0.40 |
| Phần do tách camelCase (điểm F1 × 100) | −0.01 | −0.16 |
| Phần do xoá mọi `"` (điểm F1 × 100) | +0.00 | +0.02 |
| Kendall τ giữa xếp hạng K và S strict | 0.93 | 0.90 |

- K luôn cho điểm ≥ S strict; không triple nào K chấm sai mà S chấm đúng.
- Nguyên nhân chủ yếu là **bỏ ngoặc cuối object** (khoảng 3/4 chênh lệch), phần còn lại do hạ chữ thường. Tách
  camelCase hơi làm giảm điểm (gold `isbnNumber` không còn khớp `ISBNNumber` sau khi tách), xoá `"` gần như
  không đóng góp. Bốn phần đo bằng cách bật lần lượt từng quy tắc, cộng lại bằng Δ trung bình. Quy tắc ngoặc đôi khi tính đúng cho thực thể khác
  (`Castle_(comics)` khớp `Castle_(novel)`). Trên test chưa đo chặt bao nhiêu triple được tính đúng theo cách này;
  ước lượng thô trên dự đoán test chỉ là proxy, không phải cận.
- Xếp hạng gần như giữ nguyên: mọi cặp đảo thứ hạng đều chênh dưới 0.0065 F1.
- Độ lớn của một cải tiến có thể đổi theo scorer: trên val_hard, CI 95% của i1c − i0 (vote, Set-MBR) không chứa 0
  khi chấm bằng K nhưng chứa 0 khi chấm bằng S strict.

Mọi số của Bài 2 trong repo chấm bằng K; khi đặt cạnh số của Bài 1 (chấm bằng S) cần tính đến chênh lệch này.
