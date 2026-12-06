# ECG-MetaEval

Mã nguồn cho đề tài ECG-MetaEval, đánh giá các metric chấm báo cáo ECG. Repo gồm ba phần chính:

- **ECGErr**: các bộ ba (R, C⁺, C⁻) có lỗi được cài có kiểm soát. Mức nghiêm trọng của từng loại lỗi là một
  *guideline-derived severity prior*: bảng gán trước, neo vào khuyến nghị AHA/ACCF/HRS (RULES.md mục 3, 6),
  không phải đánh giá của người chấm lâm sàng.
- **Struct-Rule**: metric luật.
- **ECGJudge**: metric đa tác tử.

Trên các phần đó chạy thực nghiệm E1–E9. Kế hoạch theo ngày: `ECG-MetaEval_Viec_can_lam_den_20-12.md`. Quy tắc cố định trước: `RULES.md`.

## Ba quy tắc vàng và cách code ép chúng

1. **Không chạy metric nào trên ECG held-out trước khi commit file quy tắc.** `run_metric` từ chối mọi cặp held-out khi chưa có git tag `rules-frozen`, hoặc khi một file trong `configs/` hay `splits/` đã đổi so với tag đó. ECGJudge và 3 judge đơn trên held-out còn cần thêm tag `judge-frozen`.
2. **Chỉ chỉnh trên ECG dev ∩ loại lỗi dev.** `splits/dev_tuning.csv` và `guard.assert_tuning_only` kiểm tra điều này. Ngưỡng δ của FAR lấy từ ECG dev.
3. **Lưu mọi đầu ra thô, không ghi đè.**
   - Điểm và đầu ra thô nằm ở `outputs/raw/<metric>/<biến thể>/<thời điểm>.jsonl`.
   - Mọi lần gọi LLM được ghi nguyên văn (prompt, đầu ra, token, seed) trong `_calls/`.
   - Mỗi lần chạy thêm một dòng vào `outputs/runs.csv`.

## Cài đặt

Máy GPU (Linux), theo mục 2.1 của kế hoạch:

```bash
bash scripts/00_setup_env.sh          # conda env python 3.11 + requirements + nltk + env/requirements-lock.txt
bash scripts/01_download_data.sh      # PTB-XL 1.0.3, PTB-XL+ 1.0.1, 2 tệp CSV MIMIC-IV-ECG (~2,7 GB)
```

Không có `wget` (Windows + Git Bash): script tự tải bằng `curl` các tệp ZIP rồi giải nén vào đúng đường dẫn trong `configs/paths.yaml`. Muốn ép cách ZIP: `USE_ZIP=1 bash scripts/01_download_data.sh`.

Máy không có GPU (chỉ chạy dựng dữ liệu, metric chữ và thống kê):

```bash
pip install -e ".[metrics,data,stats,dev]"
```

Đường dẫn dữ liệu nằm ở `configs/paths.yaml`. Có thể ghi đè bằng biến môi trường `ECGMETA_DATA_ROOT`.

## Thứ tự chạy

| Ngày | Lệnh | Đầu ra |
|---|---|---|
| 03/12 | `python scripts/01b_inspect_ptbxl_plus.py`. Sửa `configs/ptbxl_plus_columns.yaml` rồi đặt `verified: true` | Tên cột số đo PTB-XL+ |
| 04/12 sáng | `python scripts/02_data_checks.py`. Dán bảng vào `RULES.md` mục 15 | `outputs/tables/check*.csv` |
| 04/12 chiều | `python scripts/03_make_splits.py` | `splits/*.csv` |
| 04/12 chiều | Chép bảng 6.1 của đề cương vào `configs/taxonomy.yaml`, điền số trang AHA. `git init`, rồi `python scripts/04_freeze_rules.py --commit` | Tag `rules-frozen`; `outputs/osf/rules_bundle_*.zip` để tải lên OSF |
| 05/12 | `python scripts/05_build_records.py` | `ecgerr/structured.jsonl` |
| 05/12 | `python scripts/06_build_bank.py`. Lọc tay `annotations/bank_review.csv`, rồi chạy lại với `--summary` | `ecgerr/bank.parquet` |
| 05–07/12 | `python scripts/07_ecgerr.py pilot`. 🖥️ `07b_rewrite.py --tag _pilot ...`, rồi `07_ecgerr.py finalize --tag _pilot` | Tỷ lệ giữ lại của chạy thử (phải ≥ 80% mỗi ô) |
| 05–07/12 | 🖥️ `bash scripts/gpu_queue_B.sh 1` (E9 trước), `bash scripts/gpu_queue_A.sh 3` | `outputs/generation/reports.parquet`, `checkpoints/` |
| 08/12 | Mốc kiểm soát: đo giây/bộ ba và token/bộ ba trên 500 bộ ba, ghi vào `RULES.md` mục 16 | Hàng đợi GPU cập nhật |
| 08–10/12 | `python scripts/07_ecgerr.py full`. 🖥️ `gpu_queue_B.sh 4` (viết lại + finalize + eval-sets + pairs) | `ecgerr/triples.parquet`, `controls`, `multi`, `l0_pairs` |
| 08–10/12 | `07_ecgerr.py mimic`, `07_ecgerr.py e8`, `07_ecgerr.py e1-sheet`, `python scripts/10_build_pairs.py` | `ecgerr/mimic_triples.parquet`, `e8_pairs.parquet`, `annotations/E1_manual_check.xlsx` |
| 08–12/12 | `python scripts/11_run_metric.py --group no_gpu`. 🖥️ `gpu_queue_A.sh 5 6 7` | Điểm mọi metric |
| 12–14/12 | 🖥️ `gpu_queue_A.sh 8`: chỉnh ECGJudge trên `--subset dev_tuning`. Tối 14/12: commit, rồi `git tag judge-frozen` | Prompt ECGJudge đóng băng |
| 15–16/12 | 🖥️ `gpu_queue_A.sh 9` | Điểm E6 |
| 13–17/12 | 🖥️ `gpu_queue_B.sh 10` | Điểm E5 |
| 17–18/12 | `python scripts/12_analyze.py e1 e2 e3 e4 e6 e7 e8 e9`, rồi `e5 figures mixed` | `outputs/tables/`, `figures/` |
| 19/12 | `python scripts/12_analyze.py --results` và `python scripts/13_self_check.py` | `RESULTS.md`, danh sách tự kiểm tra |

Có 2 GPU thì chạy song song `CUDA_VISIBLE_DEVICES=0 bash scripts/gpu_queue_A.sh` và `CUDA_VISIBLE_DEVICES=1 PORT=8001 bash scripts/gpu_queue_B.sh`. Có 1 GPU thì chạy xen kẽ theo cột "Thứ tự" của mục 1 trong kế hoạch.

## Phần cần người 👤

| File | Ai | Lưu bản điền xong thành |
|---|---|---|
| `annotations/bank_review.csv` | Bạn (lọc nhanh 5–10 câu mỗi mã) | Sửa cột `keep` ngay trong file |
| `annotations/E1_manual_check.xlsx` | Sinh viên y (C⁺/C⁻ trộn, ẩn nhãn) | `annotations/E1_manual_check_filled.csv` |
| `annotations/E9_annotation.csv` | Sinh viên y | `annotations/E9_annotation_filled.csv` |
| `annotations/E9_annotation_second.csv` | Người gán nhãn thứ hai (20%) | `annotations/E9_annotation_second_filled.csv` |
| `annotations/e8_german_check.csv` | Đọc tay mẫu phía tiếng Đức của E8 | — |

`annotations/private/` chứa khóa (C⁺/C⁻, tên mô hình). Không gửi thư mục này cho người gán nhãn.

## Cấu trúc

```
configs/       thresholds, taxonomy, consistency, certainty, scp_lexicon, models, experiments, paths
splits/        danh sách ECG dev / held-out / E7 / E9 / MIMIC / E8 / eval5000 / dev_tuning (commit)
prompts/       rewrite, ecgjudge/a1-a6, single_judge/, rubrics/ (commit)
src/ecgmeta/
  data/        PTB-XL, PTB-XL+, MIMIC-IV-ECG, bản ghi cấu trúc
  ecgerr/      từ điển SCP, bộ kiểm tra A, render, lỗi, L0/L1/L2, đối chứng, nhiều lỗi, ngân hàng câu, viết lại
  metrics/     giao diện score(cand, ref), BLEU/ROUGE/METEOR/CIDEr-D, BERTScore, nhãn, Struct-Rule, chuyển miền
  judges/      client vLLM, rubric LLM, ECGJudge, 3 judge đơn, tổng hợp tất định
  extractor_b/ bộ trích B + F1-ECGBERT tái tạo
  generation/  vẽ ảnh 12 chuyển đạo, chạy 3 mô hình sinh báo cáo (E7/E9)
  stats/       D_p, FAR, bootstrap theo ECG, Holm, TOST, Kendall, Wilson, κ, α, mô hình hỗn hợp
  experiments/ E1-E9, RESULTS.md
  figures/     F1-F6
scripts/       các bước đánh số 00-13, hàng đợi GPU, serve_vllm.sh, mixed_model.R
tests/         kiểm thử trên dữ liệu tổng hợp (không cần PTB-XL)
```

## Kiểm thử

```bash
python -m pytest -q
```

Bộ kiểm thử chạy trên dữ liệu tổng hợp (144 bản ghi giả). Nó không cần GPU, PTB-XL hay mạng, và không ghi vào thư mục dữ liệu thật: fixture `sandbox` chuyển mọi đường dẫn ra sang thư mục tạm. Nó kiểm tra:

- bộ kiểm tra A với mọi mã SCP × mức chắc chắn × phủ định × style;
- regex số đo, các phép cài lỗi và luật nhất quán, các đối chứng;
- thống kê (D_p, bootstrap theo ECG, Holm, TOST, τb, κ, α…), Struct-Rule và công thức điểm của ECGJudge;
- client LLM, chạy bằng một LLM giả, không gọi mạng:
  - cache theo nội dung prompt: đổi prompt thì gọi lại;
  - rubric và cơ chế thử lại khi JSON hỏng;
  - ECGJudge đúng 6 lời gọi mỗi cặp, cùng các ablation;
  - 3 judge đơn;
- toàn bộ chuỗi trên dữ liệu tổng hợp:
  - ECGErr (template + ngân hàng câu + viết lại LLM giả);
  - bộ kiểm tra A, chỉ mục cặp;
  - chặn chấm held-out khi chưa có tag;
  - metric, E1–E4, `RESULTS.md`, hình F1–F4.

Ví dụ ở mục 2.7 của đề cương được kiểm tra khi có `tests/fixtures/de_cuong_2_7.json`, gồm:

```json
{"reference": "...", "candidates": ["...", "...", "..."],
 "expected_rougeL": [0.700, 0.650, 0.585], "expected_bleu": [40.8, 36.5, 32.1]}
```

## Giấy phép dữ liệu

- PTB-XL và PTB-XL+: CC BY 4.0.
- MIMIC-IV-ECG: ODbL v1.0. ECGErr-MIMIC được lưu và đóng gói tách riêng (`ecgerr/mimic_*`).

Không commit dữ liệu gốc (xem `.gitignore`).
