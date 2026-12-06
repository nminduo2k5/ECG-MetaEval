# Nguồn gốc dữ liệu huấn luyện của các mô hình sinh báo cáo

`ecginstruct_ptbxl_ids.csv`: mọi ECG PTB-XL có trong ECGInstruct. Đây là dữ liệu huấn luyện chung của PULSE-7B, GEM và ECG-R1 (RULES.md mục 15, kiểm tra 3).

| Cột | Nghĩa |
|---|---|
| `ecg_id` | ID PTB-XL, đọc từ `id` (`ptb-xl-05742`) hoặc từ tên ảnh (`05742_hr-0.png`). Code kiểm tra hai cách cho cùng một số. |
| `fold` | `strat_fold` trong `ptbxl_database.csv` (PTB-XL 1.0.3) |
| `sources` | nguồn trong ECGInstruct (`PTB-XL`, `ECG-QA`) |
| `subtasks` | `metadata.subtask` (report, feature, morphology, rhythm, …) |
| `n_rows` | số dòng hội thoại của ECG đó |
| `n_report_rows` | số dòng sinh báo cáo (`subtask = report`) |

**Tạo lại:** `python -I scripts/02b_ecginstruct_overlap.py`.
- Script tải `ECGInstruct.json` của `PULSE-ECG/ECGInstruct` ở commit `264a7a397d1ded4b4b0cfc52324ec8274a2b4800` vào `data/ecginstruct/`, rồi kiểm sha256 LFS.
- Chỉ cần file văn bản 1,34 GB. Ảnh nằm ở 50 shard riêng (~2 TB) và không cần tải.

**Dùng ở đâu:** `configs/experiments.yaml` → `e7.exclude_seen_by_generators`. ECG trong danh sách này, và mọi ECG khác của cùng bệnh nhân, không được chọn vào E7/E9 (RULES.md quyết định 24).
