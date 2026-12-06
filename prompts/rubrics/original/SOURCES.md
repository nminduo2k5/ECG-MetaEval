# Prompt gốc của các rubric (bản sao nguyên văn)

Các file trong thư mục này được gửi cho mô hình **đúng như bản gốc**.
- Code không bỏ dòng `#`: prompt GEM có tiêu đề markdown bắt đầu bằng `#`.
- Không sửa tay các file này.
- `scripts/04_freeze_rules.py` và `tests/test_rubrics_original.py` so sha256 của từng file với bảng dưới. Lệch là chặn đóng băng luật.

Kiểm ngày 04/12/2026. Mỗi file GitHub được tải lại trực tiếp từ `raw.githubusercontent.com` ở đúng commit ghim trong bảng. Bản tải lại trùng từng byte với bản tải trước đó.

| File | Nguồn | sha256 của file trong repo |
|---|---|---|
| `pulse_report_eval_prompt.txt` | Giá trị chuỗi `report_eval_prompt` trong `evaluation/prompts.py` (dòng 25–46) của github.com/AIMedLab/PULSE @ `8496ead809f37344fa06dcbc6dccdc94d4f527a0`. Lấy bằng `ast.literal_eval`. Khớp Hình A9, phụ lục F của arXiv 2410.19008. | `e69e8578ee6c343dbf3d8f4b3cda075bfe21d7dfed06ea42eaf13296eee71df6` |
| `gem_prompts_evaluation.txt` | `gem_evaluation/prompts_evaluation.txt` của github.com/lanxiang1017/GEM @ `c8a580faae819c57c008e94fa080f5d3c6881769` (Apache-2.0). Chép nguyên byte. | `fe0191e3d1de4c0a8312d12a12e5b9894f542bd8c98380ff0e4e387f591b2d3e` |
| `ecgr1_interpretation_evaluation_prompt.txt` | `scripts/evaluation/grounded_interpretation/interpretation_evaluation_prompt.txt` của github.com/PKUDigitalHealth/ECG-R1 @ `1c5487801d3f131364a27f54a43ca94c5d81c5af` (Apache-2.0). Chép nguyên byte. **Chỉ để đối chiếu, không gửi cho mô hình.** | `d4472ecd112ea4b0669a061461275c67a053341e72aa0158b944f5e6819a0426` |
| `ecg_llm_system.txt` | System prompt ở phần phụ lục bổ sung mục 15 của arXiv 2607.16323v1 (ECG-LLM). Không có mã nguồn: repo ghi "upon publication". Dựng lại từ HTML arXiv (khối `S15.p2`), mỗi dòng của khối verbatim là một dòng. | `5117b269263f7bedbe550bd357ce8205c32f1ddf2a887245368ae07e60a57d86` |
| `ecg_llm_user.txt` | User prompt template ở cùng mục, khối `S15.p3`. | `90b7f2c73f7e32a057db60908bf7a4095aaec91ac66bf16e7e4f28efeb4300f4` |

## Cách mỗi prompt được dùng (khớp mã gốc)

### Report Score (PULSE / ECG-Bench)
- **Đầu vào:** ghép giống hệt dòng 53 của `evaluation/eval_report.py`:
  `f"{prompt} \n [The Start of Ground Truth Report]\n {R}\n [The End of Ground Truth Report]\n [The Start of Generated Report]\n {C}\n [The End of Generated Report]"`.
- **Gọi mô hình:** một tin nhắn `user`, `response_format={"type": "json_object"}` (dòng 55–62).
- **Điểm:** `compute_score` (dòng 102) lấy trung bình `Score` của mọi khóa rồi nhân 10, thang 0–100. Ở đây chia tiếp cho 100 để về thang 0–1.
- **Lưu ý:** prompt gọi khía cạnh thứ hai là "Waveform" nhưng dòng cuối lại yêu cầu "diagnosis, form and rhythm". Mã gốc lấy trung bình mọi khóa, nên ở đây cũng vậy.
- **Khác bản gốc khi câu trả lời lệch dạng** (công thức thì giống hệt): tên khóa không phân biệt hoa thường và khoảng trắng; `Score` nhận cả chuỗi số. `Score` ngoài thang 0–10, bool, NaN, khía cạnh không phải dict, hoặc câu trả lời rỗng/không phải dict bị coi là không đọc được: hỏi lại một lần, rồi điểm rỗng. `compute_score` của bản gốc gặp các câu này sẽ báo lỗi (KeyError, TypeError, JSONDecodeError) hoặc lấy trung bình cả giá trị ngoài thang (RULES.md mục 11).

### GEM (cùng tiêu chí với ECG-R1)
- **Điền prompt:** dùng `jinja2.Template(template, trim_blocks=True, lstrip_blocks=True).render(generated=C, groundtruth=R)` như `gem_evaluation/generate_gpt_eval.py`.
- **Gửi đi:** một tin nhắn `user`.
- **Tổng hợp từng tiêu chí** theo `process_grounding_scores.ipynb`, ô 6 và 8:
  - DiagnosisAccuracy = tỷ lệ mục có Score > 0, nhân 100.
  - LeadAssessmentCoverage = min(tổng, 12)/12 × 100.
  - LeadAssessmentAccuracy = tổng/24 × 100.
  - Các tiêu chí còn lại = tổng.
- **Điểm metric** = DiagnosisAccuracy (RULES.md quyết định 21). Cả 8 tiêu chí được lưu trong `raw`.
- **Vì sao một metric dùng cho cả hai bài:** tiêu chí 1–3 của ECG-R1 giống hệt GEM từng chữ, và `compute_metrics.py` của ECG-R1 tính DiagnosisAccuracy cùng cách.
- **Đọc câu trả lời:** như notebook đọc từng tiêu chí riêng. Khi cả câu không phải JSON/dict hợp lệ, danh sách DiagnosisAccuracy được đọc riêng (RULES.md quyết định 21).
- **Nguồn gốc, ghi rõ vì hai file không đi cùng một lần chạy ở upstream:**
  - prompt gửi đi = `gem_evaluation/prompts_evaluation.txt` (commit 980d3e5, 10/03/2025). Script ghim `generate_gpt_eval.py` @ c8a580f (dòng 40) đọc một file chưa công bố `GEM_Evaluation_PTBXL/prompts_evaluation.txt`; bản tháng 3 (980d3e5, dòng 60) đọc đúng file này;
  - bài báo (arXiv 2503.06073v2, phụ lục A.3) in một bản khác: tiêu chí 6 và 8 tên là ECGFeatureGrounding, ClinicalDiagnosticFidelity, biến `{{model_generated}}` và khối "Response Format" khác. Khóa trong notebook ghim theo tên của bài, nên `GEM_ALIASES` nhận cả hai cách gọi;
  - DiagnosisAccuracy = tỷ lệ mục có Score > 0 có từ notebook commit 793cdbb (16/05/2025, "update grounding score calculate ipynb for ptb-xl"). Trước đó (961fa6cd, 361784f) là trung bình điểm các mục dương / 2 × 100;
  - cặp "prompt công bố + tỷ lệ > 0" dùng ở đây chính là cặp của ECG-R1 (`compute_metrics.py` dòng 235; công thức trung bình điểm dương để trong comment ở dòng 236–239).

### ECG-LLM
- **Tin nhắn:** `system` + `user`.
- **Bỏ khối PTB-XL:** bài đánh dấu khối "For PTB-XL ground truth" là "#Added only for PTB-XL evaluation". Khối này cần hai trường (báo cáo gốc tiếng Đức và bản tiếng Anh), còn tham chiếu ở đây chỉ có một báo cáo. Vì vậy dùng bản system prompt của các bộ dữ liệu khác: bỏ khối đó và một dòng trống.
- **Điền user template:** dùng `str.format(gt=R, pred=C)`. Template có `{gt}`, `{pred}` và `{{ }}` nên đây là chuỗi format của Python, và mô hình nhận dấu ngoặc đơn.
- **Điểm** = (correctness + completeness + specificity) / 6. Bài báo không định nghĩa `total_score`.

**Chi tiết dựng lại từ HTML:**
- Dòng trống là các hộp verbatim rỗng (`ltx_pruned_first`).
- Ba dòng dài (dòng 3, 7, 9 của system) có 3 ô khoảng trắng ở đầu trong HTML. Đó là dấu xuống dòng tự động của LaTeX, không phải thụt lề, nên bị bỏ.
- Dấu nháy trong "don't" là dấu nháy ASCII (U+0027), không theo HTML. Trang HTML arXiv hiện cả 23 dấu nháy trong các khối verbatim của bài là U+2019, kể cả trong mã: đó là cách LaTeXML hiển thị dấu ' của phông chữ máy chữ. Trong PDF, dấu này là dấu nháy thẳng của phông cmtt (ToUnicode U+0027). Vậy prompt gốc của tác giả nhiều khả năng dùng dấu ASCII. Sửa ngày 06/12/2026 theo review; chỉ khác một ký tự so với bản trước (sha256 cũ `45fe73c8…`).

## Không có bản gốc công khai (giữ bản tái tạo, ghi "bản tái tạo")

- **DeepECG-Tok** (`../deepecgtok.txt`):
  - Chưa đọc được prompt judge của bài: toàn văn medRxiv 10.64898/2026.07.22.26358591 bị chặn (403).
  - Trang heartwise.ai/featured-publications/deepecg-tok chỉ mô tả công thức identified/(identified+missed+hallucinated) và dung sai.
  - Repo github.com/HeartWise-AI/ECG_LLM_Judge @ `eeca37caa184f488003f5947a713b1084b209864`:
    - không có giấy phép, nên không chép;
    - chỉ có prompt trích finding;
    - tính F1 − 0,1 × số khẳng định nguy hiểm không có căn cứ, **khác** công thức của bài.
- **CE-F1 kiểu ECG-Chat** (`../ce_f1_labels.txt`):
  - Bài (arXiv 2408.08849v2, mục V-C) chỉ nói nhãn của báo cáo do GPT-4 gán.
  - Prompt và mã đánh giá chưa công khai: README của github.com/YubaoZhao/ECG-Chat @ `3e4fe38bc9a662ee90c5f903d704506a8fbfc968` ghi "coming soon".

## CRIMSON

Không phải prompt riêng: dùng mã gốc trong `third_party/crimson_score_0_2_2/` (xem `NGUON.md` ở đó).
