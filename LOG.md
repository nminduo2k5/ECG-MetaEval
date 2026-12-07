# LOG — nhật ký hằng ngày

Mỗi ngày ghi ngắn ba mục: đã làm gì, gặp gì, quyết định gì (mục 11 của kế hoạch). Đây là nguồn để viết phần Methods và mục "Sai lệch so với kế hoạch" trong `RULES.md`. Khi sửa `configs/consistency.yaml` hay template, ghi cả lý do và tỷ lệ giữ lại trước và sau khi sửa.

## 06/12/2026

- **Đã làm**:
  - Thay prompt rubric bằng bản gốc (đã tìm và kiểm ngày 04/12, nguồn ở `prompts/rubrics/original/SOURCES.md`):
    - Report Score (PULSE), GEM / ECG-R1, ECG-LLM gửi đúng prompt gốc, đúng khung đầu vào và cách gọi, tính điểm như mã gốc (`src/ecgmeta/judges/rubrics.py`);
    - sha256 của từng file gốc được kiểm trong test, và `04_freeze_rules.py` chặn đóng băng nếu file bị sửa;
    - CE-F1 và DeepECG-Tok không có bản gốc công khai nên giữ bản tái tạo. Đầu mỗi file ghi nguồn đã kiểm và chỗ khác bài gốc.
  - CRIMSON: bỏ bản tái tạo `crimson_repro`, dùng mã gốc `crimson-score` 0.2.2 chép nguyên vào `third_party/` cùng mô hình gốc, metric `crimson` (quyết định 22). Thêm `scripts/14_crimson_smoke.py`: phải chạy và đạt trên đúng GPU + dtype trước khi chấm thật.
  - Ghi quyết định 21 (điểm GEM = DiagnosisAccuracy), 22 (CRIMSON gốc, dtype trên T4), 23 (ECG-LLM bỏ khối PTB-XL) vào `RULES.md` mục 14; sửa bảng metric mục 11.
  - `max_tokens` riêng cho GEM (4096) và Report Score (1024), vì bản gốc gọi GPT-4o không giới hạn và JSON 8 tiêu chí của GEM dài.
  - Kiểm lại toàn bộ PTB-XL bằng `scripts/verify_data.py`: 87.203/87.203 tệp khớp SHA256.
  - Kết quả `pytest`: 80 qua, 1 bỏ qua.
- **Gặp**:
  - Máy không có GPU. Mọi bước GPU chạy trên Colab/Kaggle (T4 16 GB, không có bfloat16, phiên tối đa ~12 giờ).
  - `scripts/11_run_metric.py` truyền tham số backbone cho mọi metric có `uses_llm`, kể cả GREEN, nên `--group transfer` sẽ dừng vì TypeError. Đã tách cờ `uses_backbone` (judge chạy qua server) khỏi `in_process_vllm` (metric tự nạp mô hình, như CRIMSON). Có test.
  - Mô hình của CRIMSON trên HF có file `model.safetensors.index.json` cũ, trỏ tới các shard không tồn tại. `hf_pin.py` lấy riêng `model.safetensors` và tải cả `chat_template.jinja`.
- **Quyết định**:
  - E5 chỉ gồm #8–#12, đúng kế hoạch ("phần LLM của #14 nếu tái tạo"): CRIMSON chạy mô hình riêng, không đổi backbone.
  - Nhóm `transfer` = GREEN, RaTEScore, CRIMSON. Trong `gpu_queue_A.sh`, CRIMSON chạy ở tiến trình riêng, sau bước chạy thử.

- **Kiểm tra 3 và chia lại E7/E9 (chiều 06/12)**:
  - `scripts/02b_ecginstruct_overlap.py` tải `ECGInstruct.json` của `PULSE-ECG/ECGInstruct` @ `264a7a39` (1,34 GB, kiểm sha256 LFS) vào `data/ecginstruct/` rồi đọc từng bản ghi. Kết quả ở `annotations/provenance/ecginstruct_ptbxl_ids.csv`:
    - 1.156.110 bản ghi, trong đó 288.783 bản ghi PTB-XL, tức 18.720 ECG;
    - fold 9 có 809 ECG, fold 10 có 816; không có báo cáo nào của fold 9–10.
    - Tập ID trùng với lần kiểm ngày 04/12.
  - Bảng kiểm tra 3 (RULES.md mục 15) ghi kèm trích dẫn và mục của từng bài.
  - Chia lại E7/E9 không dùng bệnh nhân mà mô hình đã thấy (quyết định 24, đề xuất).
    - Lần đầu loại theo ECG. Sau đó thấy 7 bệnh nhân của E7 (2 của E9) có ECG khác đã bị thấy, nên đổi sang loại theo bệnh nhân.
    - Chỉ `e7.csv`, `e9.csv`, `e7_swap.csv` đổi; dev, held-out, E8, MIMIC trùng sha256 bản đã commit.
    - E7 còn 0 ECG / 0 bệnh nhân đã thấy, E9 vẫn 20 ECG mỗi siêu lớp. E7 nghiêng về NORM hơn (360 so với 260), vì 423 ECG bù lấy ngẫu nhiên từ fold 10.
  - `configs/models.yaml`: ghi revision, prompt và cách giải mã của PULSE-7B, GEM, ECG-R1-8B (chưa chạy). Cả ba cần mã suy luận gốc, vì vLLM không nạp được kiến trúc của chúng.
- **Đối chiếu ngưỡng với văn bản AHA (chiều 06/12)**:
  - 4 PDF ở `refs/aha_ecg/`, thư mục không đưa vào git. Mỗi ngưỡng qua ba bước agent:
    - tìm câu trong văn bản;
    - chép lại câu đó trên ảnh trang, đọc <, ≥ và dấu trừ trên ảnh;
    - tìm cách bác bỏ.
  - PR có thêm một agent đọc tuần tự toàn văn và trích lại bằng công cụ thứ hai.
  - Kết quả ghi ở RULES.md mục 4 và trường `source` của `configs/thresholds.yaml`. Giá trị không đổi.
    - QRS ≥ 120 (phần III tr. e236, e237) và trục (phần III tr. e236, bảng) khớp đúng.
    - QTc 450/460 (phần IV tr. e246): văn bản dùng ≥, code dùng >.
    - QTc > 500 không có trong loạt văn bản, giữ nguồn Drew 2010.
    - PR > 200 và nhịp tim 60/100 không có trong phần I–IV. Nguồn cũ "phần III" của nhịp tim sai: phần III không có giá trị bpm nào.
  - `04_freeze_rules.py` cảnh báo khi `thresholds.yaml` còn "CHƯA CÓ NGUỒN".
- **Sửa bộ sinh lỗi số đo (quyết định 25)**:
  - Không đổi QRS trên ECG có LAFB/LPFB, vì tiêu chí 4 của hai block này là QRS < 120 ms.
  - Không sinh lỗi số đo trên ECG của người ≤ 16 tuổi.
  - Cờ QTc theo giới để trống khi không rõ giới.
  - Số ECG đủ điều kiện (`outputs/tables/ecgerr_type_coverage.csv`): QRS 1.153 → 1.047; AXIS, HR, PR, QTc giảm 2–3.
  - Chạy lại pilot: `python scripts/07_ecgerr.py pilot`, bản cũ lưu tự động ở `ecgerr/archive/20261206-120808/`.
    - Vẫn 495 bộ ba (165 chờ LLM) và 3.000 cặp L0.
    - Tỷ lệ giữ lại của kiểm tra A là 100% ở cả 26 ô template / ngân hàng câu, trước và sau khi sửa.
    - Không còn lỗi số đo nào trên ECG ≤ 16 tuổi, cũng không còn lỗi QRS nào trên ECG LAFB/LPFB.
  - Test mới:
    - `tests/test_splits_e7.py`: E7/E9 không chứa ECG hay bệnh nhân đã thấy;
    - ba test trong `tests/test_errors_levels.py`: LAFB/LPFB, tuổi, giới.
  - Kết quả `pytest`: 84 qua, 1 bỏ qua.
- **Gặp (chiều 06/12)**:
  - Cả ba mô hình sinh báo cáo đã thấy 816 ECG fold 10. Nguyên nhân: ECG-QA chia train/test theo bệnh nhân, không theo fold PTB-XL, và ECGInstruct lấy phần train của ECG-QA.
  - Bộ sinh lỗi cũ có hai chỗ sai:
    - nâng QRS lên ≥ 120 trên ECG có LAFB/LPFB: 63 lỗi trong kho cặp pilot, trong đó 3 bộ ba L2 đã vào pilot;
    - áp ngưỡng người lớn cho trẻ em: 14 lỗi trong kho cặp, chưa bộ ba nào vào pilot. Ví dụ ECG 15001 (16 tuổi) có trục 78° → 108° bị gắn nhãn L2.
- **Quyết định (chiều 06/12)**:
  - Quyết định 24 là đề xuất. Quyết định 25 đã làm trong code. Cả hai chờ thầy xác nhận trước khi gắn tag.
  - Chưa đổi, chờ thầy:
    - chiều so sánh QTc phụ (≥ hay >);
    - mốc QRS chung (phần III dùng > 110 ms);
    - cách đọc trục ở đúng −30° / 90°;
    - nguồn cho PR và nhịp tim. Đề xuất tải thêm hướng dẫn nhịp chậm ACC/AHA/HRS 2018 và hướng dẫn nhịp nhanh trên thất ACC/AHA/HRS 2015 vào `refs/aha_ecg/`.

- **Chế độ theo lô cho mô hình sinh báo cáo (commit ca550e7)**: mô hình chạy mã suy luận riêng (`adapter: command`) được nạp một lần cho mọi ECG còn thiếu; mỗi báo cáo xong được ghi log ngay; chạy lại thì làm tiếp phần còn lại.
- **Đọc đề cương, điền taxonomy (tối 06/12)**:
  - File "Đề cương nghiên cứu ECG-MetaEval (2).docx". Trích toàn văn, kể cả 28 content control của Google Docs mà python-docx bỏ qua (trong đó có H8 "Kendall τ ≥ 0,6", cột "Ví dụ" của Bảng 13 và các ví dụ L0/L1/L2).
  - `configs/taxonomy.yaml` và RULES.md mục 3 chép từ Bảng 13 (mục 6.1):
    - mức nghiêm trọng của cả 13 loại đã khớp từ trước;
    - cột dev/held-out: bản tạm của code xếp ngược 4 loại. Đã sửa: `bbb_swap`, `fabrication` → dev; `avb_grade`, `negation` → held-out;
    - đề cương tự ghi cách xếp `omission`, `certainty`, `hr` là đề xuất của bản đề cương, "cần chốt trước mốc cố định quy tắc";
    - cột thứ tự thay thế (E3) đề cương không nêu giá trị: giữ đề xuất của code, chờ thầy duyệt.
  - Đổi cột này không vi phạm quy tắc vàng 2: chưa có bước chỉnh nào dùng nó (chưa có `splits/dev_tuning.csv`, chưa chạy judge; các chỉnh sửa ở pilot không phụ thuộc loại lỗi).
  - Chạy lại pilot. 4 tệp đầu ra giống hệt bản trước, trừ cột `error_split` ở đúng 4 loại: 156/495 bộ ba, 4.183/16.161 cặp cấu trúc, 52/165 bộ ba chờ LLM; L0 không đổi. Bản cũ ở `ecgerr/archive/20261206-124903/`. Bảng E1 chỉ đổi cột `error_split`.
  - `04_freeze_rules.py` hết mục chặn về taxonomy. Thêm mục chặn mới: RULES.md hoặc `configs/*.yaml` còn dòng "chờ thầy" / "cần thầy chốt" (hiện 19 dòng). Chưa gắn tag.
- **Sửa theo review commit cfe1e03** (workflow 8 agent, mỗi phát hiện có agent phản biện; 11 phát hiện được xác nhận, 2 bị bác bỏ):
  - CRIMSON không chạy được trên T4 với cấu hình cũ:
    - `dtype: auto` chọn float16, mà vLLM ≥ 0.10.2 từ chối float16 với `gemma3_text`; float32 thì không vừa một T4. Nay `auto` chọn float32 khi GPU không có bfloat16. `check_crimson_runtime` từ chối float16, float32 thiếu bộ nhớ, và `--tp` lớn hơn số GPU, trước khi tải mô hình.
    - Mô hình cần transformers ≥ 5.3 (RoPE lưu dạng `rope_parameters`). Với transformers 4.x, vLLM cũ chạy thiếu hệ số ×8 mà không báo lỗi. Nay kiểm phiên bản theo pin của gói (transformers ≥ 5.3.0, vllm ≥ 0.18.0) và ghi phiên bản vào config.
    - Thêm `requirements-crimson.txt` (môi trường riêng) và các biến `CRIMSON_PY`, `CRIMSON_GPUS`, `CRIMSON_ARGS` cho bước 7 của `gpu_queue_A.sh`.
    - Smoke test: chỉ 6 cặp cố định là không được hỏng; cặp dev cho phép tối đa 5% câu không đọc được, như gói gốc coi vài câu hỏng là bình thường.
  - Hỏi lại khi JSON hỏng: lời nhắc được nối vào lượt user cuối, không thêm lượt user thứ hai. Gemma 3 (MedGemma) từ chối hai lượt user liền nhau, nên trước đây mọi lần hỏi lại trên MedGemma đều lỗi.
  - GEM: khi cả câu trả lời không phải JSON hợp lệ, đọc riêng danh sách DiagnosisAccuracy, như notebook gốc đọc từng tiêu chí.
  - CE-F1: dict không có nhóm nào không còn được tính là "không có mã". DeepECG-Tok: `"missed": "none"` không còn bị đếm theo số ký tự.
  - `structured_output: none` báo lỗi khi lời gọi cần JSON mode hay schema. Log ghi ràng buộc thật sự đã gửi.
  - Prompt ECG-LLM: dấu nháy U+2019 đổi thành ASCII (HTML arXiv hiển thị sai; PDF là nháy thẳng), cập nhật sha256.
  - Tài liệu: RULES.md mục 11 (định nghĩa "không đọc được" của từng rubric), quyết định 21 (cách đọc và nguồn gốc prompt/notebook GEM), quyết định 22; `SOURCES.md`; `NGUON.md`.
  - Hai phát hiện bị bác bỏ: test "giống bản gốc" của Report Score/GEM, và test định tuyến tham số của `11_run_metric.py`.
  - Kết quả `pytest`: 114 qua, 1 bỏ qua.
- **Còn chạy**: workflow đối chiếu toàn bộ đề cương với code; hai workflow nghiên cứu mô hình sinh báo cáo và hạ tầng Colab/Kaggle.
- **Chạy 3 mô hình sinh báo cáo bằng mã của tác giả (tối 06/12)**: dựa trên nghiên cứu từng mô hình (mỗi mô hình có agent kiểm chứng lại từng nhận định với repo, HF và PyPI). Chi tiết ở RULES.md quyết định 26, 27.
  - Đầu vào riêng cho từng mô hình (`src/ecgmeta/generation/inputs.py`, lệnh `09_generate_reports.py render`):
    - ảnh vẽ bằng công cụ vẽ của chính mô hình (`render_profiles`): ECG-image-kit v1.0.0 cho PULSE, bộ vẽ trong repo GEM cho GEM và ECG-R1;
    - bản ghi WFDB 500 Hz cho mô hình đọc tín hiệu;
    - chỉ vẽ ảnh còn thiếu; `index.csv` ghi sha256 của mọi ảnh và bản ghi.
  - Đầu vào giống hệt chỉ gọi mô hình một lần (`run_generators.input_id`). Điều kiện tín hiệu 0 dùng một bản ghi 0 chung; điều kiện bệnh nhân khác dùng đúng đầu vào thật của ECG đối tác. Mỗi mô hình cần khoảng 1.001 lượt cho E7 thay vì 3.000.
  - Wrapper `scripts/generators/{pulse,gem,ecg_r1}.py` gọi đúng điểm vào của tác giả, ghi từng báo cáo ngay khi xong (chạy lại thì làm tiếp phần còn thiếu), gắn cờ đầu ra hỏng (rỗng, "!!!!", lặp, thiếu `</think>`).
  - Script cài cho Colab/Kaggle: `setup_render.sh`, `setup_pulse.sh`, `setup_gem.sh`, `setup_ecg_r1.sh` (venv Python 3.10 riêng, repo và mô hình ghim commit, kiểm GPU, lưu pip freeze).
  - ECG-CoCa của GEM và ECG-R1: mặc định dựng bản thay thế từ chính safetensors của mô hình (`coca_standin.py`). Giá trị của tệp gốc bị trọng số trong safetensors ghi đè khi nạp, nên đầu ra không đổi; tránh tải tệp pickle không rõ giấy phép từ Google Drive.
  - Phát hiện khi kiểm chứng: một T4 không đủ cho PULSE fp16 và ECG-R1 fp16 (cần 2xT4, L4 hoặc A100); GEM vừa một T4. Ảnh PULSE vẽ 100 dpi vì ảnh 2200x1700 bị thu 3,27 lần. Số ECG E7 có ảnh của tác giả PULSE là 217 (không phải 240).
  - Còn chờ: kiểm chứng GEM và ECG-R1 (có thể đổi pin trong `setup_gem.sh`, `setup_ecg_r1.sh`); chưa chạy thật trên GPU nào.
  - `pytest`: 124 qua, 1 bỏ qua.

- **Rà ECGErr theo đề cương, sửa 3 chỗ lệch (chiều 06/12)**: lượt rà đề cương nhóm "dựng ECGErr" ra 16 mục. Tôi đọc code và dữ liệu, xác nhận 3 mục là code lệch chữ đề cương, và sửa (RULES.md quyết định 28):
  - ECGE-01: không sinh lỗi số đo trên ECG có NORM. Câu "Normal ECG" phụ thuộc mọi số đo; trước đó 24,8 % cặp L2 có C⁻ "Normal ECG … PR 206 ms". Kho cặp toàn pool vẫn có 900 / 900 / 900 / 850 cặp L1+L2 cho trục / nhịp tim / khoảng / QTc.
  - ECGE-02: bảng luật nhất quán.
    - Đổi sang AF/AFL thì bỏ thêm các mã dựa trên PR và mã mô tả sóng P. CLBBB bỏ LAFB/LPFB. 3AVB bỏ LPR.
    - Thêm mã không đi cùng "Normal ECG" thì bỏ NORM. Danh sách lấy theo tần suất đồng xuất hiện trong PTB-XL.
    - Không thêm 1AVB lên ECG AF/AFL hay block AV độ cao.
    - Loại "mâu thuẫn nội tại" nay cũng áp bảng luật, trừ đúng trường nó cố ý giữ.
  - ECGE-09: `classify_change` xét đổi phía ngưỡng trước (L2), rồi mới xét dung sai (L0), đúng Bảng 14. Trước đó QTc 490 → 510 bị xếp L0 và bị bỏ qua khi chấm.
  - Kho cặp pilot trước và sau sửa:

    | Trường hợp | Trước | Sau |
    |---|---|---|
    | Cặp số đo L1/L2 trên ECG NORM | 930 | 0 |
    | C⁻ có AF kèm mã sóng P/PR hay NORM | 674 | 0 |
    | C⁻ có CLBBB kèm LAFB/LPFB | 102 | 0 |
    | C⁻ có 3AVB kèm LPR | 10 | 0 |
    | C⁻ có NORM kèm mã bất thường do lỗi thêm vào | 421 | 0 |

    Các mâu thuẫn còn lại đều có sẵn trong ECG gốc (R và C⁺ cũng có).
  - Tỷ lệ giữ lại của kiểm tra A: 100 % ở mọi ô template / ngân hàng câu, cả trước lẫn sau sửa. Đã đọc mẫu bằng mắt.
  - Pilot chạy lại ba lần trong lúc sửa. Mọi bản cũ nằm trong `ecgerr/archive/20261206-140626/`, `20261206-140824/` và `20261206-141031/`; bản trước mọi sửa là `20261206-140626/`.
  - Chưa sửa vì cần thầy quyết: ECGE-03 (kết luận chính phải đứng được trên cả template lẫn ngân hàng), ECGE-04 (avb_grade chỉ 182 cặp, bbb_swap 269, dưới mức 500), ECGE-05 (GREEN nền Llama 2, cùng họ với mô hình viết lại Llama-3.1), cùng các mục thấp hơn. Tất cả đưa vào danh sách gửi thầy.
  - Các luồng nền (kiểm chứng GEM / ECG-R1, runbook Colab/Kaggle, ba nhóm rà đề cương còn lại) dừng phản hồi API từ 13:32, chưa có kết quả.
  - `pytest`: 129 qua, 1 bỏ qua.

- **Sửa theo lượt rà đề cương và dựng hạ tầng GPU (tối 06/12)**: lượt rà toàn bộ đề cương ra các mục ECGE, HYPO, METR, DATA, CRIT. Chia bốn gói làm song song (A1 kiểm định giả thuyết, A2 các thí nghiệm khác, A3 ECGErr / judge / đóng băng, B hạ tầng Colab / Kaggle), mỗi gói có một lượt review riêng, rồi ráp lại. Chỉ chạy kiểm thử trên dữ liệu tổng hợp; không chạy gì trên ECG held-out hay dữ liệu thật; không commit.

  | Nhóm | Mục | Đã sửa |
  |---|---|---|
  | Kiểm định E2 | ECGE-03, HYPO-04, 05, 09 | Template là kết quả chính, phải đúng cả trên ngân hàng câu (`E2_detection`). Họ 1 chỉ gồm FINAL_METRICS, mỗi loại lỗi một họ Holm, α một phía 0,025. "Đáng tin" xét từng loại lỗi với FAR cùng cách hiện thực hóa. |
  | Kiểm định E6 | HYPO-01, 02, 03, 08, 13, METR-02, 03, DATA-10, 18 | H6, H7b chỉ trên ECG held-out ∩ loại lỗi held-out, biên 0,05, họ 2 theo ô nhóm lỗi × cách hiện thực hóa. H6 phải đạt với cả hai judge đơn. Thêm quy tắc tăng `eval_set.n` cho H7a (`12_analyze.py e6-precision`). |
  | Giả thuyết | HYPO-06, 07, 10, 14, 16, METR-04, DATA-01 | Khóa đăng ký trước cho H1–H5, H9 trong `thresholds.yaml`. H5 đổi thứ hạng theo backbone (E9) và không vượt trội y khoa. H8 theo −τ thật, chỉ 17 metric cuối. |
  | Bảng phụ, CI | ECGE-10, 11, 13, 14, HYPO-12, 17, 18, 19, DATA-04, 05, 11, 15, CRIT-03 | Tự ưu tiên, chiều lỗi, nhóm lỗi, C⁺ so với R, khoảng cách câu chữ; CI theo ECG cho τb, τ thật, E4, E8; Wilson và κ bịa ở E9; file phân xử; E7 theo siêu lớp; T2 đủ cột. |
  | Nhãn, T3, hình | METR-08, 10, 11, DATA-02, 03 | Nhãn "bản tái tạo ..." theo từng metric; bảng T3 sinh từ `models.yaml`; F3–F5 theo TABLE 22, F1 vẽ tay; F2 vẽ phần template, đánh dấu ô mà ngân hàng câu cho kết luận khác. |
  | ECGErr | ECGE-04, 06, 07, 08, 12 | Bỏ sót chỉ xóa mã MI / thiếu máu / tổn thương (quyết định 29). Đếm cỡ mẫu theo từng ô. Giới chỉ là metadata. QTc ghi là suy ra từ dung sai QT. |
  | Judge, metric | METR-01, 05, 06, 12, 13, 15 | Prompt judge đơn dựng bằng code từ nguyên văn a1–a6. Ghi chú mức trần của Struct-Rule và F1-ECGBERT. HR thuộc agent 3. Không so giai đoạn nhồi máu. |
  | Đóng băng | CRIT-02, ECGE-12, 16, DATA-17 | Guard khóa cả RULES.md và mã phân tích; gói OSF có mã phân tích; `04_freeze_rules.py` cảnh báo "Giá trị tạm:" và đòi đủ `eval5000`, `dev_tuning`, `e5_medgemma`; `13_self_check.py` kiểm "guideline-derived severity prior" và cách gọi bác sĩ. |
  | Hạ tầng GPU (gói B) | METR-09, 14, DATA-08, 09, ECGE-05, METR-07 | Stage, preflight, đóng gói bundle, notebook, đồng bộ về nhà (`docs/COLAB_KAGGLE.md`). Lớp số học (dtype / nén / vLLM / họ GPU) nằm trong `config_hash`; runs.csv ghi GPU, dtype, tp, server. Pilot 20 ECG của bộ sinh. `--subset e9`, `--subset e5_medgemma`, `--shard`. Quy tắc họ mô hình xét cả GREEN, CRIMSON; ngoại lệ `FAM-EXC-GREEN`. |

  - Ráp các gói (tích hợp):
    - Kiểm khớp tên: `11_run_metric.py --subset e9` và `gpu_queue_B.sh` ghi vào `outputs/raw/<rubric>/<backbone>/run0`, đúng chỗ `e9.py` / `e5.py` đọc; khóa `e5.medgemma_subset` dùng chung ở `11_run_metric.py`, `e5.py`, `gpu_queue_B.sh`; đường dẫn guard khóa nằm trọn trong gói OSF. Có test (`tests/test_integration_contracts.py`).
    - Rủi ro đã chặn: bảng điểm chỉ đọc cấu hình mới nhất của một thư mục. Nếu phần E9 của một backbone chấm bằng mã khác phần E5 (hoặc chấm bù cặp E7 sau khi sửa mã), phần cũ bị ẩn mà không báo. Nay `load_scores` in cảnh báo kèm số dòng bị ẩn. Hàng đợi B chấm E9 ngay sau E5 trong cùng phiên.
    - Thêm khóa `h5_medical_nonsuperiority_margin: 0.02` (chờ thầy) vào `thresholds.yaml`; không đổi giá trị đã duyệt nào.
    - `12_analyze.py mixed` truyền cột `field` cho E4 (PR khác QRS khi tính |Δ|/dung sai).
    - `13_self_check.py`: kiểm nhãn theo `RECONSTRUCTION_LABEL` (cả cột `rubric` của E5 / E9); F1 vẽ tay.
    - README dùng tên "guideline-derived severity prior".
    - RULES.md: viết lại mục 9 theo đề cương 7.3; thêm quyết định 29–34; mục 1 có kế hoạch dự phòng TABLE 24 và kiểm cỡ mẫu theo ô; mục 16 có 5 dòng (mốc cố định lùi, E5 rút gọn, ngân hàng câu = template tại vị trí lỗi, F1-ECGBERT, hình).
  - Ghi chú từng gói:
    - A1: E2 chạy họ 1 riêng cho từng cách hiện thực hóa; E6 kiểm H6 / H7b trên loại lỗi held-out; `results.py` kết luận H1–H4, H6, H7, H9 theo đề cương. Review: H2 trả "chưa đủ dữ liệu" khi chọn cận dưới CI mà E3 chưa có CI; thêm `h3_highest_rule`.
    - A2: E5 rút gọn (so backbone trên bộ ba chung, δ từ `dev_tuning` cho mọi backbone), E9 xếp hạng theo rubric × backbone. Review: đổi thứ hạng chỉ so trên ECG cả hai backbone đều chấm đủ.
    - A3: bỏ sót theo nhóm mã, đếm theo ô, prompt judge đơn, kiểm wording. Đổi prompt nên hash của ba judge đơn đổi.
    - B: chạy theo stage trên một lớp số học; phiên không đạt kiểm tra bị cách ly khi đồng bộ về nhà.
  - `pytest`: 326 qua, 1 bỏ qua (thêm 10 test hợp đồng giữa các gói trong tests/test_integration_contracts.py).
  - `04_freeze_rules.py` (chỉ kiểm tra, không `--commit`): còn CHẶN vì các dòng "chờ thầy" và vì thiếu `splits/eval5000.csv`, `dev_tuning.csv`, `e5_medgemma.csv`.
- **Còn phải làm trước tag `rules-frozen`** (ngoài các câu hỏi cho thầy):
  - Chạy lại `python scripts/07_ecgerr.py pilot` (luật bỏ sót đổi), đếm chiều negation / certainty và ghi vào RULES.md quyết định 1, rồi `07_ecgerr.py eval-sets` và `11_run_metric.py --write-medgemma-subset`.
  - Chạy lại vòng chỉnh trên dev cho ba judge đơn (prompt mới) trước `judge-frozen`; sau pilot ECGJudge chạy `12_analyze.py e6-precision` và ghi kết quả vào đây.
  - Lấy văn bản IEC 60601-2-25 và Kligfield 2018; viết rubric mức nghiêm trọng có trích trang AHA (quyết định trong RULES.md mục 6).
  - Chưa làm: HYPO-11 phần E2 (δ của mọi metric trên cùng cơ sở). Các mục DATA-07, 12, 13, 16 và CRIT-01 đã xử lý hoặc chuyển thành việc mở ở mục "Đóng các mục rà đề cương còn lại" bên dưới.
- **Câu hỏi chờ thầy** (chi tiết ở RULES.md, mỗi câu có chữ "chờ thầy" nên tag bị chặn đến khi trả lời):
  1. Bảng 13: chốt ba ô dev/held-out đề cương để ngỏ (bỏ sót → dev, mức chắc chắn → held-out, sai nhịp tim → dev).
  2. Duyệt thứ tự mức nghiêm trọng thay thế cho phân tích độ nhạy E3 (cột severity_alt, đề xuất của code).
  3. Ngưỡng theo văn bản AHA (RULES mục 4, điểm 1–5 và 7): QTc phụ ≥ hay >; nguồn 500 ms; Bazett; QRS 120 hay 110 ms; trục có tính đầu mút không; nguồn của PR 200 ms và nhịp tim 60/100.
  4. Quyết định 24: E7/E9 chỉ lấy ECG fold 10 của bệnh nhân mà ba mô hình sinh báo cáo chưa thấy.
  5. Quyết định 25: ba luật số đo theo văn bản AHA (không đổi QRS khi có LAFB/LPFB, bỏ người ≤ 16 tuổi, không rõ giới thì để trống cờ QTc theo giới).
  6. Quyết định 26: ECG-R1 chấm phần sau </think> hay toàn bộ đầu ra như tác giả.
  7. Quyết định 27: cách vẽ ảnh đầu vào của từng mô hình sinh, và giữ thứ tự chuyển đạo PTB-XL gốc cho ECG-R1.
  8. Cỡ mẫu: avb_grade (≈182 cặp, ≈85 trên held-out) và bbb_swap (268 ECG) dưới 500 bộ ba mỗi ô; chấp nhận và báo CI rộng, mở pool sang fold 1–8, hay gộp avb_grade với loại khác?
  9. Mốc cố định quy tắc lùi từ 04/12 sang ngày gắn tag: chọn ngày mới.
  10. E5 rút gọn (backbone chính 3 lần, backbone khác 1 lần, MedGemma 2.000 bộ ba) là dùng bước 2 của TABLE 24 trước bước 1: thầy có đồng ý không?
  11. Họ 1: mỗi loại lỗi một họ Holm hay một họ cho mọi ô; giữ B = 1.000 hay dùng nhiều vòng hơn / p xấp xỉ chuẩn?
  12. H6: đạt = hiệu ≥ 0,05 và p Holm < 0,05 cho hiệu > 0, hay p Holm < 0,05 với H0: hiệu ≤ 0,05?
  13. Họ 2: "nhóm lỗi" là cột Nhóm của Bảng 13 hay dev/held-out; H6 đòi mọi ô (≈128–256 bộ ba mỗi ô) hay xét hiệu gộp; chỉ ô template + ngân hàng câu hay cả LLM?
  14. H7a: mức trần khi phải tăng eval_set.n vì CI 90% dự kiến rộng hơn ±0,02.
  15. H7b: phải đạt riêng ở ngân hàng câu và ở LLM, hay chỉ cần phần gộp hai phần đạt?
  16. H1: định nghĩa "gần 0,5" (CI chứa 0,5 hoặc |D_p − 0,5| ≤ 0,05); "lỗi đổi bệnh" có gồm omission và fabrication không?
  17. H2: quyết theo ước lượng điểm τb hay cận dưới CI 95%?
  18. H3: danh sách "LLM-judge cỡ 8B" và cách hiểu "FAR cao nhất" (trung bình theo họ hay từng metric)?
  19. H4: duyệt ba ngưỡng 0,10 / 0,05 / 0,10 cho ba vế.
  20. H5: duyệt cách đọc ba vế và biên không vượt trội 0,02; dùng cận trên CI hai phía hay một phía; một lần đổi thứ hạng có cần biên tối thiểu hay bootstrap không?
  21. Qwen3-30B-A3B (MoE, ~3,3B tham số kích hoạt) có được coi là cùng cỡ với MedGemma 27B và lớn hơn 8B/14B, hay đổi sang mô hình dày ~32B 4-bit?
  22. δ của FAR: có tính lại δ của mọi metric trên dev_tuning để FAR của ECGJudge và các metric khác cùng cơ sở không?
  23. Chiều lỗi: giữ tỷ lệ negation absent→present và certainty lên/xuống như hiện có, hay cân bằng hai chiều?
  24. Bộ B đã học trên ECG nguồn của 70 câu ngân hàng: huấn luyện lại B không có các ECG đó, lấy ngân hàng từ ECG B không dùng, hay giữ và báo F1 của B trên câu ngân hàng?
  25. Agent 5 không so giai đoạn nhồi máu: giữ như vậy hay thêm trường giai đoạn và xếp lệch giai đoạn vào một loại lỗi có sẵn?
  26. Bỏ sót: khi thiếu ECG có được xóa mã ngoài nhóm thiếu máu/nhồi máu không, và nếu có thì mức nghiêm trọng là gì?
  27. Struct-Rule dùng chung regex số đo và luật mâu thuẫn với bộ A: viết bộ trích số đo độc lập, hay ghi kết quả trên 5 loại đó là mức trần và báo thêm H7a/H7b không có 5 loại này?
  28. E9: sai_muc có cần mức nghiêm trọng riêng theo họ mã không, và sai_vung ở mã không phải MI tính mức nào?
  29. Quy tắc họ mô hình có áp cho GREEN (nền Llama 2, cùng họ Llama-3.1 viết lại) không: đổi mô hình viết lại chính, hay giữ ngoại lệ FAM-EXC-GREEN và loại GREEN trên phần LLM khỏi kết luận?
  30. Ngân hàng câu dùng câu template tại vị trí lỗi ở avb_grade, negation, 4 loại số đo: thêm câu thật đã kiểm tay, hay cho phần LLM thay vai kiểm tra lại cho các loại này?
  31. Quyết định 35: phiên bản tham chiếu thứ ba (báo cáo gốc PTB-XL). Bỏ và coi như E8 đã phủ (ghi mục 16), hay thêm R_original cho báo cáo gốc tiếng Anh và chạy thêm E2 các metric không dùng GPU trên pool held-out?

- **Chỉ đạo mới (06/12)**: thầy đã duyệt đề cương. Các câu hỏi còn mở do nhóm quyết, ghi ngày quyết cạnh từng câu, rồi báo thầy. Đã ghi một dòng vào đầu RULES.md. Chưa đổi nhãn câu hỏi nào; nhóm quyết từng câu ở lượt sau.

- **Đóng các mục rà đề cương còn lại (đêm 06/12)**: chỉ sửa tài liệu và `e6.py`; không chạy gì trên ECG held-out hay đầu ra thật; không commit.
  - HYPO-13: file kế hoạch mục 8.3 có bước kiểm độ chính xác cho H7a trước tag `judge-frozen` (`12_analyze.py e6-precision`). RULES.md mục 9.3 trỏ tới bước này. Thêm một ý: `splits/` và `configs/` khóa ở tag `rules-frozen`, nên tốt nhất chạy bước này trước tag đó; chạy sau thì việc tăng `eval_set.n` phải ghi vào mục 16.
  - HYPO-16: file kế hoạch (E9) nay ghi "xếp hạng theo −τ thật (âm hơn là tốt hơn)", chỉ cho 17 metric cuối, khớp RULES.md mục 9.4.
  - METR-12: `e6.py` thêm cột `note` vào `E6_T5` (dòng ablation bỏ agent 2 và agent 3) và bảng `E6_ablation_note` (ghi chú dưới bảng ablation: lỗi loại hr thuộc agent 3). Test: `tests/test_e6_ablation_note.py`.
  - DATA-12: đếm số bản ghi có giá trị hợp lệ từng trường trong `splits/mimic_*.csv` (chỉ đếm, `mimic.derive_measurements`, không chấm metric). Dev: 500 bản ghi; HR / QRS / QT / QTc / trục 500; PR 428. Held-out: 500 bản ghi; HR / QRS / QT / QTc 500; trục 498; PR 431. Ghi vào RULES.md mục 2, dòng `mimic_*.csv`. Không đổi bộ chia.
  - DATA-16: đầu RULES.md ghi thầy duyệt mục 1–7 của mục 14 file kế hoạch ngày 03/12/2026 (chép đúng nội dung từng mục).
  - DATA-07: thêm quyết định 35 vào RULES.md mục 14 (câu hỏi mở, câu 31 ở trên). Đã kiểm số: 71% Đức là số của draft mà đề cương chép lại; số đo của repo là 41,6% Đức (toàn PTB-XL) và 30,6% (fold 9–10), RULES.md mục 15. 535 báo cáo bị cắt ở 255 ký tự (quyết định 18).
  - CRIT-01: tạo `docs/search_log.md`. File ghi ba đợt tìm tài liệu theo đúng lời đề cương (đợt 1, 2 chỉ biết là "trước 13/11/2026"; đợt 3 ngày 19/11/2026, tìm web tổng quát, sáu nhóm từ khóa), bảng rà hằng tuần đến 15/01/2027 và bảng đợt cuối tuần 11/01/2027. File kế hoạch mục 11 có thêm hai việc này.
  - ECGE-11: số đếm chiều negation / certainty vẫn chờ chạy lại pilot (RULES.md quyết định 1).
  - RULES.md mục 9: sửa câu chữ ở ba chỗ (H2: "bảng E3 thiếu cột CI"; H3: bốn rubric chấm bằng backbone chính `main/run0`; mức trần Struct-Rule chỉ áp khi câu hỏi của quyết định 30 còn mở).
- **Việc mở** (chưa có ghi nhận trong repo; không tự điền):
  - 👤 Thư xin trọng số F1-ECGBERT gửi tác giả ECG-LENS: LOG.md, RULES.md và git log không có ghi nhận nào là thư đã được gửi. Việc của người dùng: gửi thư (hoặc xác nhận đã gửi), rồi ghi ngày gửi, người nhận và trả lời (hoặc không trả lời) vào đây và cạnh metric #7 ở RULES.md mục 11, trước tag `rules-frozen`.
  - 👤 Người gán nhãn thứ hai của E9 và bác sĩ tim mạch phân xử (mục 8 trong mục 14 file kế hoạch): repo chưa ghi ai, cũng chưa ghi buổi họp 04/12 có diễn ra hay không. Cần ghi ai làm, ngày xác nhận, và có mời được bác sĩ phân xử không. Nếu không có bác sĩ, quyết định 33 đã có cách thay: thảo luận có ghi biên bản. Phải chốt trước khi bắt đầu gán nhãn E9.
  - Thứ tự ưu tiên tạp chí (mục 9 trong mục 14 file kế hoạch): chưa ghi; có thể để sau E6, E9.
  - Rà công trình cạnh tranh hằng tuần: chưa có lượt nào được ghi trong `docs/search_log.md`. Lượt đầu: tuần 07/12/2026.

- **Áp các quyết định thầy duyệt (tối 06/12/2026)**: thầy duyệt toàn bộ các mục còn mở, đúng như đề xuất (28 mục; các câu hỏi ở danh sách trên). Mọi chỗ "chờ thầy" / "cần thầy chốt" trong RULES.md và `configs/*.yaml` (68 dòng) được thay bằng quyết định kèm "(thầy duyệt 06/12/2026)". RULES.md có thêm dòng đầu file. Chỉ chạy test trên dữ liệu tổng hợp; không chạy gì trên ECG held-out hay đầu ra thật; không commit.

  | Quyết định | Nội dung | Sửa ở đâu |
  |---|---|---|
  | 1, 2 | Ba ô Bảng 13 như cột Tập; giữ `severity_alt` | RULES mục 3; `taxonomy.yaml` (chỉ đổi ghi chú) |
  | 3 | QTc theo giới: ≥ 450 nam / ≥ 460 nữ (trước là >) | `ecgerr/levels.py` (`abnormal`, `variant="sex"`); RULES mục 4, 9.5; chữ T2 ở `e1.py` |
  | 4 | Giữ 500 ms, Bazett, QRS 120, trục theo bảng; PR 200 và HR 60/100 là quy ước | RULES mục 4: thêm một dòng "Giá trị tạm" (cảnh báo, không chặn) |
  | 5, 6 | Giữ quyết định 24, 25, 27; ECG-R1 chấm phần sau `</think>` | RULES mục 14; ghi chú `experiments.yaml`, `models.yaml` |
  | 7 | Bỏ sót: mã phụ chỉ khi cả loại thiếu, mức significant | `taxonomy.yaml`: `secondary_severity: significant` |
  | 8 | avb_grade, bbb_swap: chấp nhận, báo CI rộng; không mở fold 1–8 | RULES mục 1 |
  | 9, 10, 28 | Mốc cố định = ngày gắn tag (dự kiến 07/12/2026); E5 rút gọn; bỏ tham chiếu thứ ba | RULES mục 16 (thêm dòng tham chiếu thứ ba) |
  | 11–18 | Khóa quyết định | `thresholds.yaml`: `h1_diagnostic_types` thêm omission, fabrication; `h2_decide_on: ci_lo`; các khóa khác giữ giá trị; bỏ chữ "chờ thầy" |
  | 14 | Trần tăng `eval_set.n`: phần template tối đa gấp đôi | khóa `h7a_enlarge_max_factor: 2`; `e6.h7a_precision` có `n_template_cap`, `capped`, `halfwidth_at_cap`; `12_analyze.py e6-precision` in trần |
  | 18 | H5 đổi thứ hạng: tính trên ước lượng điểm, báo tỷ lệ bootstrap | `e9.swap_boot_share`, cột `swap_boot_share` của `E9_backbone_swaps` |
  | 19 | δ của mọi metric trên `dev_tuning` (HYPO-11 phần E2) | `common.far_delta_basis`; E2, E4 (PTB-XL), E8 có cột `delta_basis` |
  | 20 | Giữ Qwen3-30B-A3B (MoE, ~30,5 tỷ tổng / ~3,3 tỷ kích hoạt) | RULES mục 11; ghi chú `models.yaml` ở `q30b_4bit` |
  | 21 | GREEN trên phần LLM chỉ mô tả | `common.EXCLUDED_FROM_CONCLUSIONS`; E2 (vai trò "mô tả", không vào họ 1), dòng gộp E3 (H2), D_p của H8 (E9) |
  | 22 | H7a/H7b thêm một lần không có interval, qtc, axis, hr, contradiction | khóa `struct_rule_ceiling_types`; `e6.h7_sensitivity`, bảng `E6_H7_sensitivity` (có trong RESULTS.md) |
  | 23 | F1 của B trên câu ngân hàng cạnh fold 9 | `extractor_b/train.py`: `bank_sentence_f1`, dòng `bank_sentences` trong `extractor_b_fold9.csv` (chạy cùng `08_train_extractor_b.py`, chưa chạy) |
  | 24 | Loại bank = template tại vị trí lỗi: phần LLM là phép kiểm thứ hai | `e2.second_check_part`; `E2_detection` thêm `second_check`, `holds_template_and_second_check`, `trusted_template_and_second_check`; H1 ở `results.py` và hình F2 đọc phép kiểm này |
  | 25, 26 | Giữ tỷ lệ chiều lỗi; không so giai đoạn nhồi máu | RULES mục 14 |
  | 27 | E9: sai_muc = significant; sai_vung = significant với mã MI, minor với mã khác | `e9.label_severity`, `weighted_errors` |

  - Khác: `results.py` dùng `e6.ABLATION_NOTE` thay cho câu chép tay. RULES mục 9 (câu mở đầu) và mục 16 (câu mở đầu) không còn nói "chờ thầy".
  - Test: `tests/test_decisions_0612.py` (18 test mới); sửa `test_hypotheses.py` (thêm phần LLM vào ô H1, H2 dùng `point` khi muốn so ước lượng điểm), `test_integration_contracts.py` (F2 theo phép kiểm thứ hai; RULES không còn dòng chờ thầy), `test_errors_levels.py`, `test_experiments_a2.py` (≥ 450). `pytest`: 377 qua, 1 bỏ qua.
  - `04_freeze_rules.py` (không cờ): CHẶN chỉ còn thiếu `splits/eval5000.csv`, `dev_tuning.csv`, `e5_medgemma.csv`. CẢNH BÁO: 5 dòng "Giá trị tạm" (thêm dòng PR/HR) và 2 ngưỡng chưa có văn bản nguồn.
  - Còn phải làm: chạy lại pilot, `07_ecgerr.py eval-sets`, `11_run_metric.py --write-medgemma-subset`; ghi số cuối avb_grade / bbb_swap vào RULES mục 1 và quyết định 15; tải PDF hướng dẫn 2018 (nhịp chậm) và 2015 (nhịp nhanh trên thất); chạy `08_train_extractor_b.py` để có dòng `bank_sentences`.

## 04/12/2026

- **Đã làm**:
  - Tải đủ ba bộ dữ liệu vào `data/` trên ổ H: (không qua ổ C:) và kiểm SHA256 với tệp `SHA256SUMS.txt` của PhysioNet:
    - PTB-XL v1.0.3: 87.203 tệp khớp;
    - PTB-XL+ v1.0.1: 368.764 tệp khớp;
    - MIMIC-IV-ECG v1.0: 2 tệp CSV khớp. Chỉ giữ 2 dòng tổng kiểm cần dùng; tệp tổng kiểm đầy đủ nặng 176 MB.
  - Script tải mới:
    - `scripts/fetch_parallel.py`: tải song song theo khúc, tải tiếp được;
    - `scripts/unzip_resume.py`: giải nén tiếp được, kiểm SHA256 song song;
    - lý do: tải một luồng từ S3 chỉ được ~200 KB/s, và `unzip -n` trên Windows rất chậm vì chi phí tính theo từng tệp.
  - Kiểm lại độc lập bằng `scripts/verify_data.py` (bảng `outputs/tables/data_integrity.csv`):
    - tải `SHA256SUMS.txt` trực tiếp từ physionet.org; bản trên ổ giống hệt (PTB-XL, PTB-XL+);
    - băm lại mọi tệp: PTB-XL 87.203/87.203, PTB-XL+ 368.764/368.764, MIMIC 2/2 khớp; 0 sai, 0 thiếu, 0 tệp lạ.
  - `git init` và commit đầu (cục bộ, nhánh `main`, chưa có remote). Dữ liệu không vào git (`.gitignore`). `.gitattributes` giữ LF cho script `.sh` chạy trên máy GPU.
  - Chạy `01b_inspect_ptbxl_plus.py` và `02_data_checks.py`; số liệu ở `RULES.md` mục 15. Đặt `configs/ptbxl_plus_columns.yaml` thành `verified: true`.
  - Viết cầu nối SNOMED 12SL → SCP (`src/ecgmeta/data/snomed_bridge.py`, `RULES.md` mục 14, quyết định 17). Nối nó vào ngân hàng câu (làm bộ lọc) và vào nguồn (ii) của bộ B (làm nhãn): 990 mẫu trên fold 1–8. Thêm `tests/test_snomed_bridge.py`.
  - Kết quả `pytest`: 51 qua, 1 bỏ qua (chờ ví dụ mục 2.7 của đề cương).
- **Gặp**:
  - `labels/12sl_statements.csv` chỉ có mã. Câu chữ lấy từ cột FullText của `12slv23ToSNOMED.csv`.
  - Hai tệp ánh xạ có BOM, và `ptbxlToSNOMED.csv` có dòng lệch số cột nên pandas không đọc được. Đã chuyển sang đọc bằng module `csv`.
  - Ánh xạ SNOMED của PTB-XL+ thô. Nhiều mã SCP dùng chung khái niệm, và id1 có khi là khái niệm chung. Ghép theo id1 cho kết quả sai, vd PAC → SVARR, BIFB → 2AVB. Ghép theo đồng xuất hiện cũng sai, vd "Sinus bradycardia" → SR. Quy tắc cuối dùng thứ tự bộ phận trên cây SNOMED, đồng xuất hiện chỉ để loại (quyết định 17).
  - Bộ kiểm tra A không nhận ra hai cách viết rất phổ biến của 12SL: "Prolonged QT" (497 ECG fold 1–8) và "Nonspecific ST abnormality" (938 ECG). Đã thêm `prolonged QT` (LNGQT) và `nonspecific ST abnormality` / `non-specific ST abnormality` (NST_) vào cuối danh sách cụm của `configs/scp_lexicon.yaml`.
    - Phát hiện trên dữ liệu dev (fold 1–8), trước khi gắn tag, nên không phải sai lệch so với kế hoạch.
    - Template của LNGQT và NST_ có thể đổi cách diễn đạt, vì cụm được chọn theo băm modulo độ dài danh sách. Chưa có dữ liệu ECGErr thật nào được sinh, nên không có gì phải làm lại.
  - Kiểm tra 2 cho số khác đề cương: 41,7% Đức, 37,2% Anh, 21,1% khác. Nhóm "khác" gồm báo cáo tiếng Thụy Điển thật và tiếng Đức ngắn bị đoán nhầm.
- **Quyết định**:
  - Cả 6 trường số đo đạt ngưỡng 70% ở Kiểm tra 1, kể cả PR (72,6%). Giữ cả 6 cho E4. MIMIC tính được cả 5 trường.
  - Tệp ZIP gốc (`data/ptb-xl-1.0.3.zip` 1,8 GB, `data/ptb-xl-plus-1.0.1.zip` 0,7 GB) giữ lại tới khi thầy đồng ý xóa.
  - Đã chạy `scripts/03_make_splits.py` (seed 20261204):
    - tập gốc 1.852 ECG: dev 913 ECG / 859 bệnh nhân, held-out 939 ECG / 860 bệnh nhân;
    - E7 1.000 ECG, E9 100 ECG, cặp ghép bệnh nhân khác 1.000, MIMIC 500/500, E8 429 ECG (470 trước khi bỏ báo cáo bị cắt cụt, quyết định 18);
    - tập gốc ít hơn ~2.000 vì fold 9–10 chỉ có 252 ECG mang siêu lớp chính HYP (quy tắc `min(400, số có sẵn)`);
    - splits phải được commit cùng tag `rules-frozen`, và sau tag không chạy lại.
- **Chạy thử 500 bộ ba (mục 5.7, chỉ ECG dev)**: `python scripts/07_ecgerr.py pilot`
  - Đầu vào: 913 ECG dev, 13 cặp cấu trúc mỗi loại lỗi, đủ 13 loại.
  - Đầu ra: 495 bộ ba, gồm 165 template, 165 ngân hàng câu và 165 LLM chờ viết lại trên máy GPU (143 vai `main`, 22 vai `third_family`). Thêm 3.000 cặp L0 (5 trường × 300 × 2 cách hiện thực hóa).
  - Cột `error_split` còn là xếp tạm: chỉ omission, certainty, hr đã được đề cương xếp. Mọi chỉnh sửa dưới đây đều không phụ thuộc loại lỗi.
  - Chạy 3 lần. Cùng 165 cặp cấu trúc mỗi lần, chỉ đổi cách hiện thực hóa:

    | Lần | Thay đổi | Ngân hàng | Tỷ lệ giữ lại template / bank | Câu bank dùng / về template | Đầu ra |
    |---|---|---|---|---|---|
    | v0 | (ban đầu) | 618 câu / 58 mã | 100% cả 26 ô | 413 / 612 | `ecgerr/archive/pilot_v0_unfiltered_bank/` |
    | v1 | quyết định 19 (phần dư) | 71 câu / 35 mã | 100% cả 26 ô | 368 / 702 | bị ghi đè khi chạy v2 (trước khi có lưu bản cũ tự động). Tất định nên tái tạo được từ commit này với `render_exclude` bỏ trống |
    | v2 | quyết định 20 (NSR) | 70 câu / 35 mã | 100% cả 26 ô | 368 / 702 | `ecgerr/*_pilot.parquet`, bảng `outputs/tables/E1_retention_pilot_partial.csv` |

  - Template của v0 và v1 giống hệt nhau. v2 đổi cách chọn cụm của SR (quyết định 20): giữ lại 100% trước và sau khi sửa.
  - L0 giữ 100% ở cả 10 ô.
  - Chạy v2 thêm một lần nữa: 4 tệp đầu ra giống hệt (tất định), bản trước được lưu tự động ở `ecgerr/archive/20261204-122224/`.
  - Không có bộ ba nào suy biến (R = C⁺ hay C⁺ = C⁻). 164/165 bộ ba bank có ít nhất một câu thật trong C⁺.
- **Gặp (chạy thử)**:
  - Tỷ lệ 100% không chứng minh nhãn đúng: câu template và câu ngân hàng được dựng để bộ A đọc được. Đọc mẫu v0 thấy nhiều câu ngân hàng mang nội dung bộ A không thấy, làm sai nhãn bộ ba (vd "Patient may be at increased risk of developing complete heart block" làm 3AVB). Đã sửa bằng quyết định 19.
  - Template viết "NSR, heart rate 50 bpm" / "NSR, heart rate 116 bpm": 8/165 bộ ba template ở v0, trong đó 2 ở loại lỗi dev (interval, omission). Đã sửa bằng quyết định 20.
  - Ổ H: bị ngắt giữa lúc dựng lại ngân hàng câu. Bước đó hỏng ngay ở lần ghi đầu, nên không có tệp ghi dở. Sau khi cắm lại, `git fsck` sạch và mọi tệp trong `ecgerr/` đọc được.
- **Quyết định (chạy thử)**:
  - Quyết định 19 và 20 ở `RULES.md` mục 14.
  - Mọi tệp trong `ecgerr/` ghi qua `src/ecgmeta/ecgerr/outputs.py`, tự lưu bản cũ vào `ecgerr/archive/<thời điểm>/` (luật vàng 3).
  - `07_ecgerr.py pilot` / `report` in bảng tỷ lệ giữ lại tạm khi phần LLM chưa xong. Ô LLM ghi là "chờ GPU".
  - Chưa chạy `finalize` cho chạy thử, vì cần phần LLM từ máy GPU.
- **Phiên bản mô hình (mục 2.4)**:
  - Tra commit Hugging Face của 14 mô hình qua API công khai và điền vào `configs/models.yaml`. Còn GEM và ECG-R1-8B chờ xác định đúng ID (kiểm tra 3).
  - `Qwen/Qwen3-30B-A3B-Instruct-2507-AWQ` không tồn tại trên HF. Chọn bản 4-bit chính thức `Qwen/Qwen3-30B-A3B-GPTQ-Int4`, cùng thế hệ Qwen3 với 8B / 14B.
  - Sửa ID: `StanfordAIMI/GREEN-RadLlama2-7b` (chữ hoa / thường), `FacebookAI/xlm-roberta-large` (tên chuẩn).
  - Phát hiện: BERTScore, bộ B và GREEN nạp mô hình theo tên nên luôn lấy bản mới nhất, và revision điền vào bị bỏ qua. Đã sửa bằng `src/ecgmeta/hf_pin.py`: nạp từ snapshot của đúng commit, chỉ tải trọng số PyTorch (xlm-roberta-large 2,26 GB thay vì 11,24 GB). vLLM ghim thêm `--tokenizer-revision`.
  - Llama-3.1-8B-Instruct bị khóa duyệt TAY: phải xin quyền trên HF sớm bằng tài khoản của máy GPU. MedGemma tự duyệt sau khi đồng ý điều khoản.
- **Số trang AHA/ACCF/HRS 2009**: chưa điền được. Trang chính thức chặn công cụ tự động và văn bản không có bản truy cập mở.
  - Đã ghi khoảng trang cả bài vào `RULES.md` mục 4.
  - Phần III chỉ bàn dẫn truyền trong thất, nên PR > 200 ms và ngưỡng nhịp tim có thể không thuộc phần III; cần kiểm.
  - Nguồn đã kiểm cho QTc > 500 ms: Drew 2010 (Circulation 121:1047–1060). Văn bản này định nghĩa QTc kéo dài là 470 ms nam / 480 ms nữ (bách phân vị 99), khác 450/460 của phân tích phụ.
  - Cần tải 4 PDF bằng trình duyệt vào `refs/aha_ecg/`.
- **Còn phải làm trước khi gắn tag `rules-frozen`**:
  - Tải PDF AHA/ACCF/HRS phần I–IV vào `refs/aha_ecg/` (để trích câu và số trang).
  - Lọc tay 70 câu của `annotations/bank_review.csv` (cột `keep` = 1/0).
  - 🖥️ Phần LLM của chạy thử: `07b_rewrite.py --tag _pilot --role main` và `--role third_family`, rồi `07_ecgerr.py finalize --tag _pilot`.
    - Nếu ô LLM nào dưới 80%, sửa prompt trên dev và ghi trước / sau vào đây.
    - Để ý lý do loại `render_exclude`: LLM tự thêm "normal" vào "sinus rhythm".
  - Chép bảng 6.1 của đề cương vào `configs/taxonomy.yaml`.
  - Kiểm tra 3: điền bảng PULSE / GEM / ECG-R1 (đọc tài liệu).
  - Điền số trang AHA/ACCF/HRS 2009.
  - Điền revision của các mô hình.
  - Thay prompt rubric bằng bản gốc nếu tìm được.
  - Chép ví dụ mục 2.7 vào `tests/fixtures/de_cuong_2_7.json`.

## 03/12/2026

- **Đã làm**:
  - Thầy duyệt kế hoạch và các giá trị đề xuất.
  - Dựng repo:
    - code ECGErr (template, bộ kiểm tra A, cài 13 loại lỗi, L0/L1/L2, đối chứng, nhiều lỗi, ngân hàng câu, viết lại LLM, ECGErr-MIMIC, bộ E8);
    - đủ 17 metric, ECGJudge và 3 judge đơn;
    - thống kê E1–E9, hình F1–F6, các script 00–13 và hàng đợi GPU.
  - Kiểm thử vòng tròn bộ kiểm tra A (mọi mã × mức chắc chắn × phủ định × 12 style): 0/3.408 sai.
  - Bộ kiểm thử `pytest` (8 file, có một pipeline đầu-cuối trên dữ liệu tổng hợp) chạy không cần GPU hay PTB-XL.
- **Gặp**:
  - Từ "probable"/"possible" đứng sau một cụm làm cụm đứng trước bị đổi mức chắc chắn. Đã sửa: cue đứng sau chỉ nhận cụm nhiều từ ("cannot be excluded", "is likely"…).
  - Bộ khớp cụm từ (`ecgerr/lexicon.py`) mất ~10 ms mỗi báo cáo, chiếm >90% thời gian của bộ kiểm tra A. Đã viết lại regex: kiểm tra ranh giới từ một lần, rồi lọc theo ký tự đầu. Nhanh hơn ~60 lần. Kết quả giống hệt bản cũ trên 8.224 văn bản thử (mọi cụm × nhiều ngữ cảnh + ghép ngẫu nhiên). Ngữ nghĩa không đổi nên không phải sai lệch so với kế hoạch.
- **Quyết định**:
  - 16 quyết định thiết kế ghi ở `RULES.md` mục 14.
- **Còn phải làm trước khi gắn tag `rules-frozen` (04/12)**:
  - Chép bảng 6.1 của đề cương vào `configs/taxonomy.yaml`.
  - Tải dữ liệu bằng tay theo 3 link đã kiểm (PTB-XL, PTB-XL+ dạng ZIP; 2 tệp CSV MIMIC), giải nén vào `data/` theo `configs/paths.yaml`.
  - Điền tên cột PTB-XL+ (chạy `scripts/01b_inspect_ptbxl_plus.py`, giờ in cả hai tệp ánh xạ SNOMED).
  - Viết cầu nối SNOMED 12SL → SCP (kế hoạch dòng 172) khi đã biết tên cột. Nó dùng cho câu 12SL trong ngân hàng câu và cho nguồn (ii) của bộ trích B. Nhãn của B phải lấy từ ánh xạ này, không lấy từ bộ kiểm tra A.
  - Điền số trang AHA/ACCF/HRS 2009.
  - Điền revision của các mô hình.
  - Thay prompt rubric bằng bản gốc nếu tìm được.

## 06/12/2026 (khuya): chạy lại pilot ECGErr trên dev, sẵn sàng gắn tag

- `python scripts/07_ecgerr.py pilot` (chỉ ECG dev; lỗi bỏ sót theo quy tắc mới). Bản cũ được lưu vào `ecgerr/archive/`.
- Tỷ lệ giữ lại của bộ kiểm tra A: 100% ở mọi ô loại lỗi × cách hiện thực hóa (template, ngân hàng câu). 165 bộ ba LLM chờ viết lại trên GPU.
- Bỏ sót: 539 cặp, tất cả ở bậc chính (mã nhồi máu, thiếu máu, tổn thương); bậc phụ không cần dùng.
- Chiều lỗi (ghi vào RULES quyết định 1): negation 889 absent→present, 330 present→absent; certainty 1.280 xuống, 223 lên.
- Quyết định 36 (nhóm, 06/12): `eval5000`, `dev_tuning`, `e5_medgemma` rút sau tag. `04_freeze_rules.py` không còn mục chặn; còn 5 dòng "Giá trị tạm" và 2 ngưỡng chưa có văn bản nguồn (chỉ cảnh báo, đã duyệt giữ).
- Người dùng đồng ý; đã gắn tag `rules-frozen` tối 06/12/2026 tại commit c56d416, bằng `python scripts/04_freeze_rules.py --commit`. Sớm hơn ngày "dự kiến 07/12/2026" ghi ở RULES.md mục 16; ngày thật là 06/12/2026. RULES.md đã khóa nên không sửa dòng đó.
- Đăng ký OSF: gửi lúc 20:49:45 ngày 06/12/2026, mẫu Open-Ended Registration (OSF Registries), giấy phép CC-BY 4.0, kèm `rules_bundle_20261206.zip` và `RULES.md`. Mức hiểu biết về dữ liệu: "Authors' limited observation of the data could not influence their analysis decisions", phần tóm tắt nói rõ đã xem gì (dữ liệu đầu vào, pilot dev) và dữ liệu kết quả chưa tồn tại. Đã kiểm trang bản đăng ký: đủ Summary, mức hiểu biết về dữ liệu, 2 file (RULES.md, rules_bundle_20261206.zip), giấy phép CC-BY 4.0, embargo đến 31/01/2027. Ngày đăng ký: 06/12/2026 20:49. Link: https://osf.io/dmu3e (giữ kín đến 31/01/2027). DOI: chưa cấp (ô trống), ghi vào đây khi có.
- Từ giờ được chạy metric trên ECG held-out.

## 07/12/2026: pilot LLM viết lại, sửa prompt, tái cố định quy tắc

- Kaggle 2×T4: `rewrite_pilot` chạy xong (Llama-3.1-8B 290 bản, Mistral-7B 40 bản), khoảng 3 bản/giây.
- `07_ecgerr.py finalize --tag _pilot`: bộ kiểm tra A giữ 0–8% phần LLM mỗi ô; template và ngân hàng câu 100%. Lý do bị loại: số đo không đọc được 295 lần, chẩn đoán không nhận ra 379, LLM tự thêm chẩn đoán 205, đổi mức chắc chắn 92.
- Người dùng chọn sửa prompt trên dev (RULES mục 16, tag `rules-frozen-20261207`). Prompt mới có ví dụ; bộ kiểm tra A đọc ví dụ đúng (cùng nội dung với bản gốc).
- Code: mỗi bản viết lại mang `prompt_hash`; `merge_rewrites` bỏ bản của prompt khác.
- Sửa thêm trong ngày: `smoke` chỉ chạy trên A100 (judge chính bf16); file gói chuyển đổi đuôi thành `.tar.gz.bin` (Kaggle tự giải nén `.tar.gz`); preflight kiểm quyền tải mô hình bị khóa (`auth_check`).
- Repo đã lên GitHub (private): https://github.com/nminduo2k5/ECG-MetaEval.
- Tiếp: chạy lại `rewrite_pilot` với prompt mới; đạt ≥ 80% mỗi ô thì chạy `rewrite`.

## 07/12/2026 (tiếp): pilot với prompt v2, viết prompt v3

- `rewrite_pilot` với prompt v2 (tag `rules-frozen-20261207`): bộ kiểm tra A giữ 23–83% phần LLM mỗi ô (trước: 0–8%); 1/13 ô đạt 80%.
- Lý do bị loại giờ chủ yếu là lỗi thật của LLM: tự gắn từ chỉ mức chắc chắn ("Inferior MI is likely"; danh sách từ trong prompt v2 gợi ý điều này), tự thêm số đo, gán số sang trường khác; còn vài câu chưa đọc được ("Ventricular rate, 59 bpm", "ST segments not elevated").
- Prompt v3 (chưa có tag): bỏ danh sách từ chỉ mức chắc chắn, cấm thêm số đo và đổi trường, số đo không có dấu phẩy, thêm ví dụ thứ hai (có từ chỉ mức chắc chắn và phủ định). Bộ kiểm tra A đọc đúng cả hai ví dụ. Temperature giữ 0,7.
- Prompt cuối cùng sẽ được ghi ở RULES mục 16 kèm tag mới trước khi chạy bất kỳ metric nào trên held-out (guard chặn cho đến khi đó).
