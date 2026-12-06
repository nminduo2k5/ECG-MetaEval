# ECG-MetaEval: việc cần làm từ 03/12 đến 20/12/2026

Tài liệu này biến đề cương (bản 19/11/2026) thành danh sách việc làm theo ngày. Mỗi việc ghi rõ **làm gì**, **làm thế nào**, **xong khi nào thì coi là xong** (đầu ra). Đánh dấu `[x]` khi xong.

---

> **Ngày 03/12/2026: thầy đã đồng ý làm theo kế hoạch này**, gồm cả các giá trị đề xuất chưa có trong đề cương (dung sai trục ±15° và nhịp tim ±5 bpm; cách chọn ngưỡng FAR; ánh xạ L0/L1/L2 → mức nghiêm trọng; trọng số 3/2/1; định nghĩa ngân sách với temperature 0,7). Ghi nguyên các giá trị này vào `RULES.md` kèm dòng "đã duyệt ngày 03/12/2026".

## 0. Đọc trước (5 phút)

### 0.1. Phạm vi: làm đủ toàn bộ đề cương

Kế hoạch này làm **đủ 100% thiết kế** của đề cương, không cắt:

| Thực nghiệm | Quy mô |
|---|---|
| E1, E2, E3 | ~2.000 ECG gốc, ~30.000 bộ ba, ≥ 500 bộ ba mỗi loại lỗi, 3 cách hiện thực hóa |
| E4 | Đủ 5 trường số đo × L0/L1/L2 trên PTB-XL **và lặp lại trên ~1.000 bản ghi MIMIC-IV-ECG** |
| E5 | **4 backbone** × mọi rubric LLM-judge × 5.000 bộ ba; 3 lần chạy để đo độ ổn định; so mức nén |
| E6 | ECGJudge + 4 đối chứng + ablation trên 5.000 bộ ba held-out |
| E7 | 3 mô hình × **1.000 ECG** fold 10 × đủ các điều kiện (ECG thật, tín hiệu xóa về 0, ECG bệnh nhân khác, template cố định) |
| E8 | Đủ: cùng nội dung tiếng Đức và tiếng Anh |
| E9 | 100 ECG × 3 mô hình = 300 báo cáo, 20% gán nhãn đôi |
| Metric | Đủ ~15 metric + Struct-Rule + ECGJudge |

**Ràng buộc thật sự là lịch GPU, không phải phạm vi.** Đề cương ước tổng thời gian GPU 3–4 tuần chạy liên tục; từ nay đến 20/12 còn 17 ngày. Để làm đủ, GPU phải chạy **liên tục ngày đêm** theo hàng đợi ở mục 1, và:
- Nếu có **2 GPU trở lên**: chia hàng đợi làm hai luồng (luồng A: backbone chính cho rubric + ECGJudge; luồng B: mô hình sinh báo cáo, viết lại, các backbone E5). Lịch khi đó thoải mái.
- Nếu chỉ có **1 GPU**: vẫn theo được, nhưng hàng đợi ở mục 1 là đường găng; không được để GPU rảnh một đêm nào.

Mốc chạy thử 08/12 vẫn giữ (đề cương yêu cầu) để **đo tốc độ thật và xếp lại hàng đợi**, không phải để cắt.

### 0.2. Ký hiệu dùng trong tài liệu

- **R**: báo cáo tham chiếu. **C⁺**: ứng viên đúng, viết khác R. **C⁻**: C⁺ cộng đúng một lỗi.
- **D_p**: tỷ lệ bộ ba mà metric cho `score(C⁺,R) > score(C⁻,R)`; hòa tính 0,5.
- **FAR**: tỷ lệ cặp đối chứng cùng nghĩa bị tụt điểm quá ngưỡng.
- **Dev / Held-out**: nửa dữ liệu được phép dùng để chỉnh / nửa chỉ dùng để chấm cuối.
- 🖥️ = việc cần GPU. 👤 = việc cần người (sinh viên y, người gán nhãn thứ hai, thầy).

### 0.3. Ba quy tắc vàng (vi phạm là hỏng tính hợp lệ của bài)

1. **Không chạy bất kỳ metric nào trên ECG held-out trước khi commit file quy tắc.**
2. **Chỉ chỉnh prompt, luật, ngưỡng trên giao của ECG dev và loại lỗi dev.**
3. **Lưu mọi đầu ra thô** (điểm, lời giải thích, prompt, seed, phiên bản mô hình) ra file. Không bao giờ chỉ giữ con số cuối.

---

## 1. Lịch tổng

| Ngày | Việc chính | Đầu ra phải có cuối ngày |
|---|---|---|
| **T5 03/12** | Dựng máy, repo, tải PTB-XL, PTB-XL+, CSV của MIMIC-IV-ECG; gửi thư cho sinh viên y, người gán nhãn thứ hai, bác sĩ phân xử | Dữ liệu nằm trên ổ; repo có commit đầu |
| **T6 04/12** | 3 kiểm tra dữ liệu; chia dev/held-out (PTB-XL và MIMIC); **họp thầy**; **commit file quy tắc** | `RULES.md` + `splits/*.csv` đã commit và đẩy lên OSF |
| T7–CN 05–07/12 | Dựng ECGErr phần template + bộ kiểm tra A; ngân hàng câu thật; bản song ngữ Đức–Anh cho E8; 🖥️ chạy 3 mô hình sinh báo cáo cho E7/E9 | Chạy thử 500 bộ ba; báo cáo sinh cho E9 xong trước 07/12 |
| **T2 08/12** | **Mốc kiểm soát chạy thử**: đo tỷ lệ giữ lại và tốc độ thật, xếp lại hàng đợi GPU | Hàng đợi GPU cập nhật |
| T2–T4 08–10/12 | ECGErr đầy đủ + ECGErr-MIMIC; 🖥️ LLM viết lại; E1; metric chữ, nhúng, nhãn; Struct-Rule | `ecgerr/triples.parquet`, `ecgerr/mimic_triples.parquet`; điểm các metric không dùng LLM |
| T4–T7 10–13/12 | 🖥️ Mọi rubric LLM-judge trên backbone chính, toàn bộ ECGErr; 👤 sinh viên y kiểm tra E1 và gán nhãn E9 | Điểm judge backbone chính; nhãn E1 |
| T6–CN 12–14/12 | ECGJudge + 4 đối chứng: chỉnh trên dev (dùng chung server backbone chính) | Prompt ECGJudge **đóng băng** tối 14/12 |
| T2–T3 15–16/12 | 🖥️ ECGJudge + đối chứng + ablation trên held-out | Toàn bộ điểm E6 |
| T7–T4 13–17/12 | 🖥️ E5: 3 backbone còn lại × mọi rubric × 5.000 bộ ba; 3 lần chạy | Toàn bộ điểm E5 |
| T4 17/12 | Thống kê E2, E3, E4 (PTB-XL + MIMIC), E6, E7, E8, E9 | Bảng T4–T7 dạng số |
| T5 18/12 | Thống kê E5; hình F1–F6; mô hình hỗn hợp | Thư mục `figures/` |
| T6 19/12 | Tự kiểm tra toàn bộ (mục 13); viết bản tóm tắt kết quả | `RESULTS.md` |
| **T7 20/12** | Dự phòng; gửi thầy | Gói kết quả gửi thầy |

**Hàng đợi GPU.** Mỗi luồng chạy lần lượt, không giữ hai mô hình trên cùng một GPU. Có 1 GPU thì chạy theo đúng thứ tự cột "Thứ tự"; có 2 GPU thì luồng A và luồng B chạy song song.

| Thứ tự | Luồng | Chạy gì | Ghi chú |
|---|---|---|---|
| 1 | B | PULSE-7B, GEM, ECG-R1-8B: 1.000 ECG fold 10 × điều kiện ECG thật | **Chạy 100 ECG của E9 trước** để sinh viên y có việc từ 08/12 |
| 2 | B | Ba mô hình × 1.000 ECG × điều kiện tín hiệu xóa về 0 và ECG bệnh nhân khác (E7) | ~9.000 lần sinh tổng cộng |
| 3 | A | Huấn luyện bộ trích nhãn B và bản tái tạo F1-ECGBERT | 1–3 giờ |
| 4 | B | LLM viết lại (họ Llama) cho toàn ECGErr + tập con họ Mistral | ~1 ngày theo đề cương |
| 5 | A | BERTScore (biến thể y sinh + `xlm-roberta-large` cho E8) | Vài giờ |
| 6 | A | **Backbone chính**: mọi rubric (Report Score, GEM/ECG-R1, DeepECG-Tok, ECG-LLM, nhãn cho CE-F1) trên toàn ECGErr + ECGErr-MIMIC + E7 + E8 + E9 | Bật server một lần, gửi mọi rubric song song |
| 7 | A | GREEN, CRIMSON, RaTEScore | Mô hình riêng của từng metric |
| 8 | A | ECGJudge chỉnh trên dev (12–14/12), dùng lại server backbone chính | Ngắt quãng |
| 9 | A | ECGJudge + 4 đối chứng + 5 ablation trên 5.000 bộ ba held-out; ECGJudge trên E7, E9 | 1–2 ngày |
| 10 | B | E5: backbone ~14B (8-bit), ~30B (4-bit), MedGemma 27B (4-bit) × mọi rubric × 5.000 bộ ba; thêm 2 lần chạy lặp cho cả 4 backbone; so mức nén (cùng mô hình ở 2 mức nén) | Bắt đầu ngay khi luồng B rảnh (khoảng 10/12) |

Khi GPU rảnh, luôn có việc tiếp theo đã sẵn sàng để chạy. Đừng để GPU ngồi chơi qua đêm.

---

## 2. Ngày 03/12: dựng máy và repo

### 2.1. Phần cứng và phần mềm

- [ ] Kiểm tra GPU: `nvidia-smi` phải thấy GPU 24 GB và driver CUDA.
- [ ] Ổ cứng trống ≥ 250 GB (dữ liệu ~6 GB sau giải nén, trọng số mô hình phần lớn dung lượng, đầu ra judge vài GB).
- [ ] Tạo môi trường Python riêng (Python 3.11 hoặc 3.12 là an toàn nhất cho vLLM):

```bash
conda create -n ecgmeta python=3.11 -y
conda activate ecgmeta
pip install vllm                      # server LLM
pip install pandas numpy scipy scikit-learn statsmodels pyarrow pyyaml tqdm
pip install wfdb                      # đọc tín hiệu ECG
pip install sacrebleu==2.6.0 rouge-score==0.1.2 nltk pycocoevalcap bert-score
pip install transformers datasets accelerate krippendorff matplotlib openai
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"   # cho METEOR
```

- [ ] Ghi lại phiên bản mọi thư viện: `pip freeze > env/requirements-lock.txt`. Commit file này.

> Vì sao ghi đúng `sacrebleu 2.6.0` và `rouge-score 0.1.2`: đề cương mục 2.7 đã tính ví dụ bằng hai phiên bản này. Dùng cùng phiên bản để con số khớp.

### 2.2. Cấu trúc repo gợi ý

```
ecg-metaeval/
├── RULES.md                 # file quy tắc cố định trước (mục 4)
├── configs/
│   ├── thresholds.yaml      # ngưỡng chẩn đoán + dung sai đo (có nguồn)
│   ├── taxonomy.yaml        # 13 loại lỗi, mức nghiêm trọng, dev/held-out
│   ├── consistency.yaml     # bảng luật nhất quán
│   └── models.yaml          # tên + phiên bản + mức nén từng mô hình
├── data/                    # KHÔNG commit dữ liệu gốc (thêm vào .gitignore)
├── splits/                  # danh sách ecg_id dev / held-out (commit)
├── src/
│   ├── data/                # đọc PTB-XL, PTB-XL+
│   ├── ecgerr/              # cài lỗi, hiện thực hóa câu, bộ kiểm tra A
│   ├── metrics/             # mỗi metric một file, cùng giao diện score(cand, ref)
│   ├── judges/              # prompt + client vLLM + ECGJudge + đối chứng
│   └── stats/               # D_p, FAR, bootstrap, Holm, TOST...
├── prompts/                 # mọi prompt dạng file .txt (commit)
├── outputs/raw/             # đầu ra thô mọi metric (jsonl)
├── outputs/tables/ figures/
└── notebooks/               # chỉ để xem, không đặt logic quan trọng ở đây
```

- [ ] `git init`, tạo `.gitignore` có `data/`, `outputs/raw/`, `*.safetensors`.
- [ ] Tạo tài khoản OSF (osf.io) và một project riêng cho đề tài (để đánh dấu thời gian file quy tắc ngày 04/12).

### 2.3. Tải dữ liệu

Cả ba bộ dữ liệu đều **truy cập mở** trên PhysioNet (đã kiểm tra trang ngày 03/12/2026): không cần tài khoản có chứng chỉ, không cần ký thỏa thuận. Tổng dung lượng cần tải chỉ khoảng **2,7 GB**.

| Bộ | Giấy phép | Tải gì | Dung lượng |
|---|---|---|---|
| PTB-XL v1.0.3 | CC BY 4.0 | Toàn bộ (cần tín hiệu cho E7, E9) | ZIP 1,7 GB (giải nén 3,0 GB) |
| PTB-XL+ v1.0.1 | CC BY 4.0 | Toàn bộ | ZIP 0,7 GB (giải nén 2,0 GB) |
| MIMIC-IV-ECG v1.0 | ODbL v1.0 | **Chỉ 2 tệp CSV**, không tải dạng sóng | ~175 MB (cả bộ là 90 GB, không cần) |

```bash
mkdir -p data && cd data
# PTB-XL v1.0.3
wget -r -N -c -np https://physionet.org/files/ptb-xl/1.0.3/
# PTB-XL+ v1.0.1
wget -r -N -c -np https://physionet.org/files/ptb-xl-plus/1.0.1/
# MIMIC-IV-ECG v1.0: chỉ số đo máy + từ điển cột
mkdir -p mimic-iv-ecg && cd mimic-iv-ecg
wget -N https://physionet.org/files/mimic-iv-ecg/1.0/machine_measurements.csv
wget -N https://physionet.org/files/mimic-iv-ecg/1.0/machine_measurements_data_dictionary.csv
cd ..
# Kiểm tra toàn vẹn (mỗi bộ có SHA256SUMS.txt)
```

Nếu `wget -r` chậm, tải tệp ZIP từ nút "Download the ZIP file" trên trang PhysioNet của từng bộ.

**Các tệp bạn sẽ dùng và việc cần làm với từng tệp:**

PTB-XL (`data/physionet.org/files/ptb-xl/1.0.3/`):
- [ ] `ptbxl_database.csv`: mỗi dòng một ECG, khóa `ecg_id`. Cột cần: `patient_id`, `age`, `sex`, `scp_codes` (dict mã → likelihood, 0 khi không rõ), `report` (báo cáo gốc), `heart_axis` (trục dạng chữ, đối chiếu thêm cho lỗi trục), `strat_fold`, `validated_by_human`, `initial_autogenerated_report` (đánh dấu báo cáo do máy sinh; dùng để tách câu thật của người và của máy trong ngân hàng câu), `filename_hr`/`filename_lr` (đường dẫn tín hiệu cho E7, E9).
- [ ] `scp_statements.csv`: 71 mã SCP với loại diagnostic/form/rhythm, `diagnostic_class` (5 siêu lớp), `diagnostic_subclass`.
- [ ] `records500/` (500 Hz) và `records100/` (100 Hz): tín hiệu cho mô hình sinh báo cáo. Dùng tần số mà repo của từng mô hình yêu cầu.

PTB-XL+ (`data/physionet.org/files/ptb-xl-plus/1.0.1/`):
- [ ] `features/12sl_features.csv`, `features/unig_features.csv`, `features/ecgdeli_features.csv`: mỗi dòng một ECG, mỗi cột một đặc trưng.
- [ ] `features/feature_description.csv`: **đọc tệp này đầu tiên** để tìm đúng tên cột PR, QRS, QT, QTc, trục, nhịp tim của từng thuật toán (trang PhysioNet không liệt kê tên cột). Đề cương mới xác nhận một cột: `PQ_Int_Global` trong tệp ECGDeli. Lưu ý ECGDeli cho trung vị và khoảng tứ phân vị qua các nhịp.
- [ ] `labels/12sl_statements.csv`: phát biểu chẩn đoán 12SL cho từng ECG, nguồn của ngân hàng câu thật. **Mở xem tệp chứa câu chữ hay chỉ chứa mã.** Nếu chỉ có mã 12SL, cần lấy câu chữ tương ứng của mỗi mã (từ tệp mô tả đi kèm hoặc tài liệu 12SL) và ghi lại nguồn. Phát biểu chẩn đoán của Uni-G **không có** trong bộ này do hạn chế sử dụng, nên ngân hàng câu chỉ dựa trên 12SL và báo cáo gốc PTB-XL.
- [ ] `labels/mapping/ptbxlToSNOMED.csv`, `labels/mapping/12slv23ToSNOMED.csv`: dùng SNOMED làm cầu nối để ghép câu 12SL với mã SCP của PTB-XL.

MIMIC-IV-ECG (`data/mimic-iv-ecg/`):
- [ ] `machine_measurements.csv`: có `subject_id` (dùng để chia theo bệnh nhân), `study_id`, `rr_interval`, `qrs_onset`, `qrs_end`, và `report_0` đến `report_17` (câu báo cáo do máy sinh, dùng để dựng tham chiếu cho ECGErr-MIMIC).
- [ ] `machine_measurements_data_dictionary.csv`: **đọc để lấy tên cột còn lại** (mốc P, kết thúc T, các trục). Từ đó tính PR = khởi đầu QRS − khởi đầu P; QRS = kết thúc QRS − khởi đầu QRS; QT = kết thúc T − khởi đầu QRS; nhịp tim = 60.000 / RR (ms); QTc theo Bazett. Ghi công thức vào `RULES.md`.
- Ghi chú của bác sĩ tim mạch trong MIMIC-IV-ECG **chưa phát hành** (bản v1.0 đã gỡ phần chữ tự do; trang PhysioNet nói sẽ phát hành sau). Đúng như đề cương: không dùng.

### 2.4. Mô hình và tài nguyên khác cần tải

Ngoài dữ liệu, cần tải trọng số mô hình. Tất cả tải từ Hugging Face / GitHub về máy GPU; dự trù **≥ 250 GB** ổ trống.

| Nhóm | Tải gì | Dùng cho |
|---|---|---|
| Mô hình sinh báo cáo | PULSE-7B, GEM, ECG-R1-8B (cả mã nguồn để vẽ ảnh ECG đúng cách họ làm) | E7, E9 |
| Backbone judge | ~8B, ~14B (8-bit), ~30B (4-bit), MedGemma 27B (4-bit) | Mọi LLM-judge, E5, E6 |
| Mô hình viết lại | Một mô hình họ khác (ví dụ Llama) + một họ thứ ba (ví dụ Mistral) | ECGErr phần (c) |
| BERT | Một BERT y sinh (BERTScore + bộ trích B + F1-ECGBERT tái tạo), `xlm-roberta-large` | Metric nhúng, nhãn, E8 |
| Metric X-quang | Trọng số GREEN; mã RaTEScore; mã CRIMSON nếu đã công khai | Metric chuyển miền |
| F1-ECGBERT gốc | Trọng số từ tác giả ECG-LENS (nếu họ gửi) | Metric nhãn |

Tài liệu (không phải dữ liệu nhưng bắt buộc có trước 04/12):
- [ ] Văn bản AHA/ACCF/HRS 2009 phần III và IV: để chốt ngưỡng kèm số trang.
- [ ] Bảng dung sai IEC 60601-2-25 (hoặc bài trích lại arXiv 1805.05913) và Kligfield 2018: để chốt dung sai.
- [ ] Prompt/rubric gốc của PULSE (Report Score), GEM và ECG-R1, DeepECG-Tok, ECG-LLM: lấy từ appendix bài báo và repo.

### 2.5. Bộ dữ liệu đề cương nhắc tới nhưng **không** dùng

| Bộ | Lý do |
|---|---|
| SPH (25.770 ECG) | Đề cương ghi là tùy chọn, để thử kết luận trên ontology khác SCP. Không nằm trong 9 thực nghiệm. |
| Bộ 25.000 ECG của DeepECG-Tok | Chưa phát hành |
| Ghi chú bác sĩ của MIMIC-IV-ECG | Chưa phát hành |
| Harvard-Emory ECG Database | Cần thỏa thuận sử dụng dữ liệu; đề cương chỉ cân nhắc nếu còn thời gian |

### 2.6. Thư từ phải gửi ngay hôm nay 👤

- [ ] **Sinh viên y**: hẹn lịch làm 2 việc. (1) Kiểm tra 150–200 C⁻ và 100 C⁺ cho E1, khoảng 08–10/12. (2) Gán nhãn ~300 báo cáo thật cho E9, khoảng 10–14/12. Ước công: mỗi việc khoảng 1–2 ngày làm việc.
- [ ] **Người gán nhãn thứ hai**: gán độc lập 60 báo cáo (20%) của E9, khoảng 12–14/12.
- [ ] **Bác sĩ tim mạch** (qua thầy): phân xử bất đồng E9 khoảng 15/12, và nếu được thì xem 100–200 mẫu ECGErr (đề cương mục 10 nêu việc này giúp nhiều nếu nộp npj Digital Medicine).
- [ ] **Tác giả ECG-LENS**: nếu chưa gửi thư xin trọng số F1-ECGBERT thì gửi ngay. Không chờ: song song với việc chờ thư, bạn sẽ huấn luyện bản tái tạo (mục 6).

---

## 3. Ngày 04/12 (sáng): ba kiểm tra dữ liệu của tuần đầu

Đây là ba ô vuông trong mục 7.1 của đề cương. Làm trong một notebook, ghi kết quả vào `RULES.md`.

### Kiểm tra 1: PTB-XL+ có đủ số đo không

```python
import pandas as pd
db = pd.read_csv("data/.../ptbxl_database.csv", index_col="ecg_id")
f910 = db[db.strat_fold.isin([9, 10])]
# Đọc tệp đặc trưng 12SL và Uni-G, lấy các cột PR, QRS, QT/QTc, trục, nhịp tim
# Với từng trường: tỷ lệ ECG fold 9-10 có giá trị (không NaN)
# Với từng trường: tỷ lệ |12SL - UniG| <= dung sai (PR, QRS ±10 ms; QT ±25 ms; HR ±5 bpm)
```

- [ ] Ghi bảng: trường × (% có giá trị, % khớp trong dung sai).
- [ ] **Quyết định**: nếu một trường có < 70% ECG khớp, bỏ trường đó khỏi E4 hoặc chỉ dùng giá trị của một thuật toán và nêu trong hạn chế. Nếu gần như không có số đo dùng được, chuyển sang phương án dự phòng của đề cương (MIMIC-IV-ECG) và báo thầy ngay.

> Lưu ý: bộ lọc khớp áp **theo từng trường**, không theo cả bản ghi (đề cương mục 7.1). Một ECG vẫn dùng được cho lỗi QRS dù trục của nó không khớp.

### Kiểm tra 2: tỷ lệ ngôn ngữ của cột `report`

- [ ] Dùng một bộ nhận diện ngôn ngữ (ví dụ `pip install langdetect` hoặc `lingua-language-detector`) chạy trên cột `report` của toàn PTB-XL và của fold 9–10. Ghi tỷ lệ tiếng Đức / tiếng Anh / khác. Đề cương đang ghi "khoảng 71% Đức, 28% Anh, chưa đối chiếu".

### Kiểm tra 3: fold 10 có sạch với ba mô hình sinh báo cáo không

- [ ] Đọc README và bài báo của PULSE, GEM, ECG-R1. Tìm câu nói họ huấn luyện trên fold nào của PTB-XL. Ghi trích dẫn + số trang vào `RULES.md`.
- [ ] Nếu một mô hình đã thấy fold 10, ghi rõ trong hạn chế và cân nhắc thay mô hình (đề cương mục 10 gợi ý MedGemma).
- [ ] Đọc luôn **định dạng đầu vào** của từng mô hình: mô hình nào nhận ảnh ECG, mô hình nào nhận chuỗi tín hiệu. Nếu cần ảnh, bạn phải vẽ ảnh 12 chuyển đạo từ tín hiệu (`wfdb` + `matplotlib`, hoặc dùng script vẽ trong repo của chính mô hình đó, ưu tiên cách này để khớp phân phối huấn luyện).

---

## 4. Ngày 04/12 (chiều): chia dữ liệu và cố định quy tắc

### 4.1. Chọn tập gốc và chia dev / held-out

```python
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

SEED = 20261204
pool = f910[f910.<có đủ mã SCP và ít nhất một trường số đo khớp>]
# Siêu lớp chính của mỗi ECG: lấy mã chẩn đoán có likelihood cao nhất -> diagnostic_class
# Lấy mẫu phân tầng ~400 ECG mỗi siêu lớp NORM, MI, STTC, CD, HYP -> ~2.000 ECG
# Chia 50/50 theo patient_id, phân tầng theo siêu lớp:
sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
dev_idx, ho_idx = next(sgkf.split(pool, pool.superclass, groups=pool.patient_id))
```

- [ ] Kiểm tra: không có `patient_id` nào nằm ở cả hai nửa.
- [ ] Lưu `splits/dev.csv`, `splits/heldout.csv` (cột `ecg_id`, `patient_id`, `superclass`, `strat_fold`).
- [ ] Chọn ECG cho E7 và E9 từ **fold 10** (fold test chính thức, các mô hình có thể đã thấy các fold khác): 1.000 ECG cho E7 → `splits/e7.csv`; trong đó 100 ECG thuộc nửa **held-out** cho E9 → `splits/e9.csv`. Với điều kiện "ECG của bệnh nhân khác", ghép sẵn mỗi ECG với một ECG khác bệnh nhân (cố định seed) → `splits/e7_swap.csv`.
- [ ] **MIMIC-IV-ECG**: chọn ~1.000 bản ghi có đủ số đo máy hợp lệ, chia 50/50 dev / held-out theo `subject_id` (bệnh nhân) → `splits/mimic_dev.csv`, `splits/mimic_heldout.csv`.
- [ ] **E8**: chọn các ECG trong tập gốc có báo cáo gốc PTB-XL tiếng Đức, ghi danh sách → `splits/e8.csv`.

### 4.2. Viết `RULES.md`

File này phải có đủ các mục sau. Phần nào chưa chắc, ghi rõ "giá trị tạm, sẽ thay bằng X trước ngày Y" thì vẫn hơn là bỏ trống.

- [ ] **Phạm vi** (bảng ở mục 0.1): làm đủ đề cương.
- [ ] **Seed** chia dữ liệu và đường dẫn tới `splits/`.
- [ ] **Taxonomy 13 loại lỗi**, cột dev/held-out (dùng nguyên bảng mục 6.1 của đề cương, kể cả 3 loại mà đề cương đề xuất xếp: bỏ sót → dev, mức độ chắc chắn → held-out, sai nhịp tim → dev).
- [ ] **Ngưỡng chẩn đoán** (đề cương mục 3.5, phải đối chiếu lại với văn bản AHA/ACCF/HRS 2009 phần III và IV rồi ghi số trang):

  | Trường | Ngưỡng | Ghi chú |
  |---|---|---|
  | PR | 200 ms | Block AV độ 1 |
  | QRS | 120 ms | QRS rộng / block nhánh |
  | QTc | 450 ms (nam), 460 ms (nữ); **500 ms** dùng cho phân tích chính | 500 ms không phụ thuộc giới |
  | Trục | −30° và +90° | Lệch trái / lệch phải |
  | Nhịp tim | 60 và 100 bpm | Chậm / nhanh |

- [ ] **Dung sai đo** (L0): PR ±10 ms, QRS ±10 ms, QT/QTc ±25 ms (theo IEC 60601-2-25 trích lại; đề cương yêu cầu lấy số cuối từ văn bản chuẩn). **Nhịp tim và trục chưa có số trong đề cương**: đề xuất nhịp tim ±5 bpm (theo DeepECG-Tok) và trục ±15° (cần thầy chốt).
- [ ] **Mức nghiêm trọng cho lỗi số đo** (đề cương ghi "theo ba mức" nhưng chưa ánh xạ sang thang critical/significant/minor; E3 cần ánh xạ này). Đề xuất: L0 → không phải lỗi (báo cáo riêng); L1 → minor; L2 → significant; riêng QTc vượt 500 ms → critical.
- [ ] **Trọng số mức nghiêm trọng** dùng chung cho Struct-Rule và ECGJudge. Đề xuất: critical = 3, significant = 2, minor = 1. Điểm báo cáo = `1 − Σ trọng số lỗi / (Σ trọng số lỗi + K)` với K cố định (ví dụ K = 3), hoặc đơn giản `−Σ trọng số`. Chọn một, ghi lại, không đổi.
- [ ] **Cách chọn ngưỡng FAR trên dev** (đề cương chưa nêu cách cụ thể, phải chốt). Đề xuất:
  - Với mỗi metric, mức tụt của một cặp đối chứng = `score(C⁺,R) − score(biến thể cùng nghĩa,R)`.
  - Ngưỡng δ của metric đó = một nửa mức tụt trung vị mà metric gây ra trên các lỗi **significant** thuộc ECG dev. Nghĩa là: một thay đổi vô hại bị coi là báo động giả khi nó làm tụt điểm ít nhất bằng nửa một lỗi đáng kể điển hình.
  - Giữ nguyên δ cho held-out.
- [ ] **Các kiểm định** (sao nguyên mục 7.3 của đề cương): bootstrap 1.000 lần theo ECG, Holm theo 2 họ, TOST ±0,02 với CI 90%, quy tắc D_p ≥ 0,8 và FAR ≤ 0,1 (báo cáo thêm 0,7 và 0,9), H6 ≥ 0,05.
- [ ] **Định nghĩa ngân sách** của judge đơn cùng ngân sách: cùng số lần gọi mô hình như ECGJudge trên mỗi cặp (ví dụ 6 lần nếu ECGJudge có 6 agent LLM), cùng trần `max_tokens` mỗi lần; điểm = trung vị qua các lần gọi; nhiệt độ của các lần gọi lặp lại = 0,7 với seed khác nhau (temperature 0 sẽ cho 6 kết quả giống hệt nhau, vô nghĩa).
- [ ] **Danh sách metric cuối** và backbone (mục 6).

- [ ] **Commit** (`git commit -m "Freeze rules 2026-12-04"`), tạo tag `rules-frozen`, tải `RULES.md` + `splits/` + `configs/` lên OSF và bấm "Register" hoặc ít nhất lưu một phiên bản có dấu thời gian.

### 4.3. Họp thầy ngày 04/12 👤

Mang theo kết quả 3 kiểm tra và xin chốt (sao từ mục 10 của đề cương, cộng các điểm mới):

- [ ] Chuyển nguồn số đo chính sang PTB-XL+, MIMIC-IV-ECG làm kiểm chứng ngoài.
- [ ] Thiết kế L0/L1/L2 và các dung sai, **đặc biệt trục và nhịp tim**.
- [ ] Danh sách metric: giữ đủ ~15 metric (mục 6.1).
- [ ] Biên ±0,02 của H7a và định nghĩa ngân sách.
- [ ] Cách chọn ngưỡng FAR và ánh xạ L-mức → mức nghiêm trọng.
- [ ] Người gán nhãn thứ hai và bác sĩ phân xử cho E9.
- [ ] Lịch GPU làm đủ phạm vi trong 17 ngày (mục 1), có bao nhiêu GPU.

---

## 5. 05–10/12: xây ECGErr

### 5.1. Bước 1: chuẩn hóa đầu vào

Với mỗi ECG trong tập gốc, tạo một bản ghi có cấu trúc (lưu `ecgerr/structured.jsonl`):

```json
{"ecg_id": 129, "patient_id": 123, "split": "heldout", "age": 41, "sex": "M",
 "scp": [{"code": "SR", "likelihood": 0}, {"code": "NORM", "likelihood": 100}],
 "meas": {"HR": 63, "PR": 160, "QRS": 94, "QTc": 412, "AXIS": 45},
 "meas_valid": {"HR": true, "PR": true, "QRS": true, "QTc": true, "AXIS": false}}
```

- `scp` lấy từ cột `scp_codes` của PTB-XL (chuỗi dạng dict, đọc bằng `ast.literal_eval`).
- `meas` lấy trung bình 12SL và Uni-G khi hai bên khớp; `meas_valid=false` khi không khớp.
- Ánh xạ likelihood → từ chỉ mức chắc chắn (dùng cho lỗi "mức độ chắc chắn"): ví dụ 100 → khẳng định, 50–80 → "probable", 15–35 → "possible". Ghi bảng ánh xạ vào `configs/`.

### 5.2. Bước 2: cài lỗi ở mức cấu trúc

Mỗi loại lỗi là **một hàm** nhận bản ghi cấu trúc, trả về bản ghi đã sửa + mô tả lỗi (loại, vị trí, giá trị cũ, giá trị mới, mức nghiêm trọng). Sau đó áp bảng luật nhất quán.

| Loại lỗi | Điều kiện ECG gốc | Phép biến đổi |
|---|---|---|
| Thay nhịp | Có SR | SR → AFIB (và các cặp khác bạn chọn) |
| Sai block nhánh | Có CLBBB hoặc CRBBB | Đổi qua lại |
| Sai mức block AV | Có 1AVB | 1AVB → 3AVB (hoặc 2AVB) |
| Sai vùng nhồi máu | Có IMI, AMI, ASMI, ALMI... | Đổi sang vùng khác |
| Bỏ sót | Có mã MI | Xóa mã |
| Bịa | Không có LVH | Thêm LVH (hoặc mã khác hợp lệ) |
| Phủ định | Có phát biểu có thể phủ định (ví dụ ST chênh) | Đảo có/không |
| Mức độ chắc chắn | Mã có likelihood | Đổi nhóm likelihood |
| Sai QRS, PR | `meas_valid` | Cộng sai lệch theo L0/L1/L2 |
| Sai QTc | `meas_valid` | Cộng sai lệch theo L0/L1/L2 |
| Sai trục | `meas_valid` | Xoay trục theo L0/L1/L2 |
| Sai nhịp tim | `meas_valid` | Cộng sai lệch theo L0/L1/L2 |
| Mâu thuẫn nội tại | — | Đổi một trường, **cố ý không** chỉnh trường phụ thuộc |

**Bảng luật nhất quán** khởi đầu (bổ sung dần trong `configs/consistency.yaml`):

| Khi đổi sang | Phải chỉnh theo |
|---|---|
| AFIB | Bỏ PR, bỏ mô tả sóng P |
| CLBBB hoặc CRBBB | QRS ≥ 120 ms (nếu QRS gốc < 120, nâng lên một giá trị hợp lý) |
| 3AVB | Bỏ PR cố định |
| 1AVB | PR > 200 ms |
| QRS ≥ 120 (do lỗi số đo) | **Không** dùng cho E4: E4 chỉ chọn ECG mà báo cáo không có phát biểu phụ thuộc số bị đổi |
| Nhịp tim > 100 với SR | Đổi sang STACH? → **Không**: lỗi số đo chỉ đổi số. Chọn ECG có báo cáo không nhắc "tachycardia/bradycardia" |

**Cách sinh L0/L1/L2 có ghép cặp cùng độ lớn** (ví dụ cho QRS, ngưỡng T = 120 ms, dung sai tol = 10 ms):

```text
Với mỗi độ lệch Δ trong {15, 20, 25, 30, 40} (đều > tol):
  L2: chọn ECG có T − Δ ≤ QRS_gốc < T        → QRS_mới = QRS_gốc + Δ  (vượt ngưỡng)
  L1: chọn ECG có QRS_gốc + Δ < T            → QRS_mới = QRS_gốc + Δ  (không vượt)
  Ghép cặp L1–L2 có cùng Δ.
L0: chọn ECG có QRS_gốc + d < T, với |d| ≤ tol (ví dụ d ∈ {5, 8, 10})
```

Làm tương tự cho chiều giảm (vượt ngưỡng từ trên xuống) nếu đủ ECG. Với QTc ở phân tích chính dùng T = 500 ms.

### 5.3. Bước 3: hiện thực hóa thành câu (ba cách)

**(a) Template.** Một hàm `render(struct, style)` biến bản ghi cấu trúc thành báo cáo tiếng Anh. Với mỗi mã SCP, soạn 3–5 cách diễn đạt đồng nghĩa (đầy đủ, viết tắt, đổi trật tự). `style` chọn ngẫu nhiên theo seed.

- R = render(struct gốc, style A).
- C⁺ = render(struct gốc, style B) với B ≠ A.
- C⁻ = render(struct có lỗi, style B). **Cùng style B với C⁺** để C⁺ và C⁻ chỉ khác nhau ở lỗi.

Ví dụ:
```
R : Sinus rhythm at 72 bpm. PR interval 160 ms, QRS duration 96 ms, QTc 420 ms. No ST elevation.
C⁺: Normal sinus rhythm, heart rate 72 bpm. PR 160 ms, QRS 96 ms, QTc 420 ms. ST segments are not elevated.
C⁻: Normal sinus rhythm, heart rate 72 bpm. PR 160 ms, QRS 136 ms, QTc 420 ms. ST segments are not elevated.
```

**(b) Ngân hàng câu thật.** Với mỗi mã SCP, thu các câu thật:
- Từ phát biểu 12SL trong PTB-XL+ (đã có ánh xạ sang mã).
- Từ cột `report` của PTB-XL, **chỉ lấy câu tiếng Anh** và chỉ từ ECG **không thuộc** tập gốc (fold 1–8) để không rò đáp án.
- Gán câu ↔ mã: chỉ giữ câu mà bộ kiểm tra A tìm ra đúng một mã. Lọc tay nhanh 5–10 câu mỗi mã.
- Khi hiện thực hóa: lấy ngẫu nhiên một câu thật cho mỗi mã thay vì template.

**(c) LLM viết lại** 🖥️. Dùng một mô hình **khác họ** với mọi backbone judge (xem mục 6.2). Prompt gợi ý (lưu `prompts/rewrite.txt`):

```
Rewrite the following ECG report so that it reads like a different cardiologist wrote it.
Keep EXACTLY the same clinical content: same diagnoses, same locations, same certainty
words, same negations, same numbers and units. Do not add or remove any finding.
Output only the rewritten report.

Report: {text}
```

Viết lại C⁺ và C⁻ **riêng rẽ** (mỗi cái một lần gọi). Lấy thêm ~10% bộ ba viết lại bằng một họ thứ ba để kiểm tra hiệu ứng tự ưu tiên.

### 5.4. Bước 4: bộ kiểm tra A (bắt buộc, quyết định bộ ba nào được giữ)

Bộ A **không dùng học máy** và độc lập với bộ trích B:
- Từ điển SCP: mỗi mã có danh sách cụm từ/viết tắt (lấy từ template + ngân hàng câu, viết thường, regex có ranh giới từ).
- Regex số đo: `PR`, `QRS`, `QTc`, `axis`, `rate|HR|bpm`; nhận cả `ms` và `s` (đổi 0.096 s → 96 ms).
- Phủ định kiểu NegEx: các từ `no`, `without`, `not`, `absence of`, `negative for` trong cửa sổ 5 từ trước cụm.
- Mức chắc chắn: `possible`, `probable`, `consider`, `cannot rule out`, `likely`...

Luật giữ:
- [ ] **C⁻ giữ** nếu `A(C⁻) − A(C⁺)` = đúng phép biến đổi đã cài, không thêm thay đổi nào khác.
- [ ] **C⁺ giữ** nếu `A(C⁺) == A(R)` về mã, số đo, phủ định, mức chắc chắn.
- [ ] Ghi tỷ lệ giữ lại theo loại lỗi × cách hiện thực hóa → đây chính là bảng của **E1**.

### 5.5. Bước 5: đối chứng bảo toàn nghĩa (cho FAR)

Với mỗi C⁺, sinh thêm các biến thể và cũng phải qua bộ A:
- [ ] Viết tắt ↔ đầy đủ ("AFib with RVR" ↔ "atrial fibrillation with rapid ventricular response").
- [ ] Đổi thứ tự câu.
- [ ] Đổi đơn vị ("QRS 96 ms" ↔ "QRS duration of 0.096 s").
- [ ] Cặp L0 (lưu riêng, **không gộp** vào FAR ngôn ngữ).

### 5.6. Biến thể nhiều lỗi cho E3

- [ ] Từ một phần C⁻, cài thêm lỗi thứ hai và thứ ba (khác loại, không chồng vị trí) → bộ (C⁺, C⁻¹, C⁻², C⁻³) dùng đo vi phạm đơn điệu.

### 5.7. Chạy thử 500 bộ ba (05–07/12) và mốc kiểm soát 08/12

- [ ] Sinh 500 bộ ba trên **ECG dev**, đủ mọi loại lỗi.
- [ ] Đo tỷ lệ giữ lại. **Nếu < 80% ở loại lỗi nào: sửa template / luật nhất quán / prompt rồi mới mở rộng.**
- [ ] 🖥️ Chạy một rubric judge và ECGJudge trên 500 bộ ba, đo thời gian (giây/bộ ba, token/bộ ba). Nhân lên cho từng dòng của hàng đợi GPU ở mục 1 để biết tổng giờ GPU.
- [ ] Nếu tổng giờ không vừa đến 17/12: **tăng thông lượng trước** (tăng số yêu cầu đồng thời, bật prefix caching, rút ngắn prompt, thêm GPU hoặc thuê thêm GPU theo giờ). Đề cương cho phép giảm còn 1.000 ECG nếu chậm hơn 2 lần, nhưng chỉ dùng phương án này khi đã hết cách và thầy đồng ý.
- [ ] Ghi số đo tốc độ và quyết định vào `RULES.md` mục "Sai lệch so với kế hoạch" (nếu có).

### 5.8. Sinh đầy đủ (08–10/12)

- [ ] Mục tiêu ~30.000 bộ ba, mỗi loại lỗi ≥ 500 bộ ba sau lọc. Nếu một loại lỗi thiếu ECG đủ điều kiện (ví dụ ít ECG có 1AVB), sinh nhiều biến thể hơn trên mỗi ECG đó (đổi cách diễn đạt, đổi mã đích) và ghi lại số ECG gốc thật sự của loại đó.
- [ ] **ECGErr-MIMIC** (cho E4): cùng code cài lỗi số đo L0/L1/L2 áp lên ~1.000 bản ghi MIMIC đã chia. R dựng bằng template từ số đo máy + câu báo cáo máy của chính bản ghi. Lưu `ecgerr/mimic_triples.parquet`, **giữ tách riêng với dữ liệu PTB-XL** (hai giấy phép khác nhau).
- [ ] **Bộ E8**: với mỗi ECG trong `splits/e8.csv`, dựng cặp tham chiếu cùng nội dung: báo cáo gốc tiếng Đức và bản tiếng Anh tương ứng (template từ cùng mã SCP và số đo); ứng viên tiếng Anh giữ nguyên. Kiểm tra cùng nội dung bằng bộ A phía tiếng Anh và đọc tay một mẫu phía tiếng Đức.
- [ ] Lưu `ecgerr/triples.parquet`, mỗi hàng: `triple_id, ecg_id, patient_id, split, error_type, error_split(dev/heldout), severity, level(L0/L1/L2), delta, realization(template/bank/llm), R, Cpos, Cneg, n_errors, error_detail(json)`.
- [ ] Lưu `ecgerr/controls.parquet`: `triple_id, control_type, text`.

### 5.9. Kiểm tra thủ công E1 👤 (08–10/12)

- [ ] Rút 150–200 C⁻ phân tầng theo loại lỗi + 100 C⁺. Xuất ra một Google Sheet / Excel với các cột:
  `id | R | ứng viên | loại lỗi được khai báo | Lỗi đúng loại? (có/không) | Câu tự nhiên? (1–3) | Có mâu thuẫn nội tại không mong muốn? | (C⁺) Nội dung lâm sàng giữ nguyên? | Ghi chú`
- [ ] **Không** cho người kiểm tra biết đâu là C⁺, đâu là C⁻ (trộn và ẩn nhãn).
- [ ] Tính tỷ lệ "đúng" kèm khoảng Wilson 95%.

---

## 6. Các metric (08–12/12)

### 6.1. Danh sách và cách triển khai

Mọi metric cùng một giao diện: `score(candidate: str, reference: str) -> float`, **cao hơn = tốt hơn** (đảo dấu nếu metric gốc là "càng thấp càng tốt"). Mỗi metric ghi ra `outputs/raw/<metric>.jsonl` với `triple_id, which(Cpos/Cneg/control...), score, raw_output`.

| # | Metric | Họ | Cách làm |
|---|---|---|---|
| 1 | BLEU-4 | Chữ | `sacrebleu` sentence BLEU |
| 2 | ROUGE-L | Chữ | `rouge-score` |
| 3 | METEOR | Chữ | `nltk.translate.meteor_score` |
| 4 | CIDEr-D | Chữ | `pycocoevalcap`; IDF tính trên toàn tập tham chiếu |
| 5 | BERTScore | Nhúng | `bert-score` với một mô hình y sinh (ghi tên + layer); `xlm-roberta-large` cho tham chiếu tiếng Đức (E8) |
| 6 | SCP-label F1 | Nhãn | Bộ trích B (mục 6.3) → F1 giữa tập mã |
| 7 | F1-ECGBERT | Nhãn | Trọng số gốc nếu tác giả gửi; nếu không, bản tái tạo 4 bộ phân loại superclass/subclass/rhythm/form (mục 6.3) |
| 8 | CE-F1 kiểu ECG-Chat (tái tạo) | Nhãn | LLM mở gán nhãn Disease/Form/Rhythm cho cả hai báo cáo → F1 |
| 9 | Report Score (PULSE, ECG-Bench) | Judge ECG | Prompt gốc + backbone mở |
| 10 | Rubric Grounded ECG Understanding (GEM, ECG-R1) | Judge ECG | Chỉ tiêu chí áp được cho so sánh hai báo cáo; chốt danh sách khi đọc prompt gốc |
| 11 | Judge DeepECG-Tok (tái tạo) | Judge ECG | identified/(identified+missed+hallucinated), từ điển SCP thay ontology 847 thuật ngữ, trường số theo dung sai (HR ±5 bpm, PR và QT ±20 ms) |
| 12 | Rubric ECG-LLM | Judge ECG | Correctness/completeness/specificity thang 0–2 |
| 13 | GREEN | Chuyển từ X-quang | Mô hình GREEN công khai (kiểm tra trọng số trên HF) |
| 14 | CRIMSON | Chuyển từ X-quang | Mã/trọng số gốc nếu đã công khai; nếu chưa, tái tạo theo mô tả bài và gọi "bản tái tạo" |
| 15 | RaTEScore | Chuyển từ X-quang | Mã nguồn công khai của tác giả |
| 16 | Struct-Rule | Luật | Mục 7 |
| 17 | ECGJudge | Đa tác tử | Mục 8 |

Mọi metric chạy trên: toàn ECGErr (PTB-XL), các đối chứng, ECGErr-MIMIC (E4), bộ E7, bộ E8 và 300 báo cáo E9.

Với các metric "tái tạo" (#7, #8, #11), luôn gọi là **"bản tái tạo"** trong mọi bảng và hình.

### 6.2. Chọn mô hình 🖥️

Đề cương yêu cầu: 4 backbone judge (~8B full precision, ~14B 8-bit, ~30B 4-bit, MedGemma 27B 4-bit); mô hình viết lại **khác họ** với mọi judge; một họ thứ ba cho tập con tự ưu tiên. Một cách phân họ hợp lệ (bạn kiểm tra phiên bản mới nhất trên Hugging Face rồi ghi vào `configs/models.yaml`):

| Vai trò | Gợi ý họ | Ghi chú |
|---|---|---|
| Backbone chính (~8B) | Qwen | Dùng cho mọi rubric trên toàn ECGErr |
| ~14B (8-bit), ~30B (4-bit) | Qwen | Cho E5; thêm một cấu hình cùng mô hình ở mức nén khác để đo "ảnh hưởng mức nén" |
| Y khoa | MedGemma 27B (4-bit) | Họ Gemma → **không** dùng Gemma để viết lại |
| Viết lại chính | Llama | Khác Qwen và Gemma |
| Viết lại tập con (họ thứ ba) | Mistral | |

Khởi động server (ví dụ):

```bash
vllm serve <tên-mô-hình> --max-model-len 8192 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --seed 0 --port 8000
```

Gọi qua thư viện `openai` (trỏ `base_url="http://localhost:8000/v1"`), **temperature 0**, gửi nhiều yêu cầu đồng thời (32–64 luồng) để vLLM gộp batch. Mỗi lần gọi lưu nguyên văn prompt, đầu ra, số token.

> Mẹo tiết kiệm GPU: một backbone chạy **tất cả rubric** trong cùng một lần bật server. Đặt phần hướng dẫn dài của rubric ở **đầu** prompt, phần báo cáo ở **cuối**, để prefix caching dùng lại được.

### 6.3. Bộ trích nhãn B và bản tái tạo F1-ECGBERT 🖥️ (đêm 06→07/12)

- **Dữ liệu huấn luyện**: ECG fold 1–8 (không đụng fold 9–10). Văn bản đầu vào: (i) báo cáo gốc tiếng Anh của PTB-XL, (ii) phát biểu 12SL, (iii) báo cáo template và câu ngân hàng sinh từ cấu trúc của chính các ECG fold 1–8. Nhãn: tập mã SCP.
- **Mô hình**: một BERT y sinh nhỏ, fine-tune đa nhãn (sigmoid), 3–5 epoch. Chọn ngưỡng trên một phần fold 8 để riêng.
- **Bộ trích B** = mô hình đa nhãn trên toàn bộ 71 mã (và phải nhận ra phủ định: cách đơn giản là thêm nhãn "mã X bị phủ định" hoặc tiền xử lý câu phủ định; ghi rõ cách chọn).
- **F1-ECGBERT tái tạo** = 4 đầu phân loại riêng: superclass, subclass, rhythm, form (dùng cột tương ứng trong `scp_statements.csv`).
- [ ] Báo cáo F1 của B trên fold 9 tách riêng (không thuộc tập gốc nếu có thể) để biết bộ trích tốt đến đâu.

---

## 7. Struct-Rule (09–10/12)

Không dùng LLM. Quy trình cho mỗi cặp (ứng viên, tham chiếu):

1. Trích mã SCP bằng **bộ B**, số đo bằng regex.
2. So sánh:
   - Mã có trong tham chiếu mà không có trong ứng viên → **bỏ sót**.
   - Mã có trong ứng viên mà không có trong tham chiếu → **bịa**.
   - Cùng nhóm mã nhưng khác vị trí/mức (IMI vs AMI, 1AVB vs 3AVB) → **sai vùng / sai mức**.
   - Phủ định ngược nhau → **phủ định**; mức chắc chắn khác → **mức độ chắc chắn**.
   - Số đo: lệch ≤ dung sai → bỏ qua; > dung sai, không vượt ngưỡng → L1; vượt ngưỡng → L2.
   - Luật mâu thuẫn nội tại (ví dụ AFIB + có PR) kiểm tra trên riêng ứng viên.
3. Gán mức nghiêm trọng theo **đúng bảng trong RULES.md**, tổng hợp bằng **đúng công thức** mà ECGJudge dùng.
4. Xuất `score` + danh sách lỗi.

> Struct-Rule và SCP-label F1 dùng chung từ điển SCP với phần template, nên trên phần template chúng có lợi thế theo cấu tạo. Đọc kết quả của chúng ở phần này như **mức trần**; kết luận chính phải đứng được trên phần ngân hàng câu thật.

---

## 8. ECGJudge và 4 đối chứng (12–16/12)

### 8.1. Các agent (cùng một backbone chính, khác prompt, không tranh luận)

| Agent | Đầu vào | Đầu ra JSON |
|---|---|---|
| 1. Trích xuất | R và ứng viên | Danh sách phát hiện: mã SCP, vị trí, mức chắc chắn, phủ định, số đo |
| 2. Nhịp | Phần nhịp + nhịp tim của hai danh sách | Lỗi nhịp |
| 3. Số đo và trục | Số đo của hai bên | **LLM chỉ chuẩn hóa đơn vị và ghép trường; phần so sánh số và kiểm tra vượt ngưỡng do code Python làm** |
| 4. Dẫn truyền | Block nhánh, block AV | Lỗi + mức độ |
| 5. Thiếu máu, nhồi máu | Vùng, chuyển đạo, giai đoạn | Lỗi |
| 6. Nhất quán | Chỉ ứng viên | Mâu thuẫn nội tại |
| 7. Tổng hợp | Kết quả 2–6 | **Code tất định**: trọng số từ RULES.md → điểm + giải thích |

- [ ] Ép đầu ra JSON (vLLM hỗ trợ guided decoding / JSON schema). Nếu JSON hỏng: thử lại 1 lần, rồi ghi lỗi và tính như "không phát hiện lỗi" (ghi tỷ lệ này).
- [ ] Đếm số lần gọi và tổng token mỗi báo cáo → cần cho đối chứng cùng ngân sách và bảng chi phí T5.

### 8.2. Bốn đối chứng

| Đối chứng | Làm thế nào |
|---|---|
| Struct-Rule | Mục 7 |
| Judge đơn cùng thông tin | **Một prompt** ghép toàn bộ hướng dẫn của agent 1–6, trả cùng định dạng JSON lỗi; tổng hợp bằng cùng code của agent 7 |
| Judge đơn có công cụ | Như trên, nhưng được gọi hàm so sánh số tất định (tool calling, hoặc hai bước: LLM trích số → code so sánh → LLM kết luận) |
| Judge đơn cùng ngân sách | Như "cùng thông tin", gọi **N lần** (N = số lần gọi của ECGJudge), cùng trần token, temperature 0,7 với N seed khác nhau; điểm = **trung vị** |
| Ablation | ECGJudge bỏ lần lượt agent 2, 3, 4, 5, 6 (5 cấu hình) |

### 8.3. Quy trình chống vòng lặp

- [ ] **12–14/12**: chỉnh prompt chỉ trên bộ ba có **ECG dev và loại lỗi dev** (dùng ~1.000 bộ ba nhỏ để lặp nhanh).
- [ ] **Trước tag `judge-frozen`: kiểm độ chính xác cho H7a** (đề cương L482; RULES.md mục 9.3, "Quy tắc chạy thử"). Sau pilot ECGJudge và Struct-Rule trên `splits/dev_tuning.csv`, chạy `PYTHONPATH=src python scripts/12_analyze.py e6-precision` (bảng `E6_h7a_precision_dev`).
  - Code tính nửa độ rộng CI 90% của D_p(ECGJudge) − D_p(Struct-Rule) trên phần template của `dev_tuning`, rồi quy về số bộ ba template của `eval5000` (khoảng 1.667).
  - Nếu kết quả > 0,02: tăng `eval_set.n` trong `configs/experiments.yaml` lên giá trị ở cột `eval_n_needed`, tối đa gấp đôi phần template (trần thầy duyệt 06/12/2026, RULES.md mục 9.3).
  - Ghi kết quả vào LOG.md và RULES.md mục 9.3.
  - Bước này chạy sau tag `rules-frozen` (cần `dev_tuning.csv`, rút sau tag theo quyết định 36). `configs/` đã khóa và `eval5000.csv` không được ghi đè, nên nếu phải tăng: ghi một dòng RULES.md mục 16 kèm tag mới có ngày, đổi `eval_set.n`, rút lại `eval5000.csv` (và `e5_medgemma.csv`) rồi commit, trước stage held-out đầu tiên.
- [ ] **Tối 14/12**: commit prompt cuối, tag `judge-frozen`. Sau đó không sửa.
- [ ] **15–16/12**: chạy trên 5.000 bộ ba held-out (phân tầng theo loại lỗi × cách hiện thực hóa).

---

## 9. Từng thực nghiệm: làm gì, ra gì

### E1. Độ hợp lệ của ECGErr (lõi)
- **Đầu vào**: log bộ kiểm tra A; bảng kiểm tra thủ công.
- **Đầu ra**: bảng T2 (taxonomy + số bộ ba + tỷ lệ giữ lại theo loại lỗi × cách hiện thực hóa); tỷ lệ đúng của sinh viên y kèm Wilson 95%.

### E2. Phát hiện lỗi theo loại (lõi, RQ1, RQ3)
- **Làm**: với mỗi metric × loại lỗi × cách hiện thực hóa: D_p, tỷ lệ hòa, CI bootstrap theo ECG. FAR trên các đối chứng (ngưỡng δ từ dev).
- **Đầu ra**: heatmap F2 (loại lỗi × metric, đánh dấu ô có cận dưới CI ≤ 0,5); bảng T4.
- Supplementary: thêm phiên bản C⁺ = R để cho thấy thiết kế đó dễ giả tạo.

### E3. Độ nhạy với mức nghiêm trọng (lõi, RQ2)
- **Làm**: mức tụt điểm `score(C⁺,R) − score(C⁻,R)` vs mức nghiêm trọng → Kendall τb. Trên bộ 1/2/3 lỗi: tỷ lệ bộ mà điểm không giảm dần. Lặp lại với thứ tự mức nghiêm trọng thay thế.
- **Đầu ra**: hình F4; cột τb trong T4.

### E4. Lỗi số đo ba mức (khác biệt, RQ4)
- **Làm**: tỷ lệ phát hiện theo độ lệch cho từng trường; tách L0/L1/L2; **chênh lệch ngưỡng** = D_p(L2) − D_p(L1) trên các cặp cùng Δ; tỷ lệ phạt L0.
- **Lặp lại trên MIMIC-IV-ECG**: chạy đúng các phân tích trên với ECGErr-MIMIC; ngưỡng FAR và mọi lựa chọn chỉnh trên MIMIC dev, báo cáo trên MIMIC held-out. So hướng và độ lớn của "chênh lệch ngưỡng" giữa PTB-XL và MIMIC.
- **Mô hình hỗn hợp** cho E4: thêm độ lệch chuẩn hóa và biến vượt ngưỡng (mục 10).
- **Đầu ra**: hình F3 (hai bảng con PTB-XL và MIMIC).

### E5. Đặc tính LLM-judge (RQ5)
- **Tập**: 5.000 bộ ba phân tầng theo loại lỗi (cố định danh sách trước, lưu `splits/e5.csv`).
- **Làm**: 4 backbone (~8B, ~14B 8-bit, ~30B 4-bit, MedGemma 27B 4-bit) × **mọi rubric LLM-judge** (#8–#12 và phần LLM của #14 nếu tái tạo). Mỗi cấu hình chạy 3 lần (seed khác; nếu temperature 0 cho kết quả giống hệt thì ghi lại đó là kết quả về độ ổn định) → Krippendorff α. Đếm số giá trị điểm khác nhau mà mỗi judge dùng. So D_p và FAR giữa các mức nén. So backbone y khoa với backbone tổng quát cùng cỡ.
- **Đầu ra**: hình F5 (phần backbone), bảng phụ trong Supplementary.

### E6. ECGJudge so với đối chứng (lõi, RQ6, RQ7)
- **Làm**: D_p trên ECG held-out, tách loại lỗi dev/held-out, tách 3 cách hiện thực hóa. Paired bootstrap hiệu D_p ECGJudge − mỗi đối chứng; Holm theo họ thứ 2. TOST cho H7a trên phần template. Ablation. Chi phí: số lần gọi, token, giây mỗi báo cáo.
- **Đầu ra**: bảng T5; phần còn lại của F5.
- **Đọc kết quả trung thực**: nếu H6 chỉ đúng với đối chứng cùng thông tin mà không đúng với cùng ngân sách → lợi ích đến từ lượng tính toán, không từ chia vai. Nếu H7b không được ủng hộ → luật tất định là đủ.

### E7. Audit recitation (khác biệt, RQ9) — 1.000 ECG
- **Làm** 🖥️ (chạy sớm, từ 05/12): 3 mô hình × 1.000 ECG fold 10 × các điều kiện: ECG thật; tín hiệu bị xóa về 0; ECG của bệnh nhân khác (`splits/e7_swap.csv`); cộng thêm một template cố định "Sinus rhythm. Normal ECG." (không cần chạy mô hình).
- Mọi metric chấm từng báo cáo so với R. Win rate W = tỷ lệ ECG mà điểm báo cáo từ ECG thật > điểm điều kiện đối chứng (hòa = 0,5), CI bootstrap. Đếm số báo cáo khác nhau mỗi mô hình sinh ra.
- **Đầu ra**: bảng T6, hình F6.

### E8. Ngôn ngữ tham chiếu (RQ3)
- **Làm**: với bộ E8 (mục 5.8), mỗi metric chấm cùng một ứng viên tiếng Anh so với (a) tham chiếu tiếng Anh và (b) tham chiếu tiếng Đức cùng nội dung. Chênh lệch điểm (b) − (a), CI bootstrap theo ECG; tính D_p trên các bộ ba lỗi khi tham chiếu là tiếng Đức. BERTScore dùng `xlm-roberta-large` cho phía tiếng Đức. Báo cáo cặp Đức–Anh như một đối chứng cùng nghĩa trong FAR (đề cương mục 6.1).
- **Đầu ra**: bảng phụ; một dòng trong T4.

### E9. Kiểm chứng trên lỗi thật (lõi, RQ8, RQ5) 👤
- **Đầu vào**: 100 ECG × 3 mô hình = 300 báo cáo (từ đợt chạy E7, điều kiện ECG thật).
- **Gán nhãn** (sinh viên y, 10–14/12): với mỗi mã SCP gốc của ECG, đánh dấu: đúng / bỏ sót / sai vùng / sai mức độ; với mỗi phát hiện thừa trong báo cáo: bịa. Bảng mẫu:

  `report_id | mô hình (ẩn tên: A/B/C) | ecg_id | danh sách mã gốc | văn bản báo cáo | [mỗi mã gốc: đúng/bỏ sót/sai vùng/sai mức] | phát hiện bịa (liệt kê) | ghi chú`

- Sai lệch số đo chấm **tự động** theo 3 mức so với PTB-XL+.
- Người thứ hai gán độc lập 60 báo cáo → Cohen's κ. Bất đồng: bác sĩ phân xử nếu có, không thì hai người thảo luận và ghi lại.
- **Làm**: số lỗi thật có trọng số mỗi báo cáo (trọng số từ RULES.md). τ thật = Kendall giữa điểm metric và số lỗi (càng âm càng tốt). Xếp hạng metric theo −τ thật (âm hơn là tốt hơn) và theo D_p trên ECGErr, chỉ cho 17 metric cuối (không xếp ablation, judge đơn, bertscore_xlmr) → Kendall giữa hai thứ hạng (H8: ≥ 0,6). Thứ hạng 3 mô hình theo từng metric và backbone (H5: có cặp đổi thứ hạng không).
- **Đầu ra**: bảng T7.

---

## 10. Thống kê: đoạn code mẫu

```python
import numpy as np
from scipy.stats import kendalltau
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

def dp(s_pos, s_neg):
    s_pos, s_neg = np.asarray(s_pos), np.asarray(s_neg)
    win = (s_pos > s_neg).astype(float) + 0.5 * (s_pos == s_neg)
    return win.mean(), (s_pos == s_neg).mean()          # D_p, tỷ lệ hòa

def bootstrap_by_ecg(df, stat_fn, n=1000, seed=0):
    """df có cột ecg_id; lấy mẫu lại theo ECG, không theo bộ ba."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby("ecg_id")}
    ids = np.array(list(groups))
    stats = []
    for _ in range(n):
        pick = rng.choice(ids, size=len(ids), replace=True)
        stats.append(stat_fn(pd.concat([groups[i] for i in pick])))
    return np.percentile(stats, [2.5, 97.5]), np.array(stats)

# Paired bootstrap hiệu D_p (ECGJudge - đối chứng): dùng CÙNG mẫu ECG ở mỗi vòng cho cả hai.
# p-value một phía ~ tỷ lệ vòng có hiệu <= 0 (hoặc <= 0.05 nếu kiểm H6 với ngưỡng 0,05).
# Holm: multipletests(pvals, method="holm")
# TOST H7a: lấy CI 90% (percentile 5 và 95) của hiệu D_p; tương đương nếu nằm trọn trong [-0.02, 0.02].
# Kendall tau-b: kendalltau(drop, severity, variant="b")
# Wilson: proportion_confint(k, n, method="wilson")
# Cohen kappa: sklearn.metrics.cohen_kappa_score
# Krippendorff alpha: krippendorff.alpha(reliability_data=..., level_of_measurement="interval")
```

**Mô hình logistic hỗn hợp** (phân tích bền vững): biến phụ thuộc "phát hiện" (0/1, bỏ các bộ hòa hoặc mã hòa = 0,5 rồi dùng mô hình tỷ lệ), hiệu ứng cố định metric + loại lỗi + cách hiện thực hóa, hệ số chặn ngẫu nhiên theo ECG. Cách dễ và ổn định nhất là dùng R:

```r
library(lme4)
m <- glmer(detected ~ metric + error_type + realization + (1 | ecg_id),
           data = d, family = binomial)
# E4: thêm  + scale(delta) + crosses_threshold
```

Nếu chỉ dùng Python: `statsmodels` có `BinomialBayesMixedGLM`, nhưng ghi rõ là ước lượng Bayes xấp xỉ.

---

## 11. Quy tắc lưu trữ và ghi chép (làm suốt quá trình)

- [ ] Mỗi lần chạy mô hình ghi vào `outputs/runs.csv`: thời điểm, mô hình, phiên bản/commit HF, mức nén, phiên bản vLLM, `max_model_len`, batch/concurrency, seed, temperature, số yêu cầu, thời gian, commit Git của code.
- [ ] Đầu ra thô dạng `jsonl`, **không ghi đè**: chạy lại thì tạo file mới có hậu tố thời gian.
- [ ] Mỗi tối commit code + `RULES.md` (phần nhật ký sai lệch) + bảng số. Không commit dữ liệu gốc.
- [ ] Một file `LOG.md` ghi ngắn mỗi ngày: đã làm gì, gặp gì, quyết định gì. Đây sẽ là nguồn để viết phần Methods và phần "sai lệch so với kế hoạch".
- [ ] **Rà công trình cạnh tranh mỗi tuần, đến 15/01/2027** (đề cương mục 3.6 và mục 10: "rà soát hằng tuần"). Mỗi tuần xem bài mới của các nhóm ở bảng mục 3.6 đề cương trên arXiv và medRxiv, và xem dữ liệu DeepECG-Tok đã lên PhysioNet chưa. Ghi mỗi lượt vào `docs/search_log.md`: ngày, nguồn, từ khóa, bài tìm thấy, có phải đối thủ không. Có bài mới thì làm theo mục 12 (dòng cuối).
- [ ] **Đợt tìm tài liệu cuối, tuần 11/01/2027**, ngay trước preprint (đề cương mục 4): truy vấn đủ từng nguồn (arXiv, medRxiv, OpenReview, ACL Anthology, PubMed, MICCAI, PhysioNet). Ghi nguồn, từ khóa, ngày tìm và tiêu chí loại vào `docs/search_log.md`, đủ để đưa vào phụ lục.

---

## 12. Khi gặp sự cố

| Sự cố | Làm gì |
|---|---|
| PTB-XL+ thiếu số đo / 12SL và Uni-G lệch nhiều | Bỏ trường đó khỏi E4, hoặc chuyển phương án MIMIC-IV-ECG cho lỗi số đo; báo thầy |
| Tỷ lệ giữ lại < 80% ở một loại lỗi | Sửa template/luật/prompt trên dev, chạy lại thử; không mở rộng trước khi đạt |
| Judge chậm hơn 2 lần ước lượng | Tăng thông lượng (concurrency, prefix caching, prompt ngắn hơn), thêm GPU; chỉ khi hết cách và thầy đồng ý mới dùng phương án dự phòng của đề cương |
| Một mô hình sinh báo cáo không chạy trên 24 GB | Chạy 2 mô hình; hoặc thay bằng MedGemma đọc ảnh ECG |
| Không có trọng số F1-ECGBERT | Dùng bản tái tạo (mục 6.3), ghi "bản tái tạo" |
| Không tìm được prompt gốc của một rubric | Đọc appendix + repo; nếu vẫn không có, viết lại theo mô tả và ghi "bản tái tạo theo mô tả" |
| JSON hỏng nhiều (> 5%) ở ECGJudge | Bật guided decoding; rút ngắn prompt; tăng `max_tokens` (chỉnh trên dev, trước 14/12) |
| Struct-Rule ngang hoặc hơn ECGJudge | **Báo cáo trung thực**; phân tích loại lỗi nào cần LLM và loại nào không |
| ECGJudge không thắng judge đơn cùng ngân sách | **Báo cáo kết quả âm**; vẫn là kết quả có giá trị |
| Sinh viên y không kịp | Chia việc: E9 cho sinh viên y, kiểm tra thủ công E1 cho một sinh viên y thứ hai; giữ đủ cỡ mẫu |
| MIMIC-IV-ECG thiếu mốc P hoặc kết thúc T | Chỉ làm E4-MIMIC cho các trường tính được (QRS, nhịp tim, trục) và ghi lại |
| Có bài mới của nhóm đối thủ (mục 3.6 đề cương) | Báo thầy ngay; giữ nhịp làm, đẩy E1–E4 lên trước |

---

## 13. Tự kiểm tra trước khi gửi thầy (19/12)

- [ ] Mọi số trong bảng sinh ra từ code, chạy lại một lệnh là ra lại đúng số đó.
- [ ] Không có điểm nào trên held-out có dấu thời gian trước tag `rules-frozen`; không có thay đổi prompt ECGJudge sau tag `judge-frozen`.
- [ ] Mỗi D_p có CI và tỷ lệ hòa đi kèm.
- [ ] Kiểm tra nhanh tính hợp lý: BLEU/ROUGE gần 0,5 trên lỗi đổi bệnh (như H1 dự đoán) là bình thường; nếu metric nào D_p = 1,0 tuyệt đối trên mọi loại lỗi thì nghi rò rỉ (ví dụ C⁺ = R do lỗi code).
- [ ] Tái hiện đúng ví dụ ở mục 2.7 của đề cương (ROUGE-L 0,700 / 0,650 / 0,585; BLEU 40,8 / 36,5 / 32,1) bằng code metric của bạn. Đã kiểm: các số này ra đúng khi dùng `rouge_scorer.RougeScorer(['rougeL'])` mặc định (không stemmer, lấy `fmeasure`) và `sacrebleu.sentence_bleu(cand, [ref])` mặc định. Không khớp nghĩa là cấu hình metric khác đề cương.
- [ ] Các metric tái tạo đều có chữ "bản tái tạo" trong bảng.
- [ ] Không có cụm "cardiologist-validated" nếu không có bác sĩ thật tham gia; sinh viên y được ghi đúng là sinh viên y.
- [ ] `RULES.md` có đủ mục "Sai lệch so với kế hoạch".

### Gói gửi thầy ngày 20/12

1. `RESULTS.md`: tóm tắt kết quả từng giả thuyết H1–H9 (ủng hộ / không ủng hộ), kèm bảng T2–T7 và hình F1–F6.
2. Link repo (commit cuối) và link OSF của file quy tắc.
3. ECGErr-PTB và ECGErr-MIMIC đóng gói riêng (hai giấy phép).
4. Việc còn lại cho giai đoạn 21/12 → preprint 15/01/2027: rà soát tài liệu đợt cuối (tuần 11/01/2027) và viết bài.

---

## 14. Việc cần thầy quyết (tóm tắt để mang đi họp 04/12)

> Mục 1–7 dưới đây **đã được thầy duyệt ngày 03/12/2026** theo đúng đề xuất trong file. Trong buổi 04/12 chỉ còn: báo kết quả 3 kiểm tra dữ liệu, xác nhận người gán nhãn thứ hai và bác sĩ phân xử (mục 8), và thứ tự tạp chí (mục 9, có thể để sau).

1. Phạm vi làm đủ đề cương đến 20/12 và lịch GPU (mục 0.1, mục 1).
2. Nguồn số đo chính PTB-XL+, MIMIC-IV-ECG làm kiểm chứng ngoài.
3. Dung sai và ngưỡng, nhất là **trục** và **nhịp tim**.
4. Ánh xạ L0/L1/L2 → mức nghiêm trọng; trọng số critical/significant/minor.
5. Cách chọn ngưỡng FAR trên dev.
6. Danh sách ~15 metric cuối.
7. Biên ±0,02 cho H7a; định nghĩa ngân sách (số lần gọi, trần token, temperature các lần lặp).
8. Người gán nhãn thứ hai và bác sĩ phân xử E9.
9. Thứ tự ưu tiên tạp chí (có thể để sau E6, E9).
