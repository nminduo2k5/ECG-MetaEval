# RULES — ECG-MetaEval: quy tắc cố định trước

Các giá trị đề xuất trong kế hoạch (dung sai trục ±15° và nhịp tim ±5 bpm; cách chọn ngưỡng FAR; ánh xạ L0/L1/L2 → mức nghiêm trọng; trọng số 3/2/1; định nghĩa ngân sách với temperature 0,7) **đã duyệt ngày 03/12/2026**.

Cùng ngày 03/12/2026, thầy duyệt mục 1–7 của phần "Việc cần thầy quyết" (mục 14 của file kế hoạch `ECG-MetaEval_Viec_can_lam_den_20-12.md`), "theo đúng đề xuất trong file":
1. phạm vi làm đủ đề cương đến 20/12 và lịch GPU;
2. nguồn số đo chính PTB-XL+, MIMIC-IV-ECG làm kiểm chứng ngoài;
3. dung sai và ngưỡng, nhất là trục và nhịp tim;
4. ánh xạ L0/L1/L2 → mức nghiêm trọng; trọng số critical/significant/minor;
5. cách chọn ngưỡng FAR trên dev;
6. danh sách ~15 metric cuối;
7. biên ±0,02 cho H7a; định nghĩa ngân sách (số lần gọi, trần token, temperature các lần lặp).

Mục 8 (người gán nhãn thứ hai và bác sĩ phân xử E9) và mục 9 (thứ tự tạp chí) chưa có kết quả ghi lại; xem việc mở trong LOG.md. Các chỗ lệch sau ngày duyệt ghi ở mục 16 (ví dụ E5 rút gọn).

Ngày 06/12/2026 thầy duyệt toàn bộ các mục còn mở (danh sách ở mục 14). Mỗi chỗ đã chốt ghi "(thầy duyệt 06/12/2026)" ngay cạnh câu trả lời.

File này được commit và gắn tag `rules-frozen` **trước** khi bất kỳ metric nào chạy trên ECG held-out (quy tắc vàng 1), rồi tải lên OSF. Mọi giá trị số dưới đây lấy từ `configs/*.yaml`; code chỉ đọc giá trị từ các file đó. Sau khi gắn tag, mọi thay đổi chỉ được ghi vào mục **Sai lệch so với kế hoạch** ở cuối file, kèm ngày và lý do.

Mốc cố định quy tắc trong đề cương là 04/12/2026. Mốc này lùi sang ngày gắn tag, dự kiến 07/12/2026 (mục 16) (thầy duyệt 06/12/2026).

Chỗ nào còn ghi **giá trị tạm** là phần chưa có trong đề cương hoặc chưa tra được nguồn. Mỗi chỗ ghi rõ sẽ thay bằng gì và trước ngày nào.

---

## 1. Phạm vi

Làm đủ toàn bộ thiết kế của đề cương (bản 19/11/2026), không cắt phạm vi.

| Thực nghiệm | Quy mô |
|---|---|
| E1, E2, E3 | ~2.000 ECG gốc, ~30.000 bộ ba, ≥ 500 bộ ba mỗi loại lỗi, 3 cách hiện thực hóa (template, ngân hàng câu thật, LLM viết lại) |
| E4 | 5 trường số đo × L0/L1/L2 trên PTB-XL, lặp lại trên ~1.000 bản ghi MIMIC-IV-ECG |
| E5 | 4 backbone × mọi rubric LLM-judge × 5.000 bộ ba; 3 lần chạy; so mức nén. Theo bản rút gọn (mục 16) (thầy duyệt 06/12/2026): backbone chính 3 lần, backbone khác 1 lần, MedGemma 2.000 bộ ba |
| E6 | ECGJudge + 4 đối chứng + 5 ablation trên 5.000 bộ ba held-out |
| E7 | 3 mô hình × 1.000 ECG fold 10 × {ECG thật, tín hiệu xóa về 0, ECG bệnh nhân khác} + template cố định |
| E8 | Cùng nội dung, tham chiếu tiếng Đức và tiếng Anh |
| E9 | 100 ECG × 3 mô hình = 300 báo cáo; 20% gán nhãn đôi |
| Metric | 15 metric + Struct-Rule + ECGJudge (mục 11) |

> Số ≥ 500 bộ ba được kiểm theo từng ô loại lỗi × split × cách hiện thực hóa (nơi tính D_p), không theo tổng gộp (`build.cell_counts`; `07_ecgerr.py report` và `finalize` cảnh báo từng ô). avb_grade chỉ có 93 ECG đủ điều kiện (≈ 182 cặp cấu trúc, ≈ 85 trên ECG held-out), bbb_swap 268. **Đã chốt (thầy duyệt 06/12/2026):** chấp nhận mức tối thiểu thấp hơn cho hai loại này và báo CI rộng hơn; không mở fold 1–8, không gộp loại. Số cuối từng loại (đếm trên pool hiện tại): avb_grade ≈ 182 cặp, bbb_swap 268. Khi chạy `07_ecgerr.py finalize`, ghi số của bộ cuối vào đây và vào quyết định 15.

**Kế hoạch dự phòng khi thiếu giờ GPU** (TABLE 24 của đề cương), theo thứ tự:

1. Bỏ rubric ECG-LLM và RaTEScore.
2. Chạy E5 trên tập con nhỏ hơn.
3. Giảm tập gốc còn 1.000 ECG.

Điều kiện: chậm hơn 2 lần ước lượng. Mốc so là tốc độ ở TABLE 19, đối chiếu với tốc độ đo ở buổi đo 08/12 và pilot 20 ECG của bộ sinh báo cáo. Mỗi bước chỉ dùng khi đã hết cách tăng thông lượng và thầy đồng ý; dùng bước nào thì ghi vào mục 16. E5 rút gọn (mục 16) là dùng sớm bước 2 trước bước 1; thầy đã đồng ý (thầy duyệt 06/12/2026).

## 2. Seed và danh sách chia dữ liệu

| Việc | Seed |
|---|---|
| Chia dev / held-out, chọn E7/E9, MIMIC | 20261204 |
| Sinh lỗi ECGErr | 20261205 |
| Chọn style template | 20261206 |
| LLM viết lại | 20261207 |
| Chọn 5.000 bộ ba E5/E6 và 1.000 bộ ba chỉnh ECGJudge | 20261208 |
| Ghép ECG bệnh nhân khác (E7) | 20261209 |
| Mẫu kiểm tra thủ công E1 | 20261210 |
| Bảng gán nhãn E9 | 20261211 |
| Chọn câu trong ngân hàng câu | 20261212 |
| Tập con 2.000 bộ ba của MedGemma (E5 rút gọn) | 20261213 |
| Bootstrap | 20261204 |

Các file chia dữ liệu nằm trong `splits/`, do `scripts/03_make_splits.py` và `scripts/07_ecgerr.py eval-sets` sinh ra:

| File | Nội dung |
|---|---|
| `dev.csv`, `heldout.csv` | Tập gốc fold 9–10, ~400 ECG mỗi siêu lớp (NORM, MI, STTC, CD, HYP). ECG phải có mã SCP và ít nhất một trường số đo khớp. Chia 50/50 bằng `StratifiedGroupKFold` theo `patient_id`, phân tầng theo siêu lớp; không bệnh nhân nào nằm ở cả hai nửa (code có assert). Siêu lớp chính = `diagnostic_class` của mã chẩn đoán có likelihood cao nhất. Lấy `min(400, số ECG đủ điều kiện)` mỗi siêu lớp. Kết quả 04/12: 1.852 ECG (dev 913 / held-out 939). HYP chỉ có 252 ECG fold 9–10 mang siêu lớp chính HYP nên lấy cả 252; bốn siêu lớp kia đủ 400. |
| `e7.csv`, `e9.csv`, `e7_swap.csv` | 1.000 ECG fold 10; 100 ECG E9 thuộc nửa held-out (phân tầng siêu lớp); mỗi ECG E7 ghép cố định với một ECG E7 của bệnh nhân khác |
| `mimic_dev.csv`, `mimic_heldout.csv` | 1.000 bản ghi có QRS, nhịp tim hợp lệ và báo cáo máy, mỗi bệnh nhân một bản ghi, chia 50/50 theo `subject_id`. Code chỉ đòi QRS và nhịp tim hợp lệ (`make_mimic_splits` trong `src/ecgmeta/splits.py`), không đòi đủ 5 trường của E4. Số bản ghi có giá trị hợp lệ từng trường (`mimic.derive_measurements`; đếm ngày 06/12 trên bộ chia 04/12, chỉ đếm, không chấm metric): dev 500 bản ghi, HR / QRS / QT / QTc / trục 500, PR 428; held-out 500 bản ghi, HR / QRS / QT / QTc 500, trục 498, PR 431. Vì vậy E4-MIMIC của PR và trục có n nhỏ hơn. Số bản ghi đủ điều kiện sinh lỗi số đo còn ít hơn nữa, vì luật loại trừ ở mục 5.1. |
| `e8.csv` | ECG trong tập gốc có báo cáo gốc tiếng Đức (langdetect trên báo cáo đã làm sạch, xác suất ≥ 0,90), trừ báo cáo bị cắt cụt ở 255 ký tự (quyết định 18). Kết quả 04/12: 429 ECG (dev 216, held-out 213). |
| `eval5000.csv` | 5.000 bộ ba trên ECG held-out, phân tầng theo loại lỗi × cách hiện thực hóa; E5 và E6 dùng chung |
| `dev_tuning.csv` | ~1.000 bộ ba thuộc ECG dev ∩ loại lỗi dev, dùng để chỉnh ECGJudge |
| `e5_medgemma.csv` | 2.000 bộ ba rút từ `eval5000.csv` (phân tầng như eval5000, seed `e5_medgemma` = 20261213) cho MedGemma 27B ở E5 rút gọn. Sinh sau tag bằng `python scripts/11_run_metric.py --write-medgemma-subset` (quyết định 36), commit trước stage held-out đầu tiên; code từ chối file bị sửa tay |

## 3. Taxonomy 13 loại lỗi

Chép từ Bảng 13 của đề cương (mục 6.1, "Taxonomy lỗi"; file "Đề cương nghiên cứu ECG-MetaEval (2).docx", đọc ngày 06/12/2026). Năm cột đầu, cột mức nghiêm trọng và cột dev/held-out là nguyên văn đề cương. `configs/taxonomy.yaml` giữ đúng các giá trị này (`split_source`, `severity_source` = "đề cương 6.1, Bảng 13").

| Nhóm | Loại lỗi | Mã | Cách cài | Ví dụ | Mức nghiêm trọng | Tập | Thứ tự thay thế (E3), do code đề xuất |
|---|---|---|---|---|---|---|---|
| Nhịp | Thay nhịp | `rhythm_sub` | Đổi mã nhịp | SR → AFIB | critical | dev | significant |
| Dẫn truyền | Sai block nhánh | `bbb_swap` | Đổi mã | CLBBB ↔ CRBBB | significant | dev | significant |
| Dẫn truyền | Sai mức block nhĩ thất | `avb_grade` | Đổi mã | 1AVB → 3AVB | critical | held-out | critical |
| Thiếu máu, nhồi máu | Sai vùng | `mi_location` | Đổi mã vị trí | IMI ↔ AMI | significant | held-out | minor |
| Thiếu máu, nhồi máu | Bỏ sót | `omission` | Xóa mã | Bỏ IMI | critical | **dev** ¹ | significant |
| Chung | Bịa | `fabrication` | Thêm mã không có | Thêm LVH | significant | dev | critical |
| Chung | Phủ định | `negation` | Đảo khẳng định | "có" → "không có" ST chênh | critical | held-out | critical |
| Chung | Mức độ chắc chắn | `certainty` | Đổi likelihood | "chắc chắn" → "có thể" | minor | **held-out** ¹ | minor |
| Số đo | Sai khoảng QRS, PR | `interval` | Cộng sai lệch | QRS 96 → 136 ms | theo ba mức | dev | theo ba mức |
| Số đo | Sai QTc | `qtc` | Cộng sai lệch | QTc 420 → 510 ms | theo ba mức | held-out | theo ba mức |
| Số đo | Sai trục | `axis` | Xoay trục | +45° → −45° | theo ba mức | held-out | theo ba mức |
| Số đo | Sai nhịp tim | `hr` | Cộng sai lệch | 72 → 110 bpm | theo ba mức | **dev** ¹ | theo ba mức |
| Nhất quán | Mâu thuẫn nội tại | `contradiction` | Đổi một trường, cố ý không đổi trường phụ thuộc | AFIB kèm "PR 160 ms" | significant | held-out | minor |

Dev: 6 loại (`rhythm_sub`, `bbb_swap`, `omission`, `fabrication`, `interval`, `hr`). Held-out: 7 loại.

¹ Đề cương ghi ngay dưới bảng: "Draft chưa xếp ba loại (bỏ sót, mức độ chắc chắn, sai nhịp tim) vào dev hay held-out. Cách xếp ở cột cuối là đề xuất của bản này và cần chốt trước mốc cố định quy tắc." **Đã chốt như cột Tập: bỏ sót → dev, mức độ chắc chắn → held-out, sai nhịp tim → dev (thầy duyệt 06/12/2026).**

Ghi chú:

- "Theo ba mức" của lỗi số đo: mức nghiêm trọng theo L0/L1/L2 (Bảng 14 của đề cương), quy đổi ở mục 6.
- Cột thứ tự thay thế: đề cương mục 6.1 chỉ ghi "Một thứ tự mức nghiêm trọng thay thế được dùng làm phân tích độ nhạy", không nêu giá trị. Cột này là đề xuất của code (`severity_alt` trong `configs/taxonomy.yaml`, 5 loại đổi mức). **Giữ như đề xuất (thầy duyệt 06/12/2026).**
- Sửa ngày 06/12/2026, trước tag: bản code tạm trước đó xếp ngược 4 loại so với đề cương (`bbb_swap`, `fabrication` ở held-out; `avb_grade`, `negation` ở dev). Mức nghiêm trọng của cả 13 loại đã khớp đề cương từ trước. Chưa có bước chỉnh nào dùng cột này: chưa có `splits/dev_tuning.csv`, chưa chạy judge nào, và mọi chỉnh sửa ở đợt chạy thử không phụ thuộc loại lỗi (LOG.md 04/12). Đợt chạy thử được sinh lại để cột `error_split` khớp bảng trên (LOG.md 06/12).

Phép biến đổi của từng loại (cặp thay thế, mã được bịa, mã được phủ định, nhóm likelihood) nằm trong `configs/taxonomy.yaml`, mục `transforms`.

## 4. Ngưỡng chẩn đoán

Theo đề cương mục 3.5. Giá trị đã duyệt ngày 03/12/2026 và **giữ nguyên**.

Nguồn được đối chiếu ngày 06/12/2026 trên PDF của bốn văn bản chuẩn hóa. PDF nằm ở `refs/aha_ecg/`, thư mục không đưa vào git vì có bản quyền. Số trang là số in trên Circulation. Mỗi câu trích được hai agent đọc độc lập trên ảnh trang: một agent chép lại, một agent tìm cách bác bỏ. Ký hiệu <, ≥ và dấu trừ được đọc trên ảnh, không đọc từ văn bản trích tự động.

| Trường | Ngưỡng trong code | Nguồn | Nguyên văn |
|---|---|---|---|
| PR | > 200 ms (block AV độ 1) | **chưa có** (xem điểm 7) | — |
| QRS | ≥ 120 ms (thời gian QRS của block nhánh hoàn toàn) | phần III tr. e236 (Complete RBBB, tiêu chí 1) và tr. e237 (Complete LBBB, tiêu chí 1) | "QRS duration greater than or equal to 120 ms in adults" |
| QTc, phân tích chính | > 500 ms, không phụ thuộc giới | Drew 2010, mục "Definition of Prolonged QT Interval" | "For both males and females, a QTc >500 ms is considered highly abnormal." |
| QTc, phân tích phụ | ≥ 450 ms nam / ≥ 460 ms nữ | phần IV tr. e246, cột phải, đoạn *Recommendation* | "the adjusted QT of 460 ms or longer in women and 450 ms or longer in men be considered a prolonged QT interval" |
| Trục | < −30° hoặc > 90° | phần III tr. e236, bảng "Mean Frontal Plane Axis", dòng Adult | bình thường "−30° to 90°"; lệch trái "<−30°" |
| Nhịp tim | < 60 hoặc > 100 bpm | **chưa có** (xem điểm 7) | — |

Giới không ghi vào văn bản R, C⁺, C⁻; nó chỉ đi kèm dưới dạng metadata (cột `sex`, cờ `crosses_threshold_sex`). Lý do: thêm câu giới vào R sẽ đổi mọi văn bản và bộ kiểm tra A. Phân tích phụ QTc theo giới được tính ở E4 (bảng `E4_<dataset>_qtc_sex`, mục 9.5).

**Văn bản:**
- phần I: Kligfield 2007, AHA/ACC/HRS, Circulation 2007;115:1306–1324;
- phần II: Mason 2007, AHA/ACC/HRS, Circulation 2007;115:1325–1332;
- phần III: Surawicz 2009, AHA/ACCF/HRS, Circulation 2009;119:e235–e240 (JACC 2009;53:976–981), doi 10.1161/CIRCULATIONAHA.108.191095;
- phần IV: Rautaharju 2009, AHA/ACCF/HRS, Circulation 2009;119:e241–e250 (JACC 2009;53:982–991);
- Drew BJ và cs. *Prevention of Torsade de Pointes in Hospital Settings* (AHA/ACCF), Circulation 2010;121:1047–1060, doi 10.1161/CIRCULATIONAHA.109.192704.

Số trang JACC chưa kiểm được, vì chỉ có PDF bản Circulation.

### Chỗ văn bản khác code

Giá trị không đổi. Đã chốt (thầy duyệt 06/12/2026): điểm 1 đổi phép so sánh sang ≥; điểm 2–5 giữ giá trị và ghi nguồn, hạn chế như dưới đây; điểm 7 giữ 200 ms và 60/100 bpm là quy ước, ghi "giá trị tạm" (cảnh báo, không chặn) tới khi có PDF. Điểm 6, 8, 9 đã sửa trong code (quyết định 25).

1. **QTc phân tích phụ: văn bản dùng ≥; code nay cũng dùng ≥ (thầy duyệt 06/12/2026).**
   - Đoạn *Recommendation* ở tr. e246 viết "or longer" cho cả hai giới, tức ≥ 450 ms (nam) và ≥ 460 ms (nữ).
   - Đoạn thân bài cùng cột viết "women, 460 ms or longer; men, longer than 450 ms". Chính phần IV không thống nhất ở nam.
   - Hai cách chỉ khác ở đúng 450 ms (nam) và 460 ms (nữ). Chỉ cờ `crosses_threshold_sex` của phân tích phụ bị ảnh hưởng: 16/1.132 mục QTc của pilot sẽ đổi cờ nếu dùng ≥.
   - Chọn theo *Recommendation* (≥): `abnormal(..., variant="sex")` trong `src/ecgmeta/ecgerr/levels.py` so `v >= 450` (nam) / `v >= 460` (nữ).
2. **500 ms không phải tiêu chí của loạt văn bản chuẩn hóa.**
   - Trong bốn văn bản, số 500 chỉ xuất hiện một lần, ở tr. e246. Đó là mức báo cáo của FDA cho nghiên cứu thuốc: "longer than 350 ms, longer than 480 ms, and longer than 500 ms".
   - Câu này có hai lỗi in. Số 350 thấp hơn cả mốc QT ngắn 390 ms của chính văn bản. Chú thích 32 trỏ tới Kishida, trong khi tài liệu FDA E14 là số 33.
   - Giữ Drew 2010 làm nguồn và gọi 500 ms là "rất bất thường" như Drew, không gọi là định nghĩa QT kéo dài của AHA (thầy duyệt 06/12/2026).
   - Cùng mục đó, Drew định nghĩa QTc kéo dài theo bách phân vị 99: "Approximate 99th percentile QTc values for otherwise healthy postpubertal individuals are 470 ms for males and 480 ms for females". Mốc này khác 450/460 của phân tích phụ.
3. **QTc của dự án tính theo Bazett.**
   - Đoạn *Recommendation* ở cột trái tr. e246 khuyên dùng hàm hồi quy tuyến tính thay cho Bazett. Đoạn này cũng khuyên không hiệu chỉnh QT khi RR dao động nhiều (thường gặp ở rung nhĩ), hoặc khi không xác định chắc được điểm kết thúc sóng T.
   - Cột phải cùng trang nói mốc 450/460 lấy từ hiệu chỉnh tuyến tính hoặc hàm mũ, và "QT adjusted by Bazett's formula may produce false QT prolongations".
   - Dự án dùng `QT_IntBazett_Global` (PTB-XL+) và Bazett cho MIMIC (mục 12). Ghi đây là hạn chế; không đổi (thầy duyệt 06/12/2026).
4. **120 ms là tiêu chí thời gian QRS của block nhánh hoàn toàn, không phải mốc QRS bất thường chung.**
   - Phần III tr. e236 khuyến nghị coi QRS > 110 ms ở người trên 16 tuổi là bất thường, và ghi rõ là tạm thời ("for the present").
   - Tr. e237 định nghĩa ba loại ở người lớn:
     - rối loạn dẫn truyền trong thất không đặc hiệu: > 110 ms;
     - block nhánh phải không hoàn toàn: 110–120 ms;
     - block nhánh trái không hoàn toàn: 110–119 ms.
   - Code dùng 120 ms để tách L1 với L2. Vì vậy 105 → 118 ms là L1, dù vượt mốc 110 của phần III.
   - Bài báo viết "120 ms = tiêu chí thời gian QRS của block nhánh hoàn toàn (phần III)". Giữ 120 ms (thầy duyệt 06/12/2026).
   - Đúng 120 ms: phần III xếp vào block nhánh hoàn toàn (≥) và ngoài block phân nhánh (< 120), nên code đọc đúng. Không trích tiêu chí WPW ("greater than 120 ms", e237) cho ngưỡng này.
5. **Trục: văn bản không thống nhất ở đúng −30° và 90°.**
   - Bảng ở tr. e236 ghi lệch trái "<−30°", khớp code. Bảng không in "> 90°" cho người lớn: mốc > 90° suy ra từ khoảng bình thường "−30° to 90°".
   - Đoạn văn cùng trang viết "Left-axis deviation is −30° and beyond" và lệch phải vừa "from 90° to 120°", tức tính cả hai đầu mút.
   - Trích bảng, không trích đoạn văn: < −30° hoặc > 90°, không tính đầu mút (thầy duyệt 06/12/2026).
   - Trong dữ liệu: dev/held-out có 14 ECG trục đúng −30° và 2 ECG đúng 90°. Nếu tính cả đầu mút, 23/1.200 mục AXIS của pilot sẽ đổi trạng thái vượt ngưỡng (4 L0, 15 L1, 4 L2; đều là dev).
6. **Các mốc trên chỉ dành cho người lớn** (đã sửa, quyết định 25).
   - Phần III cho trẻ em giá trị khác và đặt ranh giới ở 16 tuổi: "subjects older than 16 years of age" (e236), "children up to 16 years of age" (e237). Phần IV cho 450/460 ở "adult men and women".
   - Code cũ không xét tuổi. PTB-XL có 92/21.799 ECG của người ≤ 16 tuổi; dev/held-out có 3: 13666 và 15001 (dev), 10822 (held-out).
   - Ví dụ: 15001 (16 tuổi) đổi trục 78° → 108° bị gắn nhãn L2, nhưng 108° vẫn bình thường ở tuổi 8–16 (bình thường 0° đến 120°).
7. **PR và nhịp tim chưa có nguồn.**
   - Phần I–IV không cho số PR của block AV độ 1, cũng không định nghĩa nhịp chậm < 60 hay nhịp nhanh > 100 bpm.
     - Phần II tr. 1326: "This listing does not specify diagnostic criteria for any of the statements". Tr. 1328 chỉ có tên mã: 21 Sinus tachycardia, 22 Sinus bradycardia, 82 Prolonged PR interval.
     - Phần I tr. 1311 nói tiêu chí block AV độ 1 cần định nghĩa lại khi đo toàn cục.
     - Phần III, nguồn cũ của nhịp tim, không có giá trị bpm nào.
   - Câu gần nhất: phần II tr. 1330, bảng 4, mã 401: "HR change >20 bpm and <50 or >100 bpm". Đây là tiêu chí so sánh hai ECG nối tiếp. Nó khớp > 100, nhưng mốc dưới là 50.
   - Nhãn SCP STACH/SBRAD của PTB-XL theo quy ước 100/60.
   - Văn bản có thể dùng (chưa kiểm; cần tải PDF vào `refs/aha_ecg/`):
     - hướng dẫn nhịp chậm ACC/AHA/HRS 2018 (Kusumoto, Circulation 2019;140:e382–e482, doi 10.1161/CIR.0000000000000628), cho block AV độ 1 và nhịp chậm xoang;
     - hướng dẫn nhịp nhanh trên thất ACC/AHA/HRS 2015 (Page, Circulation 2016;133:e506–e574), cho nhịp nhanh xoang.
   - Theo trí nhớ, chưa kiểm: hướng dẫn 2018 định nghĩa nhịp chậm xoang là < 50 bpm. Nếu đúng, mốc 60 bpm phải ghi là quy ước lâm sàng, hoặc cần nguồn khác.
   - `04_freeze_rules.py` cảnh báo khi `thresholds.yaml` còn "CHƯA CÓ NGUỒN".

> **Giá trị tạm:** PR 200 ms và nhịp tim 60/100 bpm là quy ước lâm sàng, giữ nguyên (thầy duyệt 06/12/2026). Cần tải PDF hướng dẫn nhịp chậm 2018 và nhịp nhanh trên thất 2015 vào `refs/aha_ecg/`, rồi ghi nguồn hoặc ghi rõ "quy ước". Đây là cảnh báo, không chặn tag.
8. **Không rõ giới** (đã sửa, quyết định 25). Code cũ áp mốc nam (450 ms) cho bản ghi không rõ giới; phần IV không có căn cứ cho việc này. Nay cờ `crosses_threshold_sex` để trống (None) khi không rõ giới. PTB-XL luôn có giới; bản ghi MIMIC không mang giới.
9. **Block phân nhánh** (đã sửa, quyết định 25). Tiêu chí 4 của LAFB và LPFB là "QRS duration less than 120 ms" (e237). Code cũ cho phép nâng QRS lên ≥ 120 trên ECG có LAFB/LPFB, tức tạo C⁻ mâu thuẫn với phát biểu trong báo cáo. Kho cặp của pilot cũ có 63 lỗi như vậy (29 ở mức L2); 3 bộ ba L2 đã lọt vào pilot.

## 5. Dung sai đo (L0)

| Trường | Dung sai | Nguồn |
|---|---|---|
| PR | ±10 ms | IEC 60601-2-25 (trích lại arXiv 1805.05913) |
| QRS | ±10 ms | IEC 60601-2-25 |
| QT | ±25 ms | IEC 60601-2-25 (trích lại, chưa có văn bản gốc) |
| QTc | ±25 ms | Suy ra từ dung sai QT: QTc tính từ QT và RR; nguồn trích lại chỉ nêu dung sai cho QT |
| Nhịp tim | ±5 bpm | Đề xuất theo DeepECG-Tok; đã duyệt ngày 03/12/2026 |
| Trục | ±15° | Đề xuất; đã duyệt ngày 03/12/2026 |

> **Giá trị tạm:** đề cương yêu cầu lấy số cuối từ văn bản chuẩn IEC 60601-2-25 và Kligfield 2018. Nếu văn bản cho số khác, thay trước khi gắn tag và ghi lại.

> **Giá trị tạm:** dung sai QTc ±25 ms là suy ra từ dung sai QT, không phải số đọc thẳng từ IEC 60601-2-25. Khi có văn bản IEC và Kligfield 2018 (lưu trích dẫn kèm số trang vào `refs/`), thay bằng số của văn bản hoặc ghi rõ là suy ra. `scripts/04_freeze_rules.py` liệt kê mọi dòng "Giá trị tạm:" trong mục CẢNH BÁO.

Khi kiểm tra 12SL và Uni-G có khớp nhau không (Kiểm tra 1), dùng cùng các dung sai này.

### 5.1. Sinh lỗi số đo L0/L1/L2 có ghép cặp cùng độ lớn

Với mỗi trường, mỗi độ lệch Δ và mỗi hướng:

- **L2**: chọn ECG có giá trị gốc nằm trong khoảng [T − Δ, T), rồi cộng Δ để giá trị mới vượt ngưỡng T.
- **L1**: chọn ECG có giá trị gốc + Δ < T, rồi cộng Δ (không vượt ngưỡng).
- Ghép mỗi cặp L1 với một cặp L2 có cùng Δ (`pair_id`).
- **L0**: độ lệch d với |d| ≤ dung sai và không đổi phía so với ngưỡng (Bảng 14; đổi phía thì là L2, quyết định 28). Lưu riêng, không gộp vào FAR ngôn ngữ.
- Chiều giảm làm tương tự với ngưỡng dưới.

| Trường | Δ (L1/L2) | d (L0) | Hướng | Ngưỡng dùng |
|---|---|---|---|---|
| PR | 15, 20, 25, 30, 40 ms | 5, 8, 10 | lên | 200 |
| QRS | 15, 20, 25, 30, 40 ms | 5, 8, 10 | lên | 120 |
| QTc | 30, 40, 50, 60, 80 ms | 10, 15, 20, 25 | lên | 500 |
| Trục | 20, 30, 40, 50, 60° | 5, 10, 15 | lên và xuống | +90 / −30 |
| Nhịp tim | 8, 10, 15, 20, 25 bpm | 2, 3, 5 | lên và xuống | 100 / 60 |

Lỗi số đo chỉ đổi con số. Chỉ chọn ECG mà báo cáo **không** có phát biểu phụ thuộc vào trường bị đổi. Ví dụ:
- không đổi PR khi báo cáo có 1AVB, AFIB hay WPW;
- không đổi nhịp tim khi có STACH hay SBRAD;
- không đổi QRS khi có LAFB hay LPFB, vì tiêu chí 4 của hai block này là QRS < 120 ms (quyết định 25);
- không đổi số nào trên ECG có NORM, vì câu "Normal ECG" phụ thuộc mọi số đo (quyết định 28).

Danh sách đầy đủ ở `configs/consistency.yaml`, mục `measurement_exclude_codes`. Với MIMIC, dùng từ khóa trong báo cáo máy thay cho mã SCP. Không sinh lỗi số đo trên ECG của người ≤ 16 tuổi, vì các ngưỡng ở mục 4 là của người lớn (`measurement_min_age_exclusive`, quyết định 25).

## 6. Mức nghiêm trọng cho lỗi số đo

Đã duyệt ngày 03/12/2026.

| Mức | Mức nghiêm trọng |
|---|---|
| L0 | Không phải lỗi (báo cáo riêng) |
| L1 | minor |
| L2 | significant |
| L2 của QTc vượt 500 ms | critical |

Mức nghiêm trọng của lỗi chẩn đoán lấy theo loại lỗi (mục 3). Phân tích bền vững của E3 dùng cột "Thứ tự thay thế".

Tên gọi: bảng mức nghiêm trọng ở mục 3 và mục 6 là **guideline-derived severity prior**. Bảng được gán trước khi chấm, neo vào khuyến nghị AHA/ACCF/HRS 2009 và danh sách phát hiện cần xử trí khẩn. Trong bài và README, bảng này không gọi là đánh giá của bác sĩ. `scripts/13_self_check.py` kiểm tra tên này có trong README / RESULTS / bài.

> **Giá trị tạm:** chưa có trích trang AHA cho từng loại trong 13 loại và từng mức L0/L1/L2, cũng chưa ghi nguồn của danh sách phát hiện cần xử trí khẩn. Phải bổ sung trước khi gắn tag.

## 7. Trọng số và công thức điểm

Đã duyệt ngày 03/12/2026. Struct-Rule và ECGJudge dùng chung.

- Trọng số: critical = 3, significant = 2, minor = 1, không phải lỗi = 0.
- Điểm báo cáo = `1 − W / (W + K)`, với W = tổng trọng số các lỗi tìm được và **K = 3**. Báo cáo không có lỗi được điểm 1. Điểm giảm dần khi W tăng.
- Không đổi công thức này sau khi gắn tag.

## 8. Ngưỡng FAR

Đã duyệt ngày 03/12/2026.

1. Với mỗi metric, mức tụt của một cặp đối chứng = `score(C⁺,R) − score(biến thể cùng nghĩa,R)`.
2. Ngưỡng **δ** của metric = **0,5 × trung vị mức tụt** `score(C⁺,R) − score(C⁻,R)` mà metric đó cho trên các bộ ba có lỗi **significant** thuộc **ECG dev**. Nói cách khác, một thay đổi vô hại bị tính là báo động giả khi nó làm tụt điểm ít nhất bằng nửa một lỗi đáng kể điển hình.
3. Giữ nguyên δ khi tính trên held-out.
4. Nếu δ ≤ 0 hoặc không xác định (metric không phân biệt được lỗi), tính báo động giả là mọi lần tụt điểm > 0. Ghi rõ trong bảng.
5. FAR = tỷ lệ cặp đối chứng có mức tụt ≥ δ. Có ba loại đối chứng: viết tắt ↔ đầy đủ, đổi thứ tự câu, đổi đơn vị (ms ↔ s). FAR được báo theo từng cách hiện thực hóa (template, bank, llm).
5b. Cặp C⁺ so với R (tụt = score(R,R) − score(C⁺,R), cùng δ) báo riêng trong `E2_far_by_control` (`control_type = cpos_vs_r`). Cặp này không gộp vào FAR.
6. Cặp L0 báo cáo riêng (E4), không gộp vào FAR.
7. Cặp tham chiếu Đức–Anh của E8 được báo cáo như một đối chứng cùng nghĩa riêng.
8. ECGErr-MIMIC tính δ trên MIMIC dev.
9. Cơ sở của δ: mọi metric tính δ trên các bộ ba significant của `dev_tuning.csv`, cùng cơ sở với ECGJudge, các judge đơn và mọi backbone E5 (thầy duyệt 06/12/2026). Áp ở E2, E4 phần PTB-XL và E8 (`common.far_delta_basis`, cột `delta_basis`). Khi chưa có `dev_tuning.csv`, code dùng mọi bộ ba significant của ECG dev và ghi `delta_basis = dev`.

## 9. Các kiểm định

Sao từ mục 7.3 của đề cương; viết lại ngày 06/12/2026 sau khi rà đề cương (LOG.md 06/12, tối). Mọi giá trị số nằm ở `configs/thresholds.yaml`, khối `decision`. Các cách đọc dưới đây đã chốt (thầy duyệt 06/12/2026).

### 9.1. Quy ước chung

- **D_p** = P[score(C⁺,R) > score(C⁻,R)], hòa tính 0,5. Luôn báo kèm tỷ lệ hòa.
- **Bootstrap** 1.000 lần, lấy mẫu lại theo **ECG** (không theo bộ ba), seed 20261204. CI là percentile 2,5–97,5.
- Mọi chỉ số đều có CI 95% bootstrap theo ECG: D_p, FAR, W, τb, vi phạm đơn điệu, τ thật, tỷ lệ phát hiện theo Δ, chênh lệch ngưỡng. Mọi D_p và W đều kèm tỷ lệ hòa.
- **Mức ý nghĩa**: α = 0,05; CI 95% hai phía; p của họ 2 là p một phía. Các so sánh với ngưỡng cố định (D_p 0,8; FAR 0,1; τb 0,5; FAR 0,1 của H3) dùng ước lượng điểm, trừ quy tắc "phát hiện được".
- **Kết quả chính** (đề cương L327–329): template là kết quả chính. Kết luận chính chỉ nêu khi nó cũng đúng trên ngân hàng câu. Với các loại mà ngân hàng dùng câu template tại vị trí lỗi (mục 16), phần LLM là phép kiểm thứ hai (thầy duyệt 06/12/2026). Phần LLM là kết quả phụ. GREEN trên phần LLM chỉ để mô tả (quyết định 34). Số gộp ba cách hiện thực hóa chỉ để mô tả (cột `role`: chính / kiểm tra chính / phụ / mô tả).
- Kết quả mỗi giả thuyết ghi là "ủng hộ", "ủng hộ một phần" (chỉ một số vế đúng), "không ủng hộ" hoặc "chưa đủ dữ liệu".

### 9.2. E2: phát hiện được, đáng tin, họ 1

- **Đáng tin** (đề cương L485): một metric đáng tin cho một loại lỗi khi D_p của loại lỗi đó ≥ 0,8 và FAR ≤ 0,1, với FAR của cùng cách hiện thực hóa. Xét trên template và phải đúng cả trên phép kiểm thứ hai: ngân hàng câu thật, hoặc phần LLM với các loại bank = template (cột `trusted_template_and_second_check`, bảng `E2_detection`; quyết định 24 ở mục 16). Báo thêm ở ngưỡng D_p 0,7 và 0,9. Kết quả gộp mọi loại lỗi (`E2_overall`) chỉ để mô tả.
- **Phát hiện được** (đề cương L484): cận dưới CI 95% của D_p sau Holm > 0,5. Cách tính: p một phía = tỷ lệ vòng bootstrap có D_p ≤ 0,5; Holm ở α một phía 0,025, tương đương cận dưới CI 95%. Kết luận chính: phát hiện được trên template VÀ trên phép kiểm thứ hai (cột `holds_template_and_second_check`; `second_check` = bank, hoặc llm với các loại bank = template).
- **Họ 1** (đề cương 7.3): chỉ gồm các metric của RQ1 (FINAL_METRICS: 15 metric của Bảng 15 + Struct-Rule + ECGJudge). Judge đơn, ablation và bertscore_xlmr chỉ báo p chưa hiệu chỉnh (cột `dp_gt_0.5_unadjusted`). Mỗi loại lỗi là một họ Holm, tính riêng cho template, ngân hàng câu và LLM (cột `p_holm_family1`, `dp_gt_0.5_holm`).
  > **Đã chốt (thầy duyệt 06/12/2026):** mỗi loại lỗi một họ (`family1_scope: per_error_type`); p bootstrap với B = 1.000 như đề cương L475 (`family1_p_method: bootstrap`). Với B = 1.000, p nhỏ nhất khác 0 là 0,001.
- **Bảng phụ của E2** (chỉ mô tả, không kiểm định):
  - Tự ưu tiên: D_p theo metric × mô hình viết lại trên phần LLM, kèm cỡ tập con và hiệu so với mô hình viết lại chính (bootstrap theo ECG dùng chung) (`E2_rewrite_model`).
  - Chiều lỗi: D_p của negation theo chiều (absent→present / present→absent) và của certainty (up / down), gộp và theo từng cách hiện thực hóa (`E2_direction`).
  - Nhóm lỗi: D_p theo (metric, cột Nhóm của Bảng 13), gộp và riêng template, ngân hàng câu (`E2_groups`).
  - Khoảng cách câu chữ C⁺–C⁻ theo loại lỗi × cách hiện thực hóa (`E2_wording_distance`, mục 13).

### 9.3. E6: H6, họ 2, H7a, H7b

- **H6** (đề cương L486): paired bootstrap (cùng mẫu ECG ở mỗi vòng) của D_p(ECGJudge) − D_p(đối chứng), trên ECG held-out và loại lỗi held-out (eval5000 ∩ `error_split = heldout`). Số gộp cả loại lỗi dev chỉ để mô tả (`E6_vs_baselines_descriptive`). H6 được ủng hộ khi đạt với cả judge đơn cùng thông tin lẫn judge đơn cùng ngân sách. Đạt = hiệu ≥ 0,05 và p (Holm, họ 2) < 0,05 cho hiệu > 0. Nếu chỉ đạt với judge cùng thông tin, ghi "lợi ích từ lượng tính toán". Bảng `E6_hypotheses`.
  > **Đã chốt (thầy duyệt 06/12/2026):** H6 đạt khi hiệu ≥ 0,05 và p Holm < 0,05 với H0: hiệu ≤ 0 (`h6_margin_test: point_and_p0`).
- **Họ 2** (đề cương 7.3): ECGJudge so với 4 đối chứng trong từng ô (nhóm lỗi × cách hiện thực hóa), chỉ trên loại lỗi held-out. Mỗi ô là một họ Holm gồm 4 giá trị p (`E6_family2_cells`). H6 đọc từ các ô của template và ngân hàng câu: ủng hộ khi đạt ở mọi ô; đạt ở một số ô thì ghi "ủng hộ một phần (k/n)".
  > **Đã chốt (thầy duyệt 06/12/2026):** (1) "nhóm lỗi" là cột Nhóm của Bảng 13 (`family2_group_col: group_vi`); (2) mỗi ô nhóm lỗi × cách hiện thực hóa là một họ và H6 đòi mọi ô đạt (`family2_scope: group_x_realization`); (3) H6 đọc ô template + ngân hàng câu, LLM là phụ (`h6_main_realizations`). Mỗi ô chỉ có khoảng 128–256 bộ ba, nên lời khẳng định đủ lực ở L482 (500–1.000 bộ ba mỗi loại) không áp vào cấp ô; bài ghi rõ điều này.
- **H7a**: TOST giữa ECGJudge và Struct-Rule trên phần template, biên ±0,02. Tương đương khi CI 90% (percentile 5–95) nằm trọn trong [−0,02; 0,02]. Ở mức từng loại lỗi chỉ báo mô tả, không kiểm định (`E6_H7a_by_type`).
  - **Quy tắc chạy thử** (đề cương L482): sau pilot ECGJudge trên dev, tính nửa độ rộng CI 90% của D_p(ECGJudge) − D_p(Struct-Rule) trên phần template của `dev_tuning`. Quy về số bộ ba template của eval5000: nửa độ rộng × √(n_dev / n_template_eval). Nếu kết quả > 0,02 thì tăng `eval_set.n` lên `eval_set.n` × n_cần / n_template_eval, với n_cần = n_dev × (nửa độ rộng / 0,02)², trước tag `judge-frozen`. Hàm `e6.precision_check()`, chạy bằng `python scripts/12_analyze.py e6-precision` (bước trước `judge-frozen` ở mục 8.3 của file kế hoạch); kết quả ghi vào LOG.md và vào ngay dưới điểm này. `splits/` và `configs/` khóa ở tag `rules-frozen`, nên bước này nên chạy trước tag đó; nếu chạy sau, việc tăng `eval_set.n` ghi vào mục 16 kèm tag mới có ngày. Đây là ước lượng thô (phương sai trên loại lỗi held-out có thể khác). **Trần (thầy duyệt 06/12/2026):** phần template tăng tối đa gấp đôi (≈ 3.300 bộ ba template; `h7a_enlarge_max_factor: 2`). Chạm trần thì `precision_check` ghi `capped = True` và nửa độ rộng dự kiến ở trần (`halfwidth_at_cap`).
- **H7b** (đề cương L487): như H6 nhưng so với Struct-Rule. Đạt khi hiệu ≥ 0,05 D_p và p (Holm, họ 2) < 0,05, trên ECG held-out ∩ loại lỗi held-out, ở phần ngân hàng câu và phần LLM. Nếu không đạt, bài ghi "luật tất định là đủ cho phần lớn loại lỗi".
  > **Đã chốt (thầy duyệt 06/12/2026):** ngân hàng câu và LLM phải đạt riêng từng phần (`h7b_require_each_part: true`).
- Struct-Rule gần trần trên 4 loại lỗi số đo và contradiction ở mọi cách hiện thực hóa (quyết định 30). Đọc H7a/H7b trên 5 loại này là mức trần; bảng `E6_H7_sensitivity` báo thêm H7a và H7b khi bỏ 5 loại đó (thầy duyệt 06/12/2026).

### 9.4. Các giả thuyết H1–H5, H8, H9

- **H1**: metric chữ (BLEU-4, ROUGE-L, METEOR, CIDEr-D) "gần 0,5" trên lỗi đổi bệnh (rhythm_sub, bbb_swap, avb_grade, mi_location, omission, fabrication) và lỗi số đo (interval, qtc, axis, hr), nghĩa là CI 95% chứa 0,5 hoặc |D_p − 0,5| ≤ 0,05. Metric nhãn (SCP-label F1, F1-ECGBERT, CE-F1) phát hiện được rhythm_sub, bbb_swap, avb_grade nhưng không phát hiện được 4 loại số đo và mi_location. Cả hai vế phải đúng ở mọi ô, trên template và trên phép kiểm thứ hai (ngân hàng câu thật; phần LLM với các loại bank = template). **Đã chốt (thầy duyệt 06/12/2026):** "gần 0,5" như trên (`h1_near_chance_halfwidth: 0.05`); lỗi đổi bệnh tính cả omission và fabrication (`h1_diagnostic_types`).
- **H2**: ủng hộ khi không metric nào ngoài Struct-Rule và ECGJudge (trong FINAL_METRICS) có τb ≥ 0,5. Quyết theo cận dưới CI 95% của τb (`h2_decide_on: ci_lo`; cột `lo` của `E3_tau`, bootstrap theo ECG) (thầy duyệt 06/12/2026). Bảng thiếu cột `lo` thì kết quả là "chưa đủ dữ liệu". Dòng gộp của E3 bỏ GREEN trên phần LLM.
- **H3**: (a) FAR của họ metric chữ cao nhất: mặc định so FAR trung bình của họ chữ với FAR trung bình của mọi họ khác (`h3_highest_rule: family_mean`); `every_metric` = FAR thấp nhất của metric chữ > FAR cao nhất của mọi metric khác. (b) Mọi LLM-judge 8B (Report Score, GEM, DeepECG-Tok, ECG-LLM, chấm bằng backbone chính, `main/run0`) có FAR > 0,1. Xét trên template và ngân hàng câu. **Đã chốt (thầy duyệt 06/12/2026):** LLM-judge 8B là bốn rubric trên backbone chính; "cao nhất" là FAR trung bình của họ (`family_mean`).
- **H4** (PTB-XL, held-out): (a) mỗi metric chữ: |tỷ lệ phạt L0 (tụt ≥ δ) − D_p(L2)| ≤ 0,10; (b) mỗi metric nhãn: D_p(L1) và D_p(L2) gần 0,5 như H1, và tỷ lệ phạt L0 ≤ 0,05; (c) mỗi LLM-judge 8B: D_p ở |Δ| lớn nhất − D_p ở |Δ| nhỏ nhất ≥ 0,10 (trung bình qua các trường, gộp L1 và L2), và D_p ở |Δ| nhỏ nhất < 0,8. Ba ngưỡng 0,10 / 0,05 / 0,10 (thầy duyệt 06/12/2026).
- **H5** (đề cương L300), ba vế:
  1. Lớn hơn thì nhạy hơn: trên mọi rubric, hiệu ghép cặp D_p 14B − 8B và 30B − 14B (trên các bộ ba cả hai backbone cùng chấm) đều có cận dưới CI 95% > 0. Nhưng chưa đủ với lỗi số đo: D_p trên lỗi số đo (interval, qtc, axis, hr) của backbone tổng quát lớn nhất vẫn < 0,8.
  2. Y khoa không vượt tổng quát: cận trên CI 95% (hai phía, bootstrap theo ECG) của D_p(MedGemma 27B) − D_p(Qwen3-30B-A3B) < 0,02, tính trên tập con 2.000 bộ ba của MedGemma (`h5_medical_nonsuperiority_margin`). Đây là kiểm định không vượt trội, không phải kiểm định hơn.
  3. Đổi thứ hạng: trong cùng một rubric, có ít nhất một cặp mô hình sinh báo cáo đổi thứ tự khi đổi backbone (E9: 300 báo cáo thật của 100 ECG, run0; điểm trung bình; hòa không tính là đổi). Chỉ so trên những ECG mà cả hai backbone đều chấm đủ mọi báo cáo. Đổi thứ hạng giữa các metric chỉ là mô tả.
  Đủ ba vế: ủng hộ; một phần: ủng hộ một phần. **Đã chốt (thầy duyệt 06/12/2026):** (a) cách đọc này và biên 0,02; (b) cận trên là cận trên của CI 95% bootstrap (bách phân vị 97,5) như code đang làm, tức kiểm định một phía ở mức 0,025; (c) đổi thứ hạng tính trên ước lượng điểm, báo thêm tỷ lệ vòng bootstrap theo ECG còn giữ lần đổi đó (cột `swap_boot_share` của `E9_backbone_swaps`).
- **H8**: chỉ xếp hạng 17 metric cuối của mục 11; không xếp ablation, judge đơn và bertscore_xlmr. Thứ hạng 1: theo −τ thật (âm hơn là tốt hơn; cột `neg_tau_real`). Thứ hạng 2: theo D_p gộp trên ECG held-out của ECGErr (mọi loại lỗi, mọi cách hiện thực hóa; GREEN bỏ phần LLM). Đạt khi Kendall giữa hai thứ hạng ≥ 0,6.
- **H9**: với mỗi metric chữ và mỗi mô hình, CI 95% của W (báo cáo thật so với template cố định) chứa 0,5 hoặc nằm dưới 0,5 (cận dưới ≤ 0,5).

### 9.5. Các thực nghiệm khác

- **E3**: Kendall τb giữa mức tụt điểm và mức nghiêm trọng (none 0, minor 1, significant 2, critical 3), kèm CI 95% bootstrap theo ECG. Báo gộp và tách theo cách hiện thực hóa (template, bank, llm). Vi phạm đơn điệu trên bộ 1/2/3 lỗi tính theo hai cách: nghiêm (điểm không giảm ngặt) và yếu (điểm tăng); CI bootstrap theo ECG.
- **E4**: chênh lệch ngưỡng = D_p(L2) − D_p(L1) trên các cặp đủ L1 và L2 cùng Δ. CI: lấy mẫu lại ECG gốc với cùng trọng số cho cả hai mức (đề cương L475). Tỷ lệ phát hiện tách L0/L1/L2 theo trường × |Δ|; với L0, phát hiện = C⁺ được điểm cao hơn biến thể L0. Tỷ lệ phạt L0 tính hai cách: tụt > 0, và tụt ≥ δ. Phân tích phụ QTc theo giới (≥ 450 nam / ≥ 460 nữ): D_p(vượt mốc theo giới) − D_p(không vượt); bỏ bản ghi không rõ giới và ghi số bị bỏ. Hai nhóm này không ghép theo Δ như chênh lệch ngưỡng chính.
- **E7**: tỷ lệ thắng W = tỷ lệ ECG mà điểm báo cáo từ ECG thật > điểm điều kiện đối chứng (hòa 0,5), bootstrap theo ECG. Báo thêm theo siêu lớp (`E7_T6_by_superclass`) và điểm trung bình của template cố định.
- **E1**: khoảng Wilson 95%. **E9**: với mỗi mô hình, tỷ lệ báo cáo có ≥ 1 lỗi và tỷ lệ theo từng nhãn (bỏ sót, bịa, sai vùng, sai mức, số đo), kèm khoảng Wilson 95%. Cohen κ trên nhận định từng mã, và κ trên việc báo cáo có phát hiện bịa hay không. **E5**: Krippendorff α (interval) giữa 3 lần chạy của backbone chính.
- **Mô hình logistic hỗn hợp** (phân tích bền vững): `detected ~ metric + error_type + realization + (1 | ecg_id)`, bỏ các bộ hòa. E4 thêm `delta_norm + crosses_threshold`, trong đó delta_norm = |Δ| / dung sai L0 của trường (`thresholds.yaml`): một đơn vị là một lần dung sai, nên không gộp ms, độ và bpm ở dạng thô. Chạy bằng R `lme4::glmer`. Nếu không có R thì dùng `statsmodels` `BinomialBayesMixedGLM` và ghi rõ đó là ước lượng Bayes xấp xỉ.

## 10. Định nghĩa ngân sách của judge đơn cùng ngân sách

Đã duyệt ngày 03/12/2026.

- Số lần gọi mô hình trên mỗi cặp bằng ECGJudge: **6 lần** (agent 1–6; agent 7 là code tất định).
- Cùng trần `max_tokens` mỗi lần (1.024).
- Nhiệt độ **0,7** với 6 seed khác nhau (1–6). Ở temperature 0, 6 lần gọi sẽ cho kết quả giống hệt nhau, nên vô nghĩa.
- Điểm = **trung vị** của 6 điểm.
- ECGJudge luôn gọi đủ 6 lần cho mọi cặp, kể cả khi agent 1 không trích được gì. Nhờ vậy số lần gọi của hai bên bằng nhau thật sự.

Bốn đối chứng của ECGJudge:

1. **Struct-Rule.**
2. **Judge đơn cùng thông tin**: một prompt ghép toàn bộ hướng dẫn của agent 1–6, tổng hợp bằng cùng code của agent 7. Prompt được dựng bằng code từ nguyên văn hướng dẫn của a1–a6 (`build_single_judge` trong `src/ecgmeta/judges/prompts.py`); chỉ bỏ dòng vai trò, khung đầu vào / đầu ra, rồi thêm một schema đầu ra chung. Có test kiểm từng dòng hướng dẫn có mặt.
3. **Judge đơn có công cụ**: hai bước. LLM chuẩn hóa số đo, code Python so sánh, rồi LLM kết luận với kết quả so sánh. Prompt bước cuối dựng cùng cách từ nguyên văn a1, a2, a4, a5, a6 cộng kết quả so sánh (`$TOOL_RESULT`).
4. **Judge đơn cùng ngân sách**: như mô tả ở trên.

**Ablation**: bỏ lần lượt agent 2, 3, 4, 5, 6. Ablation được tính lại từ **cùng một lần chạy** ECGJudge, bằng cách bỏ đầu ra của agent tương ứng trước khi tổng hợp. Agent 1 vẫn chạy, nên ablation không tốn thêm GPU.

JSON hỏng thì thử lại 1 lần. Nếu vẫn hỏng, tính như "không phát hiện lỗi" và ghi lại tỷ lệ này.

## 11. Danh sách metric cuối và backbone

| # | Metric | Họ | Triển khai |
|---|---|---|---|
| 1 | BLEU-4 | Chữ | `sacrebleu==2.6.0`, `sentence_bleu(cand, [ref])` mặc định, thang 0–100 |
| 2 | ROUGE-L | Chữ | `rouge-score==0.1.2`, `RougeScorer(['rougeL'])` mặc định (không stemmer), `fmeasure` |
| 3 | METEOR | Chữ | `nltk.translate.meteor_score` |
| 4 | CIDEr-D | Chữ | Cài đặt CIDEr-D (σ = 6, n = 4), IDF trên toàn tập tham chiếu (ECGErr, MIMIC, E7) |
| 5 | BERTScore | Nhúng | BiomedBERT (`microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`), layer 12, F1; `FacebookAI/xlm-roberta-large` (layer 17) cho E8 |
| 6 | SCP-label F1 | Nhãn | Bộ trích B → F1 giữa tập mã |
| 7 | F1-ECGBERT (bản tái tạo nếu không có trọng số gốc) | Nhãn | Một encoder, một đầu đa nhãn trên hợp 4 nhóm nhãn superclass/subclass/rhythm/form (mục 16). Thư xin trọng số gốc gửi tác giả ECG-LENS: repo chưa có ghi nhận đã gửi (ngày, người nhận, trả lời); việc mở ở LOG.md 06/12 |
| 8 | CE-F1 kiểu ECG-Chat (bản tái tạo) | Nhãn | Backbone chính gán mã PTB-XL cho từng báo cáo (một lần mỗi văn bản). Mã được xếp vào Disease (40) / Form (19) / Rhythm (12) theo Bảng II của bài. F1 từng nhóm rồi lấy trung bình |
| 9 | Report Score (PULSE, ECG-Bench) | Judge ECG | Prompt gốc `report_eval_prompt` + khung đầu vào của `eval_report.py`, JSON mode, backbone mở. Điểm = trung bình Score các khía cạnh × 10 (0–100), lưu ở thang 0–1 |
| 10 | Rubric Grounded ECG Understanding (GEM, ECG-R1) | Judge ECG | Prompt gốc của GEM gửi nguyên (tiêu chí 1–3 trùng từng chữ với ECG-R1). Điểm = DiagnosisAccuracy (quyết định 21); 8 tiêu chí lưu trong raw |
| 11 | Judge DeepECG-Tok (bản tái tạo) | Judge ECG | identified/(identified+missed+hallucinated); từ điển SCP; HR ±5 bpm, PR/QT ±20 ms |
| 12 | Rubric ECG-LLM | Judge ECG | Prompt gốc (system + user, Suppl. 15), bỏ khối chỉ dành cho PTB-XL (quyết định 23). Điểm = (correctness + completeness + specificity) / 6 |
| 13 | GREEN | Chuyển từ X-quang | `StanfordAIMI/GREEN-RadLlama2-7b` |
| 14 | CRIMSON | Chuyển từ X-quang | Mã gốc `crimson-score==0.2.2` (chép nguyên vào `third_party/`) + mô hình gốc `rajpurkarlab/medgemma-4b-it-crimson`, chạy bằng vLLM (quyết định 22) |
| 15 | RaTEScore | Chuyển từ X-quang | Gói công khai của tác giả |
| 16 | Struct-Rule | Luật | Bộ trích B + regex số đo + bảng luật; trọng số mục 7 |
| 17 | ECGJudge | Đa tác tử | 6 agent LLM + tổng hợp tất định (mục 10) |

Nhãn trong mọi bảng và hình (đề cương L383–L387, L578; code tự thêm, kể cả khi rubric chạy ở backbone E5; `RECONSTRUCTION_LABEL` trong `src/ecgmeta/experiments/common.py`):
- F1-ECGBERT, DeepECG-Tok: "bản tái tạo".
- CE-F1: "bản tái tạo với backbone mở".
- Report Score, GEM, ECG-LLM: "bản tái tạo với backbone mở, prompt gốc".
- GREEN, CRIMSON, RaTEScore: không nhãn (mã và mô hình của tác giả).

Bảng T3 (`T3_metrics`) sinh tự động từ `configs/models.yaml`. Cột: họ, backbone, tổng tham số, tham số kích hoạt, mức nén, gốc hay bản tái tạo. T1 là bảng làm tay.

Prompt gốc của #9, #10, #12 nằm ở `prompts/rubrics/original/`:
- chép nguyên văn, nguồn và sha256 ghi trong `SOURCES.md`;
- `scripts/04_freeze_rules.py` chặn đóng băng nếu file nào bị sửa; mã CRIMSON chép nguyên cũng vậy.

#8 và #11 không có bản gốc công khai (đã tìm ngày 04/12, chi tiết trong `SOURCES.md`). Vì vậy giữ bản tái tạo và luôn ghi "bản tái tạo".

**Backbone judge** (ghi tên, revision HF và mức nén vào `configs/models.yaml`):

- ~8B full precision: Qwen3-8B, là backbone chính.
- ~14B 8-bit: Qwen3-14B FP8. So mức nén với Qwen3-14B 4-bit (AWQ). T4 không có FP8, nên bản này chỉ chạy trên A100.
- ~30B 4-bit: Qwen3-30B-A3B, bản GPTQ-Int4 chính thức của Qwen (`Qwen/Qwen3-30B-A3B-GPTQ-Int4`), cùng thế hệ Qwen3 (04/2025) với 8B / 14B. Qwen không phát hành bản AWQ của 30B-A3B. Đây là mô hình MoE: khoảng 30,5 tỷ tham số tổng, khoảng 3,3 tỷ tham số kích hoạt. "Cỡ" trong H5 tính theo tổng tham số; số tham số kích hoạt ghi ở bảng T3 và phần hạn chế. **Đã chốt (thầy duyệt 06/12/2026):** giữ Qwen3-30B-A3B làm bậc ~30B và cặp "cùng cỡ" với MedGemma 27B (mô hình dày); ghi tổng và số tham số kích hoạt ở bảng T3 và phần hạn chế.
- Phiên bản (commit Hugging Face) của mọi mô hình ghi trong `configs/models.yaml`, tra ngày 04/12. Mô hình chạy qua vLLM nhận `--revision` và `--tokenizer-revision`; mô hình nạp trong Python (BERTScore, bộ B, GREEN, CRIMSON) nạp từ snapshot của đúng commit đó (`src/ecgmeta/hf_pin.py`).
- MedGemma 27B 4-bit, nén bằng bitsandbytes NF4 lúc nạp (quyết định 32).
- **Phần cứng** (`configs/models.yaml` khối `runtime`; `docs/COLAB_KAGGLE.md`): mọi backbone judge của E5 chạy trên một họ GPU (A100), bf16, vLLM 0.32.0. Một thư mục điểm chỉ chứa một lớp số học (dtype / nén / vLLM / họ GPU); code từ chối trộn. Judge chính chạy fp16 trên Kaggle 2×T4 chỉ khi mục 16 có dòng nêu mã sai lệch `D-fp16-main`. Mô hình viết lại chạy fp16 trên T4, L4 hay A100. CRIMSON và GREEN chỉ chạy trên L4 / A100 (bf16). MedGemma 27B và Qwen3-30B-A3B phải qua chạy thử (`smoke`) trên đúng GPU trước E5.

**Mô hình viết lại** phải khác họ với mọi LLM-judge (kể cả GREEN, CRIMSON): Llama-3.1-8B-Instruct. Họ thứ ba (~10% bộ ba, để kiểm tra hiệu ứng tự ưu tiên): Mistral-7B-Instruct-v0.3. Llama-3.1 trùng họ Llama với GREEN (RadLlama2-7b): đây là ngoại lệ `FAM-EXC-GREEN` (quyết định 34) (thầy duyệt 06/12/2026); điểm GREEN trên phần LLM không vào kết luận.

Mọi lần gọi judge dùng temperature 0, trừ đối chứng cùng ngân sách. Với Qwen3 thì tắt chế độ "thinking". Định dạng đầu ra:
- ECGJudge và các judge đơn dùng JSON schema (structured output).
- Rubric dùng prompt gốc gọi giống bản gốc. Report Score dùng JSON mode như `eval_report.py`. GEM và ECG-LLM không ép định dạng; code đọc JSON từ câu trả lời (GEM nhận cả dict kiểu Python vì prompt của GEM in mẫu bằng nháy đơn).
- Câu trả lời không đọc được thì hỏi lại một lần. Bản gốc không hỏi lại: đây là phần thêm của ta.
  - Lời nhắc ("Return only valid JSON…") được nối vào cuối lượt `user` cuối cùng, không gửi thành lượt mới (`with_reminder` trong `src/ecgmeta/judges/client.py`). Lý do: chat template Gemma 3 (MedGemma, một backbone E5) từ chối hai lượt `user` liền nhau, nên trước ngày 06/12 mọi lần hỏi lại trên MedGemma đều lỗi, còn trên Qwen thì không. Lần gọi đầu không đổi.
  - "Không đọc được" của từng rubric:
    - Report Score: không phải dict khác rỗng; một khía cạnh không phải dict; `Score` không phải số (chấp nhận chuỗi số như "8"), là bool hoặc NaN, hoặc nằm ngoài thang 0–10 của prompt. Tên khóa không phân biệt hoa thường và khoảng trắng. `compute_score` của bản gốc không kiểm gì: với các câu này nó sẽ báo lỗi (KeyError/TypeError/JSONDecodeError) hoặc lấy trung bình cả giá trị ngoài thang.
    - GEM: không đọc được danh sách DiagnosisAccuracy, hoặc có mục mà `Score` không phải số. Nếu cả câu trả lời không phải JSON hay dict Python hợp lệ, code đọc riêng danh sách DiagnosisAccuracy như notebook của GEM đọc từng tiêu chí (quyết định 21).
    - ECG-LLM: thiếu một trong ba điểm, hoặc điểm không phải số trong thang 0–2.
    - DeepECG-Tok (tái tạo): `identified`, `missed`, `hallucinated` không phải danh sách (vd. `"missed": "none"`), hoặc `reference_values`/`candidate_values` không phải dict.
    - CE-F1 (tái tạo): không có khóa nào trong ba nhóm disease/form/rhythm, hoặc giá trị của một nhóm không phải danh sách.
- `structured_output: none` (`configs/models.yaml`) không được dùng cho lần gọi cần JSON schema hay JSON mode: code báo lỗi thay vì lặng lẽ bỏ ràng buộc đó (`LLMClient.check_requests`). Mỗi dòng log ghi ràng buộc thật sự đã gửi (`structured`).

> **Giá trị tạm:** `revision` của mọi mô hình. Sẽ điền commit hash Hugging Face trước lần chạy đầu tiên của từng mô hình.

## 12. Nguồn số đo

**PTB-XL+ (nguồn chính).**

- Mỗi trường lấy **trung bình của 12SL và Uni-G khi hai thuật toán khớp** trong dung sai (mục 5). Khi không khớp, ghi `meas_valid = false`.
- Bộ lọc khớp áp **theo từng trường**, không theo cả bản ghi.
- Loại bỏ giá trị ngoài khoảng sinh lý hợp lý. Ví dụ PR 60–400 ms, trục −180° đến 180°; xem `plausible_ranges`.
- Tên cột: `configs/ptbxl_plus_columns.yaml` (`verified: true`, 04/12).
  - Đã đối chiếu với `features/feature_description.csv`, rồi nạp thật bằng `scripts/01b_inspect_ptbxl_plus.py`.
  - PTB-XL+ dùng tên cột thống nhất cho mọi thuật toán: `HR__Global`, `PR_Int_Global`, `QRS_Dur_Global`, `QT_Int_Global`, `QT_IntBazett_Global`.
  - Trục: 12SL dùng `R_AxisFrontal_Global`, Uni-G dùng `QRS_AxisFront_Global`.
  - ECGDeli không có nhịp tim, QTc hay trục, nên chỉ dùng để tham khảo.

**MIMIC-IV-ECG v1.0** (kiểm chứng ngoài cho E4; chỉ dùng `machine_measurements.csv`):

| Trường | Công thức |
|---|---|
| PR | `qrs_onset − p_onset` (ms) |
| QRS | `qrs_end − qrs_onset` (ms) |
| QT | `t_end − qrs_onset` (ms) |
| Nhịp tim | `60.000 / rr_interval` (bpm, RR tính bằng ms) |
| QTc | QT / √(RR/1000), công thức Bazett |
| Trục | `qrs_axis` (độ) |

Tên cột đã đối chiếu với `machine_measurements_data_dictionary.csv` (04/12): đủ 9 cột số đo, đơn vị ms (trục: độ), cộng `report_0`…`report_17`. Tệp có 800.035 bản ghi của 161.352 bệnh nhân, SHA256 khớp với `SHA256SUMS.txt` của PhysioNet.

Giá trị canh 29999, và thời điểm âm (không áp cho trục), được coi là thiếu. Canh 29999 có thật trong dữ liệu: `p_onset` 123.434 dòng, `p_end` 230.323, `qrs_axis` 2.458, các mốc QRS/T khoảng 1.100–1.350. Tham chiếu R của ECGErr-MIMIC gồm các câu báo cáo máy `report_0`…`report_17` của chính bản ghi, cộng câu số đo dựng bằng template. Ghi chú của bác sĩ MIMIC chưa phát hành nên không dùng. ECGErr-MIMIC được lưu và đóng gói **tách riêng** khỏi dữ liệu PTB-XL vì hai bộ có giấy phép khác nhau (ODbL và CC BY 4.0).

**Likelihood của PTB-XL → mức chắc chắn**:

| Likelihood | Mức chắc chắn |
|---|---|
| 90–100 | khẳng định |
| 50–89 | probable |
| 1–49 | possible |
| 0 (không rõ) | khẳng định |

## 13. ECGErr: hiện thực hóa và bộ kiểm tra A

- **Template**: R = render(cấu trúc gốc, style A). C⁺ = render(cấu trúc gốc, style B), với B ≠ A và code bảo đảm C⁺ ≠ R. C⁻ = render(cấu trúc có lỗi, **cùng style B**).
- **Ngân hàng câu thật**:
  - Nguồn là câu tiếng Anh trong cột `report` của PTB-XL, chỉ lấy ECG fold 1–8 ngoài tập gốc, cộng phát biểu 12SL của chính các ECG đó.
  - `labels/12sl_statements.csv` chỉ có mã, không có câu chữ. Câu của một phát biểu (cột `statements_cat`, vd `PO;LAE`) là FullText của các mã trong `labels/mapping/12slv23ToSNOMED.csv` ghép lại ("Possible left atrial enlargement").
  - Chỉ giữ câu mà bộ A tìm ra đúng một mã và không có số đo.
  - Phần còn lại của câu, ngoài phát hiện đó và các từ chỉ mức chắc chắn / phủ định, chỉ được gồm từ trung tính (quyết định 19).
  - Không dùng câu chứa cụm hàm ý tần số như "Normal sinus rhythm" (quyết định 20).
  - Báo cáo PTB-XL được làm sạch trước (quyết định 18). Câu cuối của báo cáo bị cắt cụt ở 255 ký tự thì bỏ.
  - Câu 12SL có thêm hai điều kiện:
    - phát biểu chỉ được chứa **đúng một mã nội dung**, ngoài từ nối, mức chắc chắn và tuổi nhồi máu. "Sinus bradycardia with premature supraventricular complexes" có hai mã nên bị bỏ, vì bộ A không biết mã thứ hai và câu sẽ lén thêm một phát hiện vào R hoặc C⁺;
    - mã bộ A tìm ra phải là ứng viên SNOMED của mã nội dung đó (mục 14, quyết định 17).
  - Lọc tay: `annotations/bank_review.csv` gồm tối đa 10 câu mỗi mã, chọn những câu xuất hiện nhiều nhất.
    - Khi cột `keep` đã được điền, ngân hàng **chỉ gồm câu đánh `keep = 1`**. Câu chưa ai duyệt không bao giờ được dùng.
    - Mã không còn câu nào được duyệt thì dùng template.
    - Chạy lại `06_build_bank.py` giữ nguyên các quyết định đã điền và sao lưu bản cũ.
    - Chạy thử 500 bộ ba (mục 5.7) diễn ra trước khi lọc tay, nên dùng toàn bộ ngân hàng tự động; kết quả chạy thử chỉ để đo tỷ lệ giữ lại.
  - R và C⁺ chọn câu theo hai seed khác nhau. Mã nào không có câu trong ngân hàng thì dùng template cho mã đó.
- **LLM viết lại**:
  - R giữ nguyên template style A. C⁺ và C⁻ (template style B) được viết lại **riêng rẽ**, mỗi cái một lần gọi, temperature 0,7.
  - Đầu ra chỉ được làm sạch tất định: bỏ câu dẫn "Here is…" và dấu ngoặc bao quanh.
  - Vì C⁺ và C⁻ được viết lại bằng hai lần gọi độc lập (T = 0,7), hai bản khác nhau về câu chữ cả ngoài chỗ có lỗi. Khoảng cách câu chữ C⁺–C⁻ (khoảng cách sửa token chuẩn hóa) được báo cạnh E2 (`E2_wording_distance`). Cột `excess_over_template` là phần khác thêm so với template; đây là xấp xỉ của phần khác "ngoài đoạn lỗi".
- **Bộ kiểm tra A**:
  - Thuần luật, độc lập với bộ B.
  - Thành phần: từ điển cụm từ SCP (cụm dài nhất thắng; chịu được gạch nối và số nhiều), regex số đo (nhận cả ms và s), phủ định kiểu NegEx (cửa sổ 5 từ trước cụm, kèm các cụm phủ định đứng sau), và từ chỉ mức chắc chắn (`configs/certainty.yaml`).
  - Luật giữ một bộ ba:
    - R hợp lệ: A(R) == cấu trúc gốc.
    - C⁺ giữ: A(C⁺) == A(R) về mã, số đo, phủ định và mức chắc chắn.
    - C⁻ giữ: A(C⁻) − A(C⁺) đúng bằng phép biến đổi đã cài (kể cả các chỉnh sửa theo luật nhất quán), không thêm thay đổi nào khác, và không rỗng.
- **Luật nhất quán**: `configs/consistency.yaml`. Áp sau mỗi phép cài lỗi chẩn đoán. Loại "mâu thuẫn nội tại" áp luật cho mọi trường trừ trường nó cố ý giữ, để C⁻ chỉ có đúng một mâu thuẫn (quyết định 28). Ví dụ: đổi sang AFIB thì bỏ khoảng PR và mô tả sóng P (nhịp xoang, 1AVB, LPR, WPW, LAO/LAE, RAO/RAE, PAC); đổi sang CLBBB/CRBBB thì nâng QRS lên 130 nếu QRS < 120; đổi sang 1AVB thì nâng PR lên 220 nếu PR ≤ 200; thêm một mã không đi cùng "Normal ECG" thì bỏ NORM (quyết định 28).
- **Tỷ lệ giữ lại tối thiểu**: 80% ở mỗi loại lỗi × cách hiện thực hóa, đo trên chạy thử 500 bộ ba trên ECG dev. Ô nào dưới mức này thì sửa trên dev trước khi mở rộng.
  - Trước khi phần LLM xong, `07_ecgerr.py pilot` / `report` in bảng tạm chỉ gồm template và ngân hàng câu (`outputs/tables/E1_retention_pilot_partial.csv`). Ô LLM ghi là "chờ GPU", không bao giờ là 0%.
  - Tỷ lệ 100% của template và ngân hàng câu không tự chứng minh nhãn đúng, vì câu của hai cách này được dựng để bộ A đọc được. Mỗi lần chạy thử phải đọc mẫu bằng mắt (quyết định 19, 20 đến từ việc đọc mẫu).
- **Không ghi đè đầu ra** (luật vàng 3): mọi tệp trong `ecgerr/` (bộ ba, đối chứng, L0, ngân hàng câu, MIMIC, E8) được ghi qua `src/ecgmeta/ecgerr/outputs.py`. Nếu tệp đã có, bản cũ được chép sang `ecgerr/archive/<thời điểm chạy>/` trước khi ghi.

## 14. Quyết định thiết kế do kế hoạch chưa nêu cụ thể

Các quyết định này cố định cùng file quy tắc.

1. **Câu phủ định mặc định**: bản ghi cấu trúc nào không có mã ST chênh lên (STE_) hay tổn thương (INJ*) được thêm phát biểu "No ST elevation", như ví dụ R trong kế hoạch. Nhờ vậy mọi ECG đều có câu để thử lỗi phủ định. Phát biểu này không thêm khi dựng dữ liệu cho E8 và E7/E9.
   - Hệ quả: phần lớn lỗi phủ định đi chiều absent→present ("No ST elevation" → "ST elevation"), ngược ví dụ của đề cương ("có" → "không có"). Lỗi mức chắc chắn đổi hướng ngẫu nhiên (lên hoặc xuống). E2 báo D_p theo từng chiều (`E2_direction`). Số đếm ở pilot dev (chạy lại 06/12/2026, `structured_pairs_pilot.parquet`): negation 889 absent→present, 330 present→absent (73% / 27%); certainty 1.280 xuống, 223 lên (85% / 15%). **Đã chốt (thầy duyệt 06/12/2026):** giữ tỷ lệ chiều như hiện có và báo D_p theo từng chiều (`E2_direction`).
2. **Struct-Rule và ECGJudge không phạt** việc bỏ mã NORM, và không phạt một câu phủ định chỉ có ở một bên (ví dụ "No ST elevation" có ở R mà không có ở ứng viên).
3. **Số đo chỉ có ở một bên** (thiếu ở R hoặc ở ứng viên) không được so sánh. Lỗi bỏ sót số đo không thuộc taxonomy 13 loại.
4. **Mức nghiêm trọng**: lỗi chẩn đoán lấy theo loại lỗi (mục 3); lỗi số đo lấy theo L-mức (mục 6).
5. **Bộ trích B**:
   - Là bộ phát hiện nhắc tới mã ở mức câu (đa nhãn, sigmoid, 71 mã), fine-tune BiomedBERT trên fold 1–8. Dữ liệu huấn luyện gồm ba nguồn, không nguồn nào lấy nhãn từ bộ A:
     - (i) báo cáo gốc tiếng Anh;
     - (ii) phát biểu 12SL, từng phát biểu và cả bản diễn giải của một ECG, nhãn lấy từ cầu nối SNOMED (quyết định 17); phát biểu cầu nối không gán được nhãn thì bỏ;
     - (iii) câu template có nhãn do bộ sinh biết sẵn (không có câu ngân hàng).
   - Câu ngân hàng không có trong dữ liệu của B, nhưng ECG nguồn của chúng (fold ≤ 8) và nhiều phát biểu 12SL thì có. **Đã chốt (thầy duyệt 06/12/2026):** giữ nguyên; báo F1 của B trên câu ngân hàng cạnh F1 trên fold 9 (`evaluate_fold9`, dòng `bank_sentences` của `outputs/tables/extractor_b_fold9.csv`).
   - Phủ định và mức chắc chắn xác định bằng từ chỉ dấu trong cùng câu.
   - Ngưỡng từng nhãn chọn trên 20% fold 8. Báo F1 trên fold 9 ngoài tập gốc.
6. **F1-ECGBERT tái tạo**: một encoder, một đầu đa nhãn trên hợp bốn nhóm nhãn (superclass, subclass, rhythm, form), có học cả báo cáo template. Điểm = trung bình F1 của bốn nhóm. Đây là sai lệch so với đề cương L383 (mục 16). Vì đã học báo cáo template, kết quả của nó trên phần template đọc như mức trần, giống Struct-Rule (quyết định 30).
7. **ECGJudge**:
   - Agent 1 trích phát hiện từ cả hai báo cáo.
   - Agent 2 xử lý nhịp.
   - Agent 3: LLM chỉ chuẩn hóa đơn vị và ghép trường; so sánh số và kiểm tra vượt ngưỡng do Python làm. Nhịp tim (HR) cũng được so ở đây bằng Python; agent 2 chỉ so nhịp. Trong ablation, lỗi loại `hr` thuộc agent 3 (ghi chú dưới bảng ablation của T5).
   - Agent 4 xử lý block nhánh, block AV, block phân nhánh, IVCD, WPW, PR dài (LPR).
   - Agent 5 xử lý thiếu máu, nhồi máu và **mọi hình thái còn lại** (phì đại, ST-T…). Agent 5 không so giai đoạn nhồi máu (cấp / gần đây / cũ / không rõ tuổi): schema trích xuất không có trường này, vì mã SCP và cấu trúc của ECGErr không mang tuổi nhồi máu, và không loại lỗi nào trong 13 loại đổi giai đoạn. **Đã chốt (thầy duyệt 06/12/2026):** giữ như vậy, không so giai đoạn; ghi là hạn chế.
   - Agent 6 kiểm tra mâu thuẫn nội tại, chỉ trên ứng viên.
   - Lỗi trùng nhau (cùng loại, cùng mã/trường) chỉ tính một lần.
8. **Rubric LLM không đọc được** (JSON hỏng, hoặc điểm không phải số trong thang của prompt, sau 1 lần thử lại; định nghĩa từng rubric ở mục 11) cho điểm rỗng. Cặp đó bị loại khỏi D_p của metric ấy, và tỷ lệ hỏng được báo cáo. Riêng ECGJudge, theo kế hoạch, tính như "không phát hiện lỗi".
9. **DeepECG-Tok tái tạo** giữ dung sai riêng của bài gốc (HR ±5 bpm, PR/QT ±20 ms), không dùng dung sai ở mục 5.
10. **E8**:
    - Mặc định chỉ so sánh chẩn đoán (`include_measurements: false`), vì báo cáo gốc tiếng Đức hiếm khi có số đo; nhờ vậy hai tham chiếu đúng là "cùng nội dung".
    - R_en = template tiếng Anh từ cùng mã SCP. R_de = báo cáo gốc tiếng Đức. Ứng viên là template tiếng Anh, style B.
    - Mỗi ECG có tối đa 3 bộ ba lỗi chẩn đoán.
11. **E7/E9**:
    - Tham chiếu R = template tiếng Anh từ mã SCP và số đo PTB-XL+ của chính ECG đó.
    - Báo cáo gốc PTB-XL phần lớn là tiếng Đức, nên không dùng làm R.
    - Template cố định "Sinus rhythm. Normal ECG." là một điều kiện đối chứng, không cần chạy mô hình.
12. **Tập 5.000 bộ ba** (`eval5000.csv`) dùng chung cho E5 và E6. Ngưỡng δ của FAR cho mọi backbone và mọi lần chạy của E5, kể cả main/run0, và cho ECGJudge tính trên các bộ ba `dev_tuning.csv` (dev ∩ loại lỗi dev) có lỗi significant, vì không chấm toàn bộ dev bằng các backbone đó. Nhờ vậy FAR của các backbone so được với nhau. Mọi metric khác cũng dùng cơ sở này (thầy duyệt 06/12/2026). Cột `delta_basis` ghi cơ sở đã dùng (mục 8, điểm 9).
13. **Cặp phụ C⁺ = R** (Supplementary của E2): mọi metric không dùng GPU đều chấm. Metric LLM chỉ chấm nếu lịch GPU cho phép (cờ `--no-r-as-cpos`).
14. **Bộ nhiều lỗi (E3)**: lấy 15% C⁻ dạng template, cài thêm lỗi thứ hai và thứ ba (khác loại, không chồng vị trí). Chuỗi nào không qua bộ A ở mọi bước thì bỏ.
15. **Một loại lỗi thiếu ECG đủ điều kiện**: sinh tối đa 3 biến thể mỗi ECG (đổi mã đích, đổi cách diễn đạt) và ghi số ECG gốc thật của loại đó vào bảng T2.
16. **Bộ đệm lần gọi LLM**: khóa gồm cả toàn bộ prompt, nên sửa prompt luôn tạo lần gọi mới. Bảng điểm chỉ đọc một cấu hình (mã băm cấu hình mới nhất), nên điểm của prompt cũ không bao giờ trộn với prompt đã đóng băng.
17. **Cầu nối SNOMED 12SL → SCP** (kế hoạch dòng 172; code `src/ecgmeta/data/snomed_bridge.py`, tham số `configs/ptbxl_plus_columns.yaml` mục `snomed_bridge`):
    - Ánh xạ của PTB-XL+ thô, nên không ghép theo id đầu tiên mà dùng hai mức (ứng viên và nhãn, bên dưới):
      - nhiều mã SCP có cùng khái niệm SNOMED (IMI/IPMI/IPLMI; ISCIN/ISCIL);
      - vài dòng SCP đặt khái niệm chung lên đầu (IVCD và 2AVB cùng mở đầu bằng "EKG: heart block").
    - **Ứng viên (lỏng)**: mã SCP c là ứng viên của mã 12SL a nếu SNOMED id của c trùng với một id của a hoặc tổ tiên của chúng (`labels/snomed_description.csv`). Chỉ dùng để **lọc** ngân hàng câu.
    - **Nhãn (chặt)**, dùng cho nguồn (ii) của bộ B, theo bốn bước:
      1. Giữ ứng viên cụ thể nhất: bao đóng tổ tiên của phần khớp không bị ứng viên khác chứa thực sự.
      2. Ưu tiên mã có ít id nhất mà phát biểu không giải thích được.
      3. Phải còn đúng một mã. Hòa thì coi là chưa biết.
      4. Mã đó phải đi cùng phát biểu ở ≥ 5% ECG fold 1–8 (nhãn bác sĩ). Không đạt thì coi là ánh xạ sai, ví dụ ACCEL "Accelerated" → PAC.
    - Tỷ lệ đồng xuất hiện chỉ dùng để **loại**, không dùng để phân xử hòa, vì phân xử sẽ kéo nhãn theo thói quen mã hóa của bác sĩ (vd "consider anterolateral ischemia" → ISCAS).
    - Mã 12SL không có SNOMED id được chia ba loại:
      - từ nối hoặc mức chắc chắn (`modifiers`): bỏ qua;
      - có nội dung nhưng không có mã SCP tương ứng (`no_scp_code`: trục, nhịp không xác định): nhãn rỗng;
      - còn lại: chưa biết, nên phát biểu chứa chúng bị bỏ.
    - Bảng kiểm từng mã nằm ở `outputs/tables/check_snomed_bridge.csv`, sinh bằng `scripts/02_data_checks.py --only bridge`. Bảng có cột `checker_a` để đối chiếu, nhưng nhãn không lấy từ cột này.
18. **Làm sạch cột `report` của PTB-XL** (`clean_report`, `report_truncated` trong `src/ecgmeta/data/ptbxl.py`; áp ngay khi nạp, bản gốc giữ ở `report_raw`):
    - 555 báo cáo kết thúc bằng ghi chú của người gán nhãn, ví dụ "Edit: IMI 80, CRBBB, (IMI 100, CRBBB, LAFB)".
      - Ghi chú này không phải lời bác sĩ và **ghi thẳng mã SCP**, nên được bỏ ở mọi nơi.
      - Nếu để lại, nó sẽ làm lộ nhãn vào văn bản huấn luyện của bộ B, vào tham chiếu tiếng Đức của E8 và vào ngân hàng câu.
    - Cột `report` bị cắt ở 255 ký tự: 535 báo cáo dài đúng 255 ký tự và dừng giữa câu. Báo cáo đã làm sạch dài ≥ 255 ký tự mà không kết thúc bằng `.`, `!` hay `?` được coi là bị cắt cụt, và được xử lý như sau:
      - ngân hàng câu bỏ câu cuối của báo cáo đó;
      - nguồn (i) của bộ B và phép đo F1 trên fold 9 bỏ cả báo cáo, vì tập nhãn có thể chứa mã mà phần chữ đã mất;
      - E8 không chọn ECG đó, vì R_de thiếu nội dung thì không còn "cùng nội dung" với R_en.
19. **Phần dư của câu ngân hàng** (`residual_ok` trong `src/ecgmeta/ecgerr/bank.py`, `uncovered_tokens` trong `checker_a.py`, danh sách ở `configs/experiments.yaml` mục `ecgerr.bank_residual`):
    - Đọc mẫu chạy thử lần đầu (04/12, ECG dev) cho thấy điều kiện "bộ A tìm ra đúng một mã" chưa đủ, vì bộ A chỉ thấy những gì nó biết. Ví dụ:
      - "Patient may be at increased risk of developing complete heart block" thành câu khẳng định 3AVB;
      - "Sinus rhythm left venricular hypertrophy" thành SR, vì lỗi chính tả che mất LVH;
      - "Sinus rhythm pr interval slightly prolonged" thành SR, đặt cạnh PR 168 ms;
      - câu tiếng Đức "Sinusrhythmus lagetyp normal kammerhypertrophie…" thành LVH;
      - "…, as before" (so với ECG trước).
    - Quy tắc: bỏ khỏi câu phát hiện đó và các từ chỉ mức chắc chắn / phủ định mà bộ A nhận ra. Mọi từ còn lại phải thuộc danh sách trung tính (a, an, the, is, are, there, present, noted, seen, evident), hoặc nằm trong một cụm "không rõ tuổi" (age undetermined, of indeterminate age…).
      - Cụm "không rõ tuổi" được giữ vì nó nói rằng không biết tuổi nhồi máu, khớp với cấu trúc vốn không có thông tin tuổi.
      - Câu bị loại nếu còn "old", "recent", "acute", tên chuyển đạo, so sánh với ECG trước, từ sai chính tả, tiếng nước ngoài, hay giới từ treo ("Anterior myocardial infarction of").
    - Kết quả: ngân hàng từ 618 câu / 58 mã còn 70 câu / 35 mã. 36 mã còn lại dùng template (cơ chế dự phòng có sẵn).
    - Đánh đổi: ngân hàng ít đa dạng hơn nhưng nhãn của bộ ba đúng. Đa dạng ngôn ngữ đến từ phần LLM viết lại. Lọc tay (mục 13) vẫn áp lên 70 câu này.
20. **Cụm hàm ý tần số** (`render_exclude` trong `configs/scp_lexicon.yaml`; `Lexicon.full_phrases` / `abbrevs` / `renderable`, `Parse.unrenderable`):
    - "Normal sinus rhythm" và "NSR" hàm ý tần số 60–100, nhưng mã SR của PTB-XL có cả HR < 60 và > 100. Template từng viết "NSR, heart rate 50 bpm" và "NSR, heart rate 116 bpm" (gặp ở loại lỗi dev: omission, interval). Khi đó R tự mâu thuẫn, và một metric bắt được mâu thuẫn sẽ báo động giả trên C⁺.
    - Không chọn cụm theo HR. Nếu làm vậy, lỗi HR vượt ngưỡng 60/100 sẽ đổi cả chữ trong C⁻, cho metric từ vựng thêm tín hiệu đúng ở mức L2 và làm lệch so sánh L1/L2 của E2.
    - Quy tắc:
      - bộ A vẫn đọc được hai cụm này;
      - template, ngân hàng câu và câu đối chứng không bao giờ viết ra chúng;
      - C⁺ hay C⁻ chứa cụm loại này mà R không có thì không được giữ. Luật này chặn LLM tự thêm "normal". R của ECGErr-MIMIC là văn bản máy thật, nên cụm có sẵn trong R vẫn được phép.
    - Một mục `render_exclude` không phải là cụm của chính mã đó, hoặc làm mã không còn cụm nào để viết, thì code báo lỗi ngay khi nạp.

21. **Điểm của rubric GEM / ECG-R1** (`GEMGrounded`, `gem_items`, `gem_aggregate` trong `src/ecgmeta/judges/rubrics.py`):
    - Kế hoạch (dòng 225) chỉ nói "chỉ tiêu chí áp được cho so sánh hai báo cáo". Prompt gốc chấm 8 tiêu chí.
    - Chọn DiagnosisAccuracy: tỷ lệ mục chẩn đoán có Score > 0, như notebook `process_grounding_scores.ipynb` của GEM (`compute_metrics.py` của ECG-R1 tính cùng cách). Đây là tiêu chí duy nhất vừa so chẩn đoán của hai báo cáo vừa có thang chuẩn hóa.
    - Không chọn các tiêu chí khác:
      - AnalysisCompleteness, AnalysisRelevance cộng điểm thô theo số mục, nên phụ thuộc độ dài báo cáo;
      - LeadAssessmentCoverage, LeadAssessmentAccuracy chấm phân tích từng chuyển đạo, mà báo cáo PTB-XL không có phần này;
      - GroundedECGUnderstanding, EvidenceBasedReasoning, RealisticDiagnosticProcess chấm cách lập luận của bản sinh, không so với tham chiếu.
    - Vẫn gửi nguyên prompt 8 tiêu chí để mô hình chấm trong cùng ngữ cảnh như bản gốc. Cả 8 tiêu chí, gộp như notebook, được lưu trong `raw` để phân tích phụ.
    - **Đọc câu trả lời** (sửa ngày 06/12 theo review): notebook của GEM cắt từng tiêu chí bằng regex rồi đọc riêng, nên một tiêu chí hỏng chỉ mất tiêu chí đó. Bản trước của code đòi cả câu trả lời là JSON hợp lệ, nên một lỗi ở tiêu chí khác (dấu nháy chưa escape, xuống dòng trong chuỗi, ghi chú cuối có ngoặc nhọn) làm mất DiagnosisAccuracy. Nay:
      - đọc cả câu trước; bỏ lớp bọc `[{…}]` hoặc `{"Response": {…}}`;
      - nếu không có DiagnosisAccuracy đọc được, đọc riêng danh sách đó: `json.JSONDecoder().raw_decode` dừng ở cuối danh sách, không thì `ast.literal_eval` trên đoạn ngoặc vuông khớp nhau (bỏ qua ngoặc trong chuỗi). Lần thử thứ hai đổi nháy kép cong thành nháy thẳng, như notebook;
      - không chép regex không tham lam và bước cân ngoặc của notebook: chúng cắt danh sách ở dấu `]` nằm trong lời giải thích;
      - `raw["parse"]` ghi cách đọc (`whole` hoặc `per_key_da`).
      - Mục có `Score` không phải số (vd. "2/2") vẫn tính là không đọc được, như notebook (notebook báo lỗi ở mục đó). `compute_metrics.py` của ECG-R1 dễ dãi hơn ở điểm này; không theo.
    - **Nguồn gốc** (review 06/12): prompt gửi đi là `gem_evaluation/prompts_evaluation.txt` (commit 980d3e5, 10/03/2025, file duy nhất của commit đó). Script ghim `generate_gpt_eval.py` @ c8a580f lại đọc một file chưa công bố `GEM_Evaluation_PTBXL/prompts_evaluation.txt`. Bài báo (v2, phụ lục A.3) in một bản khác: tên tiêu chí 6 và 8 khác, nên `GEM_ALIASES` nhận cả hai cách gọi. Công thức DiagnosisAccuracy = tỷ lệ mục có Score > 0 có từ notebook commit 793cdbb (16/05/2025); trước đó (961fa6cd, 361784f) là trung bình điểm các mục dương / 2 × 100. Cặp "prompt công bố + tỷ lệ > 0" dùng ở đây là cặp mà ECG-R1 dùng (`compute_metrics.py` dòng 235).
22. **CRIMSON dùng mã và mô hình gốc** (`CRIMSONMetric` trong `src/ecgmeta/metrics/transfer.py`; nguồn ở `third_party/crimson_score_0_2_2/NGUON.md`):
    - Kế hoạch: "mã/trọng số gốc nếu đã công khai; nếu chưa, tái tạo". Ngày 04/12, cả mã (`crimson-score` 0.2.2, MIT) và mô hình chấm đã fine-tune (`rajpurkarlab/medgemma-4b-it-crimson` @ `02e8a99b`) đều công khai. Vì vậy bỏ bản tái tạo `crimson_repro`.
    - Mã được chép nguyên vào repo, sha256 kiểm mỗi lần nạp. Không `pip install` vì gói đòi Python ≥ 3.12 và torch ≥ 2.10, xung khắc với môi trường chính.
    - Chạy như đường `api="vllm"` của gói:
      - cùng system prompt; prompt không có các mục hướng dẫn (gói tự bỏ với mô hình mặc định);
      - greedy, `max_tokens` 8192, `max_model_len` 8192;
      - cùng bộ đọc JSON và công thức điểm.
    - Câu trả lời không đọc được thì điểm rỗng, như gói. Văn bản thô vẫn được lưu.
    - **Chỗ khác duy nhất có thể có là dtype.** Gói cố định bfloat16, cần GPU có compute capability ≥ 8.0 (A100, L4). T4 của Colab/Kaggle chỉ có 7.5.
      - Ưu tiên GPU có bfloat16 (Colab L4/A100): khi đó giống hệt gói.
      - Chỉ có T4 thì cách duy nhất chạy được là float32 chia trên 2 GPU (`--dtype float32 --tp 2`, Kaggle 2×T4). Một T4 không chạy được:
        - vLLM ≥ 0.10.2 từ chối float16 với `model_type` `gemma3_text` của mô hình này ("numerical instability");
        - float32 cần ~14,5 GiB cho trọng số (3.880.263.168 tham số × 4 byte), cộng bộ nhớ đệm KV, không vừa 16 GB.
      - `dtype: auto` chọn bfloat16 nếu GPU hỗ trợ, không thì float32 (sửa ngày 06/12; bản trước chọn float16, sẽ lỗi khi khởi động vLLM).
      - Trước khi chấm thật, chạy `scripts/14_crimson_smoke.py` trên đúng GPU và dtype đó. Không đạt thì không chấm bằng dtype đó.
        - 6 cặp cố định: không chấp nhận câu trả lời rỗng hay không đọc được.
        - Cặp dev (`--dev-pairs`): gói gốc coi vài câu hỏng là bình thường (in cảnh báo, điểm rỗng), nên chỉ coi là hỏng khi quá 5% cặp không đọc được (`DEV_FAIL_TOLERANCE`).
      - dtype nằm trong config (`dtype` cạnh `dtype_upstream`), nên điểm của hai dtype không bao giờ trộn. Tên GPU ghi trong `meta` của từng dòng.
      - Nếu có GPU bfloat16, chạy thêm `--dev-pairs 200` ở cả hai dtype rồi `--compare` để đo độ lệch, và ghi kết quả vào LOG.md.
    - **Phiên bản thư viện theo pin của gói** (`transformers>=5.3.0`, `vllm>=0.18.0`; `requirements-crimson.txt`, môi trường riêng):
      - `config.json` của mô hình chỉ ghi RoPE dạng `rope_parameters` lồng nhau (lớp toàn cục: linear ×8). transformers 4.x bỏ qua khóa này. Khi đó vLLM ≤ 0.11.2 chạy các lớp toàn cục không có hệ số ×8 (không báo lỗi, điểm sai), còn các bản sau không nạp được.
      - `check_crimson_runtime` (`src/ecgmeta/metrics/transfer.py`) từ chối chạy khi phiên bản thấp hơn pin, khi dtype là float16, hoặc khi GPU không đủ bộ nhớ cho float32. Kiểm tra chạy trước khi tải ~8 GB trọng số.
      - Phiên bản transformers, vLLM, torch nằm trong config, nên chạy khác phiên bản thì khác `config_hash`.
    - CRIMSON không thuộc E5. E5 đổi backbone của các rubric (#8–#12; #14 chỉ khi phải tái tạo), còn CRIMSON chạy mô hình riêng.
    - CRIMSON được viết cho báo cáo X-quang (prompt nói "radiology"). Đó chính là phép chuyển miền cần đo, nên không sửa prompt.
23. **Prompt ECG-LLM bỏ khối PTB-XL** (`ecg_llm_system` trong `src/ecgmeta/judges/rubrics.py`):
    - System prompt của bài có một khối mà bài tự đánh dấu "#Added only for PTB-XL evaluation". Khối này bảo judge lấy báo cáo gốc làm tham chiếu chính và bản tiếng Anh chỉ để dịch, tức là cần hai trường tham chiếu.
    - Tham chiếu của ta chỉ có một báo cáo (đã làm sạch, quyết định 18). E8 so tham chiếu tiếng Anh với tiếng Đức theo cách riêng.
    - Vì vậy dùng system prompt mà bài dùng cho các bộ dữ liệu khác: bỏ khối đó và một dòng trống sau nó. Code báo lỗi nếu file có cấu trúc khác dự kiến.
    - Bài không định nghĩa `total_score` trong mẫu JSON nên không dùng. Điểm = (correctness + completeness + specificity) / 6.
24. **E7/E9 chỉ lấy ECG fold 10 của bệnh nhân mà ba mô hình sinh báo cáo chưa thấy** (`seen_by_generators`, `make_e7_e9` trong `src/ecgmeta/splits.py`; `e7.exclude_seen_by_generators` trong `configs/experiments.yaml`). **Giữ cách (b) (thầy duyệt 06/12/2026).**
    - Bằng chứng (kiểm tra 3, mục 15):
      - PULSE-7B, GEM và ECG-R1 đều huấn luyện trên ECGInstruct. ECGInstruct chứa 816/2.198 ECG fold 10, chỉ ở dạng hỏi–đáp sinh từ nhãn (ECG-QA); không có báo cáo nào của fold 9–10.
      - Bộ chia ban đầu: E7 có 365/1.000 ECG mô hình đã thấy, E9 có 35/100.
    - Ba cách đã cân nhắc:
      - (a) thay cả ba mô hình bằng MedGemma (đề cương mục 10): mất đúng ba mô hình kế hoạch muốn đo, và vẫn phải kiểm dữ liệu huấn luyện của MedGemma;
      - (b) chọn lại E7/E9 chỉ từ ECG chưa thấy: **chọn**;
      - (c) giữ bộ chia, thêm phân tích độ nhạy đã thấy / chưa thấy: E9 chỉ có 35 ECG đã thấy, quá ít để so.
    - Lý do chọn (b):
      - đúng ý của kiểm tra 3 (đánh giá trên ECG mô hình chưa thấy) mà vẫn giữ ba mô hình của kế hoạch;
      - bộ chia chưa đóng băng, và chưa có kết quả nào trên E7/E9;
      - loại theo **bệnh nhân**: một ECG cũng bị loại khi mô hình đã thấy ECG khác của cùng bệnh nhân (13 ECG fold 10; nếu chỉ loại theo ECG, 7 bệnh nhân của E7 và 2 của E9 sẽ còn ECG khác đã bị thấy).
    - Kết quả (`03_make_splits.py`, 06/12):
      - fold 10 còn 1.369 ECG chưa thấy theo bệnh nhân;
      - E7: 1.000 ECG, 0 ECG và 0 bệnh nhân đã thấy, 610 ECG giữ từ bộ cũ. Theo nhãn split: 302 held-out, 275 dev, 423 bù từ fold 10 ngoài tập gốc;
      - 423 ECG bù đều có siêu lớp và ≥ 1 trường số đo hợp lệ (trung bình 5,6/6), tức đạt điều kiện của tập gốc;
      - siêu lớp của E7: NORM 260 → 360, MI 216 → 211, STTC 213 → 188, CD 197 → 177, HYP 113 → 64. Phần bù lấy ngẫu nhiên từ fold 10, nên giống phân bố của fold 10 hơn tập gốc (vốn cân bằng theo siêu lớp). Báo cáo kết quả E7 theo từng siêu lớp;
      - E9: 100 ECG held-out, 20 mỗi siêu lớp, 23 giữ từ bộ cũ;
      - dev, held-out, E8, MIMIC không đổi (sha256 trùng bản đã commit).
    - Hạn chế còn lại:
      - mô hình đã học báo cáo PTB-XL của fold 1–8, nên quen văn phong và phân bố nhãn của PTB-XL;
      - ECG không thuộc phần train của ECG-QA có thể khác phần còn lại của fold 10 ở những đặc điểm chưa đo;
      - chỉ kiểm được dữ liệu huấn luyện đã công bố.
    - Hoàn tác: đặt `e7.exclude_seen_by_generators: null` rồi chạy lại `python scripts/03_make_splits.py`. Code tất định, cho lại đúng bộ chia ban đầu.
25. **Lỗi số đo: ba luật theo văn bản AHA** (`configs/consistency.yaml`: `measurement_exclude_codes.QRS`, `measurement_min_age_exclusive`, `mimic_measurement_exclude_keywords.QRS`; `too_young_for_thresholds` trong `src/ecgmeta/ecgerr/consistency.py`; `_detail` trong `src/ecgmeta/ecgerr/levels.py`). **Đã làm trong code (thầy duyệt 06/12/2026).**
    - Không đổi ngưỡng nào. Ba luật áp đúng quy tắc sẵn có của kế hoạch ("chỉ chọn ECG mà báo cáo không có phát biểu phụ thuộc số bị đổi", mục 5.2) và đúng phạm vi văn bản nguồn ghi ở mục 4 (điểm 6, 8, 9).
    - (a) Không đổi QRS trên ECG có LAFB hay LPFB. Tiêu chí 4 của hai block này là "QRS duration less than 120 ms" (phần III tr. e237). Với MIMIC, thêm từ khóa "fascicular block", "hemiblock", "lafb", "lpfb".
    - (b) Không sinh lỗi số đo trên ECG của người ≤ 16 tuổi, vì các mốc là của người lớn (phần III tr. e236, e237; phần IV tr. e246). Bản ghi không có tuổi không bị loại: bản ghi MIMIC không mang tuổi, và MIMIC-IV đã loại người dưới 18 tuổi ở lần khám đầu.
    - (c) Cờ `crosses_threshold_sex` của phân tích phụ QTc để trống khi không rõ giới (trước đây dùng mốc nam).
    - Ảnh hưởng:
      - dev/held-out có 3 ECG ≤ 16 tuổi, và 104 ECG có LAFB/LPFB từng đủ điều kiện đổi QRS (51 dev, 53 held-out);
      - kho cặp của pilot cũ có 63 lỗi QRS trên ECG LAFB/LPFB (29 ở mức L2) và 14 lỗi số đo trên ECG ≤ 16 tuổi; 3 bộ ba L2 loại đầu đã vào pilot.
    - Pilot chạy lại ngày 06/12; bản cũ lưu ở `ecgerr/archive/20261206-120808/`. Bản mới không còn bộ ba nào thuộc hai trường hợp trên. Tỷ lệ giữ lại của kiểm tra A vẫn 100% ở mọi ô template / ngân hàng câu.
    - Tắt từng luật: bỏ LAFB, LPFB khỏi `measurement_exclude_codes.QRS`; đặt `measurement_min_age_exclusive: null`.

26. **ECG-R1: phần được chấm là báo cáo** (`report_part` trong `configs/models.yaml`; `report_text` trong `src/ecgmeta/generation/run_generators.py`). **Chọn phần sau `</think>` (thầy duyệt 06/12/2026).**
    - Đầu ra của ECG-R1 gồm khối `<think>` (6 bước suy luận), một đoạn tóm tắt và nhãn trong `<answer>`. Tác giả chấm toàn bộ chuỗi này. PULSE và GEM chỉ viết văn xuôi.
    - Đề xuất: báo cáo = phần sau `</think>` (tóm tắt + nhãn, bỏ thẻ `<answer>`), để ba mô hình được so trên cùng loại văn bản và để metric chữ không bị khối suy luận kéo điểm. Toàn bộ đầu ra vẫn lưu trong log thô và cột `text_full`.
    - Đầu ra không đóng `</think>` (vòng lặp chạm `max_new_tokens`) không có báo cáo: ghi vào `outputs/generation/reports_unusable.csv`, không chấm, không bỏ âm thầm.
    - Phương án khác: `report_part: full` (đúng giao thức của tác giả).

27. **Đầu vào của mô hình sinh báo cáo** (`src/ecgmeta/generation/inputs.py`; `render_profiles`, `inputs` trong `configs/models.yaml`; wrapper ở `scripts/generators/`):
    - Mỗi mô hình nhận ảnh vẽ bằng công cụ vẽ của chính nó, không phải ảnh của dự án:
      - PULSE: ECG-image-kit v1.0.0 (27b90f5), 3x4 + dải lead II, không header. Repo PULSE không công bố cách vẽ (issue #9 chưa trả lời), đây là "ảnh chuẩn" theo phụ lục C của bài. Vẽ 100 dpi (1100x850) vì ảnh ECGBench rộng 800–1200 px.
      - GEM và ECG-R1: bộ vẽ trong repo GEM (c8a580f), đúng lệnh `gen_ecg.sh` của tác giả: 12x1, 200 dpi, không header. ECG-R1 không có script vẽ; ảnh grounding lúc huấn luyện là ảnh của bộ vẽ này.
      - Không in header vì header lộ nhịp tim, khoảng, trục, tuổi, giới và phá điều kiện tín hiệu 0.
    - GEM và ECG-R1 đọc thêm bản ghi WFDB 500 Hz (records500), đúng như tác giả đưa vào.
    - Thứ tự chuyển đạo: đưa bản ghi PTB-XL đúng thứ tự gốc (I, II, III, aVR, aVL, aVF, V1–V6). `load_ecg` của ECG-R1 không sắp lại chuyển đạo, trong khi bản ghi MIMIC-IV dùng khi huấn luyện để aVF trước aVL. Giữ nguyên vì đó là cách mã của tác giả đọc mọi bản ghi; ghi là hạn chế (thầy duyệt 06/12/2026).
    - Bộ vẽ của GEM chạy với matplotlib 3.9.4, đúng phiên bản ghi trong ảnh huấn luyện và ảnh test của GEM/ECG-R1 (`venv-render-gem`).
    - Bộ vẽ của GEM chia việc cho `Pool()` theo số CPU, nên độ xám nét đổi theo máy. Vì vậy ảnh chỉ vẽ một lần, lưu lại cùng sha256 trong `index.csv`; mọi lượt chạy dùng đúng các tệp đó, không vẽ lại.
    - Checkpoint GEM công khai là bản khởi tạo từ LLaVA (`gem-llava-v1.6-vicuna-7b`); khi so với bài, dùng các dòng "SFT LLaVA".
    - Tín hiệu 0: một bản ghi 0 duy nhất (12 x 5000, 500 Hz, fmt 16, 1000/mV) và một ảnh của nó cho mọi ECG. Vẽ riêng từng ECG chỉ thêm khác biệt ngẫu nhiên (font, độ xám nét), không thêm thông tin.
    - ECG bệnh nhân khác: đúng ảnh và bản ghi của điều kiện thật của ECG đối tác (splits/e7_swap.csv là một hoán vị của 1.000 ECG E7).
    - Đầu vào giống hệt (cùng mô hình, revision, commit mã, cài đặt sinh và sha256 của từng đầu vào mô hình đọc) chỉ gọi mô hình một lần; các mục còn lại ghi lại báo cáo đó kèm `reused_from` (`run_generators.input_id`). Giải mã tham lam nên chạy lại cho cùng kết quả. Mỗi mô hình vì vậy cần khoảng 1.001 lượt cho E7 thay vì 3.000.
    - Wrapper gọi đúng điểm vào của tác giả: `model_ecg_resume.py` (PULSE, GEM) và `swift infer` với bản ms-swift đã sửa trong repo ECG-R1. Khác biệt duy nhất: PULSE nạp mô hình một lần và ghi từng báo cáo ngay khi xong; ECG-R1 chạy một tiến trình, lô 8, fp16 trên T4 (bf16 trên L4/A100). Mọi cài đặt ghi vào `<lô>/<mô hình>_env.json`.
    - Mọi điều kiện của một mô hình chạy trên cùng loại GPU và cùng môi trường, vì fp16, kernel và kích thước lô có thể đổi văn bản tham lam.

28. **C⁻ không được tự mâu thuẫn ngoài lỗi đã cài; L0 theo đúng Bảng 14** (rà đề cương 06/12, mục ECGE-01, 02, 09). Ba chỗ code lệch chữ của đề cương mục 6.1:
    - **Lỗi số đo trên ECG có NORM.** Dòng 360 của đề cương: chọn ECG mà báo cáo không có phát biểu nào phụ thuộc vào số bị đổi. Câu "Normal ECG" phụ thuộc mọi số đo. Code cũ vẫn cho đổi số trên ECG NORM, nên 438/1.766 (24,8 %) cặp L2 của kho pilot có C⁻ dạng "Normal ECG … PR 206 ms". Nay NORM nằm trong `measurement_exclude_codes` của mọi trường, áp cho cả L1 lẫn L2 để hai nhóm cặp cùng thành phần ECG. Phía MIMIC dùng biểu thức `(?<!ab)normal (ecg|ekg|electrocardiogram)` và `within normal limits` (`mimic_measurement_exclude_patterns_all`). Sau khi loại, kho cặp toàn pool vẫn có 900 / 900 / 900 / 850 cặp L1+L2 cho trục / nhịp tim / khoảng / QTc, trên mức 800 cặp mỗi loại.
    - **Bảng luật nhất quán còn hở.** Dòng 363: đổi sang AFIB thì bỏ khoảng PR và mô tả sóng P. Code cũ chỉ bỏ PR và nhịp xoang, nên có C⁻ "rung nhĩ" kèm 1AVB, LPR, lớn nhĩ, PAC, WPW hoặc "Normal ECG" (773 biến thể giữ NORM, 362 giữ mã phụ thuộc sóng P/PR). Sửa:
      - AFIB/AFLT bỏ thêm 1AVB, LPR, WPW (dựa trên khoảng PR) và LAO/LAE, RAO/RAE, PAC (mô tả sóng P);
      - CLBBB bỏ LAFB/LPFB (PTB-XL: 0/536 ECG CLBBB có LAFB; CRBBB kèm LAFB là block hai phân nhánh, có thật, nên giữ);
      - 3AVB bỏ LPR;
      - thêm mã nào trong `norm_incompatible` thì bỏ NORM. Danh sách lấy theo tần suất đồng xuất hiện với NORM trong PTB-XL 1.0.3 (dưới 8 %). SBRAD, STACH, SARRH, IRBBB, LPR, PAC, PVC hay đi cùng NORM (17–55 %) nên không nằm trong danh sách;
      - không thêm 1AVB (bịa hay mâu thuẫn nội tại) lên ECG có AFIB, AFLT, 2AVB hay 3AVB (`never_add_with`).
      Phép "mâu thuẫn nội tại" nay cũng áp luật nhất quán, trừ đúng trường nó cố ý giữ (ví dụ AFIB vẫn giữ PR nhưng bỏ LAO/LAE; CLBBB giữ QRS hẹp nhưng bỏ LAFB). Trước sửa này, kho cặp pilot còn 55 C⁻ loại này mang thêm mâu thuẫn AF với mã sóng P/PR và 42 C⁻ CLBBB kèm LAFB/LPFB.
    - **L0 phải không đổi phía so với ngưỡng.** Bảng 14: L0 là "không quá dung sai đo và không đổi phía so với ngưỡng"; L2 là mọi thay đổi đổi phía. `classify_change` cũ xét dung sai trước, nên QTc 490 → 510, PR 196 → 204, QRS 116 → 124 bị xếp L0 và bị bỏ qua trong Struct-Rule, agent 3 của ECGJudge và phần chấm tự động E9. Nay xét đổi phía trước (L2), rồi mới xét dung sai (L0), còn lại là L1. Bộ sinh ECGErr không đổi, vì `generate_field` vốn cấm đổi phía ở L0.
    - Pilot chạy lại trên ECG dev sau các sửa này; bản cũ lưu ở `ecgerr/archive/`.
    - Tắt từng luật: bỏ NORM khỏi `measurement_exclude_codes`; để trống `norm_incompatible`; xóa các mã thêm trong `on_add`; đảo lại thứ tự hai phép kiểm trong `classify_change`.

29. **Bỏ sót (`omission`) chỉ xóa mã thiếu máu, nhồi máu** (`configs/taxonomy.yaml` transforms.omission; `errors.omission`, `errors.omission_pool`; rà đề cương ECGE-06).
    - Mã chính gồm 9 mã MI (IMI, AMI, ASMI, ALMI, ILMI, LMI, IPLMI, IPMI, PMI), 7 mã thiếu máu cục bộ (ISC_, ISCAL, ISCIN, ISCIL, ISCAS, ISCLA, ISCAN) và 5 mã tổn thương (INJAS, INJAL, INJIN, INJLA, INJIL). ECG không có mã nào trong số này thì không có lỗi bỏ sót.
    - Mã phụ (LVH, RVH, CLBBB, CRBBB, 1AVB, LAFB, AFIB) chỉ dùng khi cả loại có ít hơn 500 biến thể từ mã chính; không xét theo từng ECG. Với pool PTB-XL, nhánh này gần như chắc chắn không chạy.
    - Mỗi bộ ba ghi `code_group` và `omission_tier` trong `error_detail`. Bộ ba từ mã phụ phải được báo riêng và có mức significant (`secondary_severity: significant`) (thầy duyệt 06/12/2026).
    - Bản cũ cho mọi ECG không có mã MI rơi sang mã phụ, nên gần nửa số lỗi bỏ sót xóa LVH, 1AVB, BBB… mà vẫn gán critical. Pilot phải chạy lại.
    - **Đã chốt (thầy duyệt 06/12/2026):** mã chính là MI, thiếu máu, tổn thương; mã ngoài nhóm chỉ dùng khi cả loại thiếu ECG, và các bộ ba đó có mức significant.
30. **Struct-Rule gần trần nhờ cấu tạo** (rà đề cương METR-05; ghi chú ở `struct_rule.py`, `e6.py`). Struct-Rule dùng cùng regex số đo và cùng hàm `contradictions()` với bộ kiểm tra A và bộ sinh. Vì vậy trên 4 loại lỗi số đo và loại contradiction, nó gần trần ở cả ba cách hiện thực hóa, không chỉ ở template. Bộ B (phần chẩn đoán của Struct-Rule) đã học trên ECG nguồn của ngân hàng câu (quyết định 5).
    - **Đã chốt (thầy duyệt 06/12/2026):** giữ nguyên; ghi kết quả Struct-Rule trên 5 loại này (interval, qtc, axis, hr, contradiction) là mức trần ở mọi phần, và báo thêm H7a / H7b khi bỏ 5 loại đó (`e6.h7_sensitivity`, bảng `E6_H7_sensitivity`; danh sách ở `struct_rule_ceiling_types`).
31. **E5 rút gọn, phía phân tích** (quyết định ngân sách 06/12/2026, mục 16): backbone chính chạy 3 lần; các backbone khác chỉ chạy run0; MedGemma 27B chỉ chấm tập con 2.000 bộ ba của eval5000 (`e5.medgemma_subset` trong `configs/experiments.yaml`, file `splits/e5_medgemma.csv`) cộng `dev_tuning.csv` (để tính δ). Các backbone chỉ so với nhau trên những bộ ba mà mọi backbone đều đã chấm ở run0 (dòng `basis = common`). Krippendorff α chỉ tính cho backbone chính.
    - E9 / H5: mỗi backbone E5 chấm thêm 300 báo cáo E9 (tập e7, điều kiện `real`, ECG trong `splits/e9.csv`) ở run0, ghi vào cùng thư mục `outputs/raw/<rubric>/<backbone>/run0` với phần E5 (`11_run_metric.py --subset e9`; `gpu_queue_B.sh` chạy ngay sau E5 của backbone đó, trong cùng phiên).
    - Bảng điểm chỉ đọc cấu hình mới nhất của một thư mục (quyết định 16). Phần E9 và phần E5 của một backbone phải chấm bằng cùng mã chấm điểm, nếu không một trong hai phần bị ẩn. Code in cảnh báo khi có cấu hình bị ẩn (`load_scores`).
32. **MedGemma 27B nén 4-bit bằng bitsandbytes NF4 lúc nạp**, không phải AWQ / GPTQ như đề cương L496. Lý do: không có bản 4-bit chính thức. Hệ quả: hiệu D_p giữa MedGemma và Qwen3-30B-A3B (GPTQ) lẫn cả khác biệt về cách nén; ghi vào phần hạn chế của so sánh y khoa với tổng quát. Bảng T3 ghi rõ cách nén.
33. **E9: nhãn sang mức nghiêm trọng, và phân xử**.
    - Ánh xạ: bo_sot → omission, sai_vung → mi_location, sai_muc → avb_grade, bịa → fabrication. bo_sot và bịa lấy mức theo taxonomy (Bảng 13); sai_muc, sai_vung theo dòng dưới. Số đo chấm tự động theo L1/L2. Bỏ sót NORM không tính lỗi (quyết định 2).
    - **Đã chốt (thầy duyệt 06/12/2026):** sai_muc = significant với mọi họ mã; sai_vung = significant khi mã là mã MI (`code_groups.mi`), minor với mã khác (`e9.label_severity`).
    - Phân xử: bất đồng giữa hai người gán nhãn được giải quyết bởi bác sĩ tim mạch nếu mời được, nếu không thì bằng thảo luận có ghi biên bản. Nhãn chốt ghi vào `annotations/E9_annotation_resolved.csv` và thay nhãn của người thứ nhất. κ vẫn tính trên nhãn trước phân xử.
34. **Ngoại lệ họ mô hình `FAM-EXC-GREEN`** (rà đề cương ECGE-05, METR-07; `family_rule.exceptions` trong `configs/models.yaml`; `guard.check_family_separation`, gọi trong `07b_rewrite.py`).
    - Đề cương đòi mô hình viết lại khác họ với mọi judge. GREEN là LLM-judge trong Bảng 15, chạy trên RadLlama2-7b (nền Llama 2), cùng họ Llama với mô hình viết lại chính Llama-3.1. CRIMSON (medgemma-4b) cùng họ Gemma với MedGemma 27B, không trùng mô hình viết lại.
    - Giữ Llama-3.1 làm mô hình viết lại chính theo ngoại lệ này. GREEN trên phần LLM được báo tách theo mô hình viết lại; tập con Mistral là phép so sạch.
    - **Đã chốt (thầy duyệt 06/12/2026):** giữ Llama với ngoại lệ đã ghi. Điểm GREEN trên phần LLM chỉ để mô tả: ô có vai trò "mô tả", không vào họ 1, không làm phép kiểm thứ hai, không vào dòng gộp quyết định H2 (E3) và H8 (E9) (`common.EXCLUDED_FROM_CONCLUSIONS`).
35. **Phiên bản tham chiếu thứ ba: báo cáo gốc PTB-XL** (rà đề cương DATA-07).
    - Đề cương (mục 7.1 "Tập dữ liệu làm việc", L427) ghi ba phiên bản tham chiếu cho mỗi ECG: template (chuẩn chính), ngân hàng câu thật, và báo cáo gốc PTB-XL (phân tích phụ). Code chỉ dựng hai phiên bản đầu cho pool. Báo cáo gốc chỉ dùng ở E8, làm R_de (quyết định 10).
    - Lý do có thể bỏ phiên bản thứ ba:
      - phần lớn báo cáo gốc không phải tiếng Anh. Đề cương ghi "khoảng 71% tiếng Đức và 28% tiếng Anh" theo draft, chưa đối chiếu. Số đo của repo thấp hơn: 41,6% tiếng Đức trên toàn PTB-XL, 30,6% tiếng Đức và 39,9% tiếng Anh ở fold 9–10; nhóm "khác" còn chứa một phần tiếng Đức (mục 15, kiểm tra 2);
      - cột `report` bị cắt ở 255 ký tự: 535 báo cáo dài đúng 255 ký tự và dừng giữa câu (quyết định 18).
    - **Đã chốt (thầy duyệt 06/12/2026):** bỏ phiên bản thứ ba; E8 đã phủ phần này. Ghi một dòng ở mục 16.
36. **Ba danh sách tập con được rút sau tag `rules-frozen`** (`splits/eval5000.csv`, `splits/dev_tuning.csv`, `splits/e5_medgemma.csv`; nhóm quyết ngày 06/12/2026).
    - Lý do: `eval5000.csv` rút từ `ecgerr/triples.parquet`, mà file này chỉ có sau khi sinh đủ ECGErr held-out, kể cả phần LLM viết lại (GPU). Đòi có danh sách trước tag thì tag phải chờ GPU.
    - Cách rút đã khóa ở tag: code (`splits.make_eval_set`, `make_dev_tuning_set`, `11_run_metric.py --write-medgemma-subset`), seed (`seeds.e5_sample`, `seeds.e5_medgemma`) và cỡ (`eval_set`, `dev_tuning`). Chỉ dùng ID và tầng (loại lỗi × cách hiện thực hóa), không đọc điểm metric nào.
    - Bảo vệ: guard cho thêm file mới vào `splits/` nhưng không cho sửa file đã khóa. `splits._save_derived` không ghi đè một danh sách đã có bằng một lần rút khác. `11_run_metric.py` từ chối `e5_medgemma.csv` không khớp lần rút lại từ `eval5000.csv`. Ba file phải được commit trước stage held-out đầu tiên (preflight kiểm).
    - `04_freeze_rules.py` chỉ cảnh báo khi thiếu ba file này; các split gốc (dev, held-out, E7, E9) vẫn chặn.

## 15. Kết quả 3 kiểm tra dữ liệu (04/12)

Sinh bằng `python scripts/02_data_checks.py` ngày 04/12. Bảng gốc nằm ở `outputs/tables/check*.csv`.

**Kiểm tra 1: PTB-XL+ có đủ số đo không** (fold 9–10, n = 4.381 ECG, 12SL vs Uni-G, dung sai mục 5):

| Trường | % có giá trị 12SL | % có giá trị Uni-G | % khớp trong dung sai (trên tất cả / trên ECG có cả hai) | Chênh lệch trung vị | Quyết định |
|---|---|---|---|---|---|
| HR | 100 | 100 | 99,0 / 99,0 | 0 bpm | giữ |
| PR | 90,9 | 99,9 | 72,6 / 79,8 | 4 ms | giữ |
| QRS | 100 | 99,9 | 92,7 / 92,8 | 4 ms | giữ |
| QT | 100 | 100 | 94,2 / 94,2 | 6 ms | giữ |
| QTc | 100 | 100 | 92,3 / 92,3 | 6 ms | giữ |
| Trục | 99,5 | 100 | 97,7 / 98,2 | 1° | giữ |

Quy tắc: trường nào có < 70% ECG khớp thì bỏ khỏi E4, hoặc chỉ dùng một thuật toán và nêu trong phần hạn chế. Cả 6 trường đều đạt. PR thấp nhất (72,6%) vì 12SL thiếu PR ở 398 ECG (9,1%). Trong số đó 72,9% là AFIB/AFLT, tức không có sóng P, và 10,6% là ECG tạo nhịp.

**MIMIC-IV-ECG** (800.035 bản ghi): % tính được HR 99,8, PR 84,3, QRS 99,8, QT 99,8, QTc 99,8, trục 99,4. Báo cáo máy không rỗng ở 100% bản ghi. Mọi trường đều tính được, nên làm E4-MIMIC cho cả 5 trường.

**Kiểm tra 2: ngôn ngữ của cột `report`** (langdetect, seed 0, trên báo cáo đã bỏ ghi chú "Edit:", quyết định 18):

| Tập | n | % tiếng Đức | % tiếng Anh | % khác |
|---|---|---|---|---|
| Toàn PTB-XL | 21.799 | 41,6 | 37,2 | 21,2 |
| Fold 9–10 | 4.381 | 30,6 | 39,9 | 29,5 |

- Số thật khác với con số ~71% Đức / 28% Anh của đề cương.
- Nhóm "khác" gồm hai phần, nên tỷ lệ tiếng Đức thật cao hơn 41,7%:
  - báo cáo tiếng Thụy Điển thật, ví dụ "sinusrytm vänster el-axel inget säkert patologiskt"; langdetect gán chúng là sv hoặc no;
  - báo cáo tiếng Đức ngắn bị đoán nhầm, ví dụ "sinusrhythmus normales ekg" thành et.
- Ngân hàng câu và nguồn (i) của bộ B chỉ lấy báo cáo có `lang = en` với xác suất ≥ 0,9, nên sai số của langdetect chỉ làm mất câu, không làm lọt câu tiếng Đức.

**Cầu nối SNOMED 12SL → SCP** (fold 1–8; mục 14, quyết định 17; bảng `outputs/tables/check_snomed_bridge.csv`):

| Loại mã 12SL | Số mã | % lần xuất hiện |
|---|---|---|
| Có nhãn SCP | 55 | 49,4 |
| Không có mã SCP tương ứng (vd "Abnormal ECG", "Left axis deviation") | 36 | 19,3 |
| Từ nối / mức chắc chắn | 10 | 9,5 |
| Chưa biết (hòa, ánh xạ sai, không SNOMED id) | 61 | 21,8 |

Kết quả cho nguồn (ii) của bộ B: 990 mẫu (text, nhãn) khác nhau trên fold 1–8. 42.368 phát biểu gán được nhãn, 14.426 phát biểu bị bỏ. Trong 55 mã có nhãn, 76,4% khớp đúng một mã với bộ kiểm tra A; phép so này chỉ để kiểm tra, nhãn không lấy từ A. Trước khi bổ sung từ điển ngày 04/12 (xem `LOG.md`), con số này là 72,7%.

**Kiểm tra 3: fold 10 có sạch với ba mô hình sinh báo cáo không:**

| Mô hình | Dữ liệu huấn luyện (trích dẫn) | Trang / mục | Đã thấy fold 10? | Định dạng đầu vào | Script vẽ ảnh |
|---|---|---|---|---|---|
| PULSE-7B (`PULSE-ECG/PULSE-7B`) | ECGInstruct: "we collect ECG data from four different sources … PTB-XL …; MIMIC-IV-ECG …; CODE-15% …; ECG-QA …, constructed based on PTB-XL". Bài không nói dùng fold nào | arXiv 2410.19008v1 §2.3, §2.4, phụ lục D bảng A1. Benchmark báo cáo §3.1: "500 randomly selected reports from the test set of PTB-XL" (cả 500 đều thuộc fold 10) | **Có**: 816 ECG, chỉ ở dạng hỏi–đáp / phân loại sinh từ nhãn; không có báo cáo nào của fold 9–10 | Chỉ ảnh | Không có trong repo (bài: ECG-image-kit, phụ lục C) |
| GEM (`LANSG/GEM`) | "The training of GEM involves two datasets: the ECG-Instruct data from PULSE …, and our generated ECG-Grounding data" (30k, chỉ MIMIC-IV-ECG) | arXiv 2503.06073v2 §4.1. Đánh giá §4.2: PTB-XL 2.041 mẫu, đều thuộc fold 10, bài gọi là "out-domain" | **Có**: cùng 816 ECG, ở dạng ảnh và tín hiệu | Ảnh + tín hiệu 12×5000 (cần cả hai) | `gem_generation/ecg-image-generator/gen_ecg.sh` (12×1, 200 dpi) |
| ECG-R1-8B (`PKUDigitalHealth/ECG-R1-8B-RL`) | "We define [the SFT set] as the union of our ECG Protocol-Guided Grounding CoT and ECGInstruct" (CoT 30k từ MIMIC-IV-ECG; RL trên 3.948 mẫu MIMIC) | arXiv 2602.04279v3 §3.1, §2.2 | **Có**: cùng 816 ECG | Ảnh và/hoặc tín hiệu 12×5000 | Không có trong repo |

Cách xác định (kiểm 04/12, tính lại 06/12):
- Không bài nào nói fold. Fold lấy bằng cách ghép ID PTB-XL trong dữ liệu huấn luyện đã công bố với cột `strat_fold` của `ptbxl_database.csv`.
  - Nguồn: `ECGInstruct.json` của `PULSE-ECG/ECGInstruct` @ `264a7a39`. File huấn luyện của GEM (`ECG_Grounding_30k.json`) và ECG-R1 (`train_set/ECGInstruct.jsonl`) chứa đúng cùng tập ID PTB-XL.
  - Script: `scripts/02b_ecginstruct_overlap.py`. Danh sách: `annotations/provenance/ecginstruct_ptbxl_ids.csv`.
- Vì sao fold 10 lọt vào: ECG-QA chia train/test theo bệnh nhân (8:2), không theo fold PTB-XL (arXiv 2306.15681 §3). ECGInstruct lấy phần train của ECG-QA.
- Cả ba mô hình (giấy phép Apache-2.0) dùng kiến trúc riêng mà vLLM không nạp được. Phải chạy bằng mã suy luận gốc của từng repo (`configs/models.yaml`, `adapter: command`).
- Kế hoạch (Kiểm tra 3) ghi: "Nếu một mô hình đã thấy fold 10, ghi rõ trong hạn chế và cân nhắc thay mô hình (đề cương mục 10 gợi ý MedGemma)". Cách xử lý đề xuất ở quyết định 24.

## 16. Sai lệch so với kế hoạch

Mọi thay đổi sau tag `rules-frozen` được ghi ở đây. Mỗi dòng ghi ngày, nội dung thay đổi, lý do, và ảnh hưởng tới kết quả nào. Ghi cả số đo tốc độ của mốc kiểm soát 08/12 và quyết định xếp lại hàng đợi GPU.

Các dòng ghi trước tag là những chỗ đã biết sẽ lệch đề cương hoặc lệch lịch. Thầy đã duyệt các dòng này (thầy duyệt 06/12/2026).

| Ngày | Thay đổi | Lý do | Ảnh hưởng |
|---|---|---|---|
| 06/12/2026 | Mốc cố định quy tắc lùi từ 04/12 sang ngày gắn tag, dự kiến 07/12/2026. | Rà lại đề cương, sửa ECGErr (taxonomy theo Bảng 13, quyết định 24–29), sửa phần kiểm định (mục 9) và các sửa khác ghi ở LOG.md 05–06/12. | Chưa có điểm nào trên ECG held-out. Ngày cố định thật (ngày gắn tag) ghi vào phần Methods. Mốc mới là ngày gắn tag (thầy duyệt 06/12/2026). |
| 06/12/2026 | E5 rút gọn vì ngân sách GPU (quyết định của nhóm 06/12): backbone chính 3 lần chạy, backbone khác 1 lần, MedGemma chỉ trên 2.000 bộ ba (quyết định 31). | Ngân sách GPU (Colab / Kaggle, `docs/COLAB_KAGGLE.md`). Đây là bước 2 của kế hoạch dự phòng (mục 1) dùng trước bước 1. | Krippendorff α chỉ cho backbone chính; so backbone trên bộ ba chung; MedGemma có CI rộng hơn. Thầy đồng ý (thầy duyệt 06/12/2026). |
| 06/12/2026 | Ngân hàng câu dùng câu template ngay tại vị trí lỗi cho avb_grade, phần lớn negation, interval, qtc, axis, hr, và các mức chắc chắn không có câu ngân hàng. | Ngân hàng chỉ còn 70 câu / 35 mã (quyết định 19), không có câu cho 1AVB / 2AVB / 3AVB, câu phủ định hay câu số đo. | Với các loại này, "đúng cả trên ngân hàng câu" (đề cương L329) không phải phép kiểm thật: bảng ghi "bank = template tại vị trí lỗi". Phần LLM thay vai kiểm tra lại cho các loại này (thầy duyệt 06/12/2026): `E2_detection` có cột `second_check`, `holds_template_and_second_check`; H1 và hình F2 đọc phép kiểm này. |
| 06/12/2026 | F1-ECGBERT tái tạo là một encoder, một đầu đa nhãn trên hợp 4 nhóm nhãn, có học báo cáo template (đề cương L383: bốn bộ phân loại). | Dùng chung khung huấn luyện với bộ B; không có trọng số gốc. | Kết quả trên phần template đọc như mức trần (quyết định 6, 30). |
| 06/12/2026 | Bỏ phiên bản tham chiếu thứ ba (báo cáo gốc PTB-XL làm R cho pool; đề cương L427, quyết định 35). | Báo cáo gốc phần lớn không phải tiếng Anh (khoảng 71% tiếng Đức theo đề cương; mục 15, kiểm tra 2) và cột `report` bị cắt ở 255 ký tự (quyết định 18). | Không có phân tích phụ với R gốc; E8 (tham chiếu Đức–Anh) phủ phần này (thầy duyệt 06/12/2026). |
| 06/12/2026 | Hình theo TABLE 22: F1 (sơ đồ quy trình và ECGJudge) vẽ tay; F3 = tỷ lệ phát hiện theo \|Δ\|/dung sai, tách L0/L1/L2; F4 = mức tụt điểm theo mức nghiêm trọng, ghi τb; F5 có số lần gọi mỗi báo cáo. Hình cũ chuyển sang phụ lục: S1 (tỷ lệ giữ lại), S3 (chênh lệch ngưỡng), S4 (τb và vi phạm đơn điệu). | Bản trước không khớp nội dung TABLE 22. | Chỉ đổi cách trình bày. |
| 07/12/2026 | Tái cố định, tag `rules-frozen-20261207`: sửa `prompts/rewrite.txt` (prompt LLM viết lại). Bản mới cho đổi thứ tự câu, cách nối câu và viết tắt chuẩn, nhưng bắt giữ nguyên thuật ngữ chẩn đoán, từ chỉ mức chắc chắn, phủ định dạng "No X", và số đo dạng "tên số đơn vị"; cấm thêm phát hiện, câu bình thường hay câu giải thích; có một ví dụ (soạn tay, không lấy từ ECG nào). Mỗi bản viết lại mang `prompt_hash`; bản của prompt cũ không bao giờ được ghép vào bộ ba. | Chạy thử pilot trên ECG dev (07/12, Kaggle, Llama-3.1-8B + Mistral-7B): bộ kiểm tra A chỉ giữ 0–8% bộ ba LLM mỗi ô (template, ngân hàng câu: 100%). Lý do chính: LLM viết văn xuôi tự do (số đo dạng "leftward QRS axis of -58 degrees", phủ định dạng "ST segments are not elevated"), tự thêm chẩn đoán (205 lần) và đổi mức chắc chắn (92 lần). Kế hoạch mục 5.7: ô < 80% thì sửa prompt trên dev rồi chạy lại trước khi mở rộng. | Chỉ phần LLM của ECGErr. Chưa có bộ ba LLM held-out nào, chưa có metric nào chạy. Bộ kiểm tra A, luật nhất quán và mọi ngưỡng không đổi. Phần LLM gần với câu chữ chuẩn hơn bản cũ; điều này ghi vào phần hạn chế của phép kiểm thứ hai (H1, E2). |
