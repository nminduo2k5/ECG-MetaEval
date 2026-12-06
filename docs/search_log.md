# Nhật ký tìm tài liệu

File này ghi lại các đợt tìm tài liệu, để phụ lục của bài dẫn được quy trình (rà đề cương CRIT-01). File nằm ở `docs/` vì thư mục `refs/` không đưa vào git.

Đề cương (bản 19/11/2026, mục 4, "Quy trình tìm kiếm được công bố") yêu cầu:

- câu "chưa có công trình nào" phải dựa trên một quy trình ghi đầy đủ trong phụ lục;
- nguồn: arXiv, medRxiv, OpenReview, ACL Anthology, PubMed, MICCAI, PhysioNet;
- với mỗi đợt, ghi nguồn, từ khóa, ngày tìm và tiêu chí loại.

Chỗ nào ghi "chưa biết" là repo và đề cương không có thông tin đó. Không điền bằng phỏng đoán.

## 1. Các đợt đã có (theo đề cương)

| Đợt | Ngày | Nguồn | Từ khóa | Tiêu chí loại | Kết quả |
|---|---|---|---|---|---|
| 1 | Trước 13/11/2026; ngày cụ thể chưa biết | Chưa biết | Chưa biết | Chưa biết | Draft ghi nhận. Chi tiết chưa biết |
| 2 | Trước 13/11/2026; ngày cụ thể chưa biết | Chưa biết | Chưa biết | Chưa biết | Draft ghi nhận. Chi tiết chưa biết |
| 3 | 19/11/2026 | Tìm kiếm web tổng quát. Chưa truy vấn riêng từng cơ sở dữ liệu | Sáu nhóm: ECG report generation evaluation metric; meta-evaluation; error injection; perturbed reports; LLM-as-a-judge ECG; hallucination benchmark ECG | Chưa ghi | Chưa thấy công trình nào cài lỗi có kiểm soát vào văn bản báo cáo ECG để kiểm định chéo các metric (đề cương mục 4) |

Nguồn của từng dòng:

- Đợt 1 và 2: đề cương mục 4 chỉ ghi "Hai đợt đầu do draft ghi nhận, trước ngày 13/11/2026".
- Đợt 3: đề cương mục 4. Danh sách tài liệu đã mở và đối chiếu ngày 19/11/2026 nằm ở mục 11 của đề cương. Mục 11 tách hai mức: nguồn đã mở và đối chiếu, và nguồn chỉ đọc tóm tắt hoặc lấy từ draft.
- Kết luận "chưa thấy công trình nào" là của ngày 19/11/2026, qua ba đợt (đề cương mục 4, đoạn đầu).

Repo không có ghi nhận nào khác về một đợt tìm tài liệu sau 19/11/2026 (kiểm LOG.md, RULES.md và git log ngày 06/12/2026). Các lần tìm trong repo là tìm mã nguồn, prompt gốc và văn bản chuẩn, không phải rà công trình cạnh tranh:

- 04/12/2026: tìm prompt gốc của các rubric (`prompts/rubrics/original/SOURCES.md`; RULES.md mục 11);
- 06/12/2026: đối chiếu ngưỡng trên PDF văn bản AHA trong `refs/aha_ecg/` (RULES.md mục 4).

## 2. Rà công trình cạnh tranh mỗi tuần, đến 15/01/2027

Theo đề cương mục 3.6 ("rà soát lại hằng tuần") và mục 10 (rủi ro bị đi trước). Việc này có trong file kế hoạch, mục 11.

Nhóm cần theo dõi (bảng ở đề cương mục 3.6):

- Montreal Heart Institute: DeepECG-Tok;
- KAIST: ECG-Reasoning-Benchmark, ECG-QA;
- PKU: GEM, ECG-R1, UniECG;
- BUET: ECG-LENS;
- Rajpurkar lab: ReXErr, CRIMSON.

Dấu hiệu cần để ý (đề cương mục 10): bài mới trên arXiv hoặc medRxiv; dữ liệu DeepECG-Tok lên PhysioNet. Có bài mới thì báo thầy ngay và đẩy E1–E4 lên trước (file kế hoạch, mục 12). Nếu dấu hiệu rõ, đưa preprint lên sớm với E1–E4 (đề cương mục 10).

Mỗi lượt ghi một dòng. Đến 06/12/2026 chưa có lượt nào được ghi.

| Tuần bắt đầu | Ngày rà | Nguồn đã xem | Từ khóa | Bài mới tìm thấy | Có phải đối thủ? | Việc làm tiếp |
|---|---|---|---|---|---|---|
| 07/12/2026 | | | | | | |
| 14/12/2026 | | | | | | |
| 21/12/2026 | | | | | | |
| 28/12/2026 | | | | | | |
| 04/01/2027 | | | | | | |
| 11/01/2027 | (đợt cuối, mục 3) | | | | | |

## 3. Đợt cuối: tuần 11/01/2027

Theo đề cương mục 4 và mục 9 (bảng việc bổ sung, dòng "Rà soát tài liệu lần cuối"): chạy ngay trước preprint 15/01/2027 và truy vấn đủ từng nguồn.

| Nguồn | Ngày tìm | Chuỗi truy vấn | Số kết quả | Số giữ lại | Lý do loại |
|---|---|---|---|---|---|
| arXiv | | | | | |
| medRxiv | | | | | |
| OpenReview | | | | | |
| ACL Anthology | | | | | |
| PubMed | | | | | |
| MICCAI | | | | | |
| PhysioNet | | | | | |

Từ khóa: bắt đầu từ sáu nhóm của đợt 3. Từ khóa thêm (nếu có) ghi rõ ở đây trước khi chạy.

## 4. Việc mở

- Ngày, nguồn và từ khóa của đợt 1 và 2: chưa biết. Cần tìm trong draft cũ hoặc hỏi người viết draft.
- Tiêu chí loại: đề cương yêu cầu ghi nhưng chưa có. Nhóm cần viết trước đợt cuối.
- Đợt 3 chưa truy vấn riêng từng cơ sở dữ liệu. Đợt cuối phải làm việc này.
