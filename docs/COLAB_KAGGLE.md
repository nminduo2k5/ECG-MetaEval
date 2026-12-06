# Chạy phần GPU trên Colab / Kaggle

Tài liệu này hướng dẫn chạy mọi bước cần GPU của dự án trên Colab Pro+ và Kaggle, rồi đem kết quả về ổ H:.
Máy nhà không có GPU. Mọi việc CPU (dựng ECG-Err, dựng cặp, phân tích) vẫn làm ở nhà.

Mã liên quan:

| File | Việc |
|---|---|
| `scripts/pack_for_gpu.py` | Ở nhà: đóng git bundle + tar đầu vào của stage + `MANIFEST.json` (sha256 từng file, commit, tag) |
| `notebooks/run_on_gpu.ipynb` | Notebook mỏng: đọc secret, kiểm bundle, checkout đúng commit, gọi `notebook_main.py` |
| `scripts/notebook_main.py` | Trên GPU: kiểm sha256, giải nén (không ghi đè), kéo state cũ, cài môi trường, chạy stage, đẩy state định kỳ |
| `scripts/bootstrap_env.sh` | Cài venv bằng uv (ghim vLLM 0.32.0 / torch 2.13.0), venv riêng cho CRIMSON / GREEN / RaTEScore / bộ sinh |
| `scripts/run_stage.sh` | Mở phiên (`session-start`), chạy `preflight.py`, chạy lệnh của stage, đóng phiên |
| `scripts/preflight.py` | Kiểm trước khi tốn giờ GPU: cây git sạch, tag, profile, tổ hợp số học, quyền tải mô hình, đĩa, hạn giờ |
| `scripts/state_sync.sh` | Kéo / đẩy state bằng tay (Drive hoặc repo HF riêng tư) |
| `scripts/sync_home.py` | Ở nhà: kiểm từng phiên rồi mới chép kết quả vào `outputs/` |
| `scripts/bench_vllm.py` | Đo tốc độ judge trên cặp **dev** (không bao giờ đọc held-out) |
| `src/ecgmeta/stages.py` | Danh sách stage: lệnh, đầu vào, profile GPU, mô hình, tag cần có, giờ ước lượng |

Xem danh sách stage: `PYTHONPATH=src python -m ecgmeta.stages list`.

## 1. Ngân sách và lịch

- Colab Pro+ cộng **một** gói trả theo lượng (pay-as-you-go). Tổng khoảng **80-110 USD**. Con số chốt sau buổi đo tốc độ
  ngày **08/12** (stage `smoke`, xem mục 6).
- Kaggle: 30 giờ GPU / tuần (2×T4). Hạn mức đặt lại lúc **07:00 giờ Việt Nam** ngày **12/12** và **19/12**. Mỗi phiên
  Kaggle tối đa 12 giờ.
- A100: khoảng **170-205 giờ** cho kế hoạch đầy đủ. Kế hoạch E5 rút gọn (mục 8) cắt bớt phần lớn số giờ E5.
- Việc nào chạy được trên T4 thì đưa sang Kaggle (bộ sinh, train_b, rewrite, encoders_labels, RaTEScore) để giữ giờ
  A100 cho rubric, judge và E5.

| Stage | Profile được phép | Giờ ước lượng | Tag phải có |
|---|---|---|---|
| smoke | mọi profile | 0.5-1 | - |
| gen_pilot20 | kaggle_2xt4, colab_l4, A100 | 0.5-2 | - |
| gen_e9 / gen_e7 / gen_e7_cf | kaggle_2xt4, colab_l4, A100 | 3-8 / 8-20 / 15-40 | - |
| train_b | mọi profile | 2-3 | - |
| rewrite_pilot / rewrite | kaggle_2xt4, colab_l4, A100 | 0.3-1 / 1.5-3 | - |
| encoders_labels | mọi profile | 1-2 | rules-frozen |
| rubrics_main | A100 / H100 | 14-48 | rules-frozen |
| transfer_ratescore | mọi profile | 2-4 | rules-frozen |
| transfer_crimson | colab_l4, A100 (chỉ bf16) | 4-14 | rules-frozen |
| transfer_green | colab_l4, A100 | 25-50 | rules-frozen |
| judge_tune | A100 / H100 | 1.7-3 | - |
| judges_heldout | A100 / H100 | 7.6-15 | rules-frozen, judge-frozen |
| e5 | A100 / H100 | 25-45 | rules-frozen |
| e9_backbones | A100 / H100 | 1-3 | rules-frozen |

Một stage chỉ chạy trên đúng **một lớp số học** (`dtype/quant/vllm<bản>/<họ GPU>`). Không trộn T4 và A100 trong cùng một
biến thể. Muốn chia một stage cho hai phiên thì dùng `SHARD=0/2` và `SHARD=1/2` trên cùng loại GPU.

## 2. Chuẩn bị một lần

### 2.1 Secret

Không bao giờ dán token vào notebook hay vào file.

- **HF_TOKEN** (quyền đọc, đã được duyệt quyền tải các mô hình gated: `meta-llama/Llama-3.1-8B-Instruct`,
  `google/medgemma-27b-text-it`, `google/medgemma-4b-it`, `rajpurkarlab/medgemma-4b-it-crimson`): Colab → biểu tượng chìa khóa → thêm
  secret `HF_TOKEN`, bật "Notebook access". Kaggle → Add-ons → Secrets → `HF_TOKEN`.
- **HF_TOKEN_STATE** (chỉ cho Kaggle, quyền ghi): dùng để đẩy state vào một dataset HF **riêng tư**
  (vd. `hf:<user>/ecgmeta-state`). Mã từ chối repo công khai. Có thể dùng một token fine-grained chỉ ghi được repo đó.
  Tạo repo một lần trên huggingface.co: New → Dataset → tên `ecgmeta-state`, chọn **Private**.
- Notebook đọc secret vào biến môi trường của tiến trình. Không chạy `huggingface-cli login` (lệnh này ghi token xuống đĩa).

### 2.2 Dữ liệu và quyền

- MIMIC-IV-ECG theo giấy phép PhysioNet. Không đưa bản ghi hay báo cáo MIMIC lên dataset Kaggle **công khai** hay repo HF
  công khai. Dataset Kaggle để chế độ Private. Thư mục Drive không chia sẻ.
- Dataset Kaggle nhận tar đầu vào: tạo một lần, private, tên ví dụ `<user>/ecgmeta-transfer`.

## 3. Đóng gói ở nhà

```bash
# cây git phải sạch (pack_for_gpu từ chối nếu còn thay đổi chưa commit)
PYTHONPATH=src python -m ecgmeta.stages inputs rubrics_main --missing    # thiếu gì thì làm bước CPU trước
PYTHONPATH=src python scripts/pack_for_gpu.py --stages rubrics_main judge_tune
#   -> H:/ecg_metaval_transfer/<transfer>/{code_<sha7>.bundle, inputs_<stage>_<sha7>.tar.gz, MANIFEST.json}
PYTHONPATH=src python scripts/pack_for_gpu.py --stages gen_e7 --kaggle-dataset <user>/ecgmeta-transfer
```

- Thư mục tạm của Python được đặt trên ổ chứa bản đóng gói (H:), không phải ổ C:.
- `--with-state <stage>` gói thêm state đã có ở nhà (dùng khi chạy tiếp một stage đã bắt đầu).
- `MANIFEST.json` ghi commit; notebook lấy `EXPECT_COMMIT` từ đó và chỉ chạy khi `HEAD` đúng commit đó. Không gõ commit bằng tay.
- Mã đi bằng **git bundle** (`code_<sha7>.bundle`: mọi nhánh và tag). Notebook kiểm sha256 của bundle, `git clone` từ nó
  rồi checkout đúng commit. Vừa tạo tag mới (vd. `rules-frozen`) thì đóng gói lại: bundle cũ thiếu tag sẽ được đóng lại,
  nhớ tải lại cả bundle lẫn `MANIFEST.json`.
- Dữ liệu (`outputs/pairs.parquet`, bản ghi PTB-XL, ...) không có trong git: chúng đi trong `inputs_<stage>_<sha7>.tar.gz`.
  Dựng lại dữ liệu cùng commit (vd. `10_build_pairs.py` sau khi sinh E7) thì `pack_for_gpu.py` từ chối dùng lại tar cũ:
  đóng vào thư mục mới bằng `--out <thư mục khác>`.
- Danh sách tập con (`splits/eval5000.csv`, `splits/dev_tuning.csv`, `splits/e5_medgemma.csv`, `splits/e9.csv`) phải
  được **commit** (đóng băng cùng tag): `pack_for_gpu.py` và `preflight.py` từ chối nếu chưa commit.
- Nếu thông báo lỗi nhắc tới chính `H:\` thì ổ H: đã rời ra: cắm lại rồi chạy lại.

### Tải lên

- **Colab**: chép cả thư mục `<transfer>` vào `MyDrive/ecgmeta/transfer/` bằng trình duyệt hoặc `rclone copy`. Không dùng
  Google Drive for desktop để đồng bộ thư mục `outputs/` (nó có thể ghi đè hoặc xóa).
- **Kaggle**: `kaggle datasets version -p H:/ecg_metaval_transfer/<transfer> -m "<transfer>"` (lần đầu: `kaggle datasets create`),
  hoặc tải lên qua trình duyệt. Trong notebook Kaggle: Add Data → dataset đó.

## 4. Chạy một stage

1. Mở `notebooks/run_on_gpu.ipynb` trên Colab (chọn A100 / L4 / T4) hoặc Kaggle (GPU T4 x2, bật Internet).
2. Ô tham số: `STAGE`, `TRANSFER` (tên thư mục trong MANIFEST), `HOURS` (số giờ cho stage; để `None` = Kaggle 10.5,
  Colab 22), `STATE_TARGET` (Colab để trống = Drive; Kaggle `hf:<user>/ecgmeta-state/<stage>`), `STAGE_ENV`
  (dict, vd. `{"SHARD": "0/2"}`).
3. Run all. Notebook làm theo thứ tự: đọc secret → tìm bản đóng gói → kiểm sha256 của bundle → clone/fetch → checkout
  commit trong MANIFEST → `notebook_main.py run`.
4. `notebook_main.py` kiểm sha256 của tar, giải nén vào repo (file đã có mà khác nội dung thì dừng), kéo state cũ,
  cài venv, chạy `run_stage.sh`, đẩy state mỗi 10 phút (Colab) hoặc 30 phút (Kaggle), và đẩy lần cuối khi xong.
5. Log của stage: `$STATE/logs/stage_<phiên>.log`. Preflight lỗi thì stage không chạy (mã thoát 5): đọc dòng FAIL.
   Mã thoát 75: hết giờ phiên (`HOURS`) trước khi xong; state đã được đẩy, mở phiên mới và chạy lại cùng stage.

Biến hay dùng trong `STAGE_ENV`:

| Biến | Ý nghĩa |
|---|---|
| `SHARD=i/n` | chỉ phần i của n (theo sha256 của pair_key), cho stage rubric / judge / E5 |
| `E5_BACKBONES="q14b_8bit q30b_4bit"` | chỉ chạy một phần backbone của E5 |
| `E9_WITH_E5=0` | không chấm tập con E9 ngay trong phiên E5 |
| `A7_PARTS=green` | stage transfer chỉ chạy GREEN |
| `A8_INTERACTIVE=1` | judge_tune theo kiểu cũ (dừng chờ người) |
| `REWRITE_TAG=_pilot` | rewrite trên bộ pilot |

## 5. Mất kết nối và chạy tiếp

- Mọi bước ghi tiếp (append) và bỏ qua khóa đã có, nên chạy lại cùng stage là chạy tiếp, không làm lại từ đầu.
- Colab: mở lại notebook, giữ nguyên tham số, Run all. State được kéo từ `MyDrive/ecgmeta/state/<stage>`.
- Kaggle: phiên mới kéo state từ repo HF riêng tư; nếu dùng "Save Version", output của phiên trước cũng được chép vào.
- State lưu thành các phần bất biến `<file>@@g<thế hệ>@<đầu>-<cuối>`. Không có lệnh nào xóa hay ghi đè phần đã đẩy.
- Phải chuyển sang loại GPU khác giữa chừng: chạy tiếp ở biến thể mới; `sync_home.py` sẽ báo MIXED NUMERICS nếu một
  biến thể trộn hai lớp số học, và phần đó bị cách ly.

## 6. Thứ tự công việc

**CPU ở nhà trước khi lên GPU**

1. Cặp pilot cho bench chỉ lấy từ dev: `python scripts/07_ecgerr.py pilot` → `ecgerr/all_generated_pilot.parquet`
   (mọi dòng `split=dev`; `bench_vllm.py` từ chối file có dòng ngoài dev và bỏ các loại lỗi held-out).
2. `python scripts/07_ecgerr.py full`, `mimic`, `e8` phải xong **trước** stage `rewrite` (rewrite đọc các file đó).
3. Sau rewrite: `finalize`, `eval-sets`, rồi `python scripts/11_run_metric.py --write-medgemma-subset` (danh sách 2.000
   bộ ba cố định cho MedGemma trong E5, rút từ ID, chưa nhìn điểm nào). Commit `splits/eval5000.csv`,
   `splits/dev_tuning.csv` và `splits/e5_medgemma.csv` **trước** tag `rules-frozen`. Rồi `python scripts/10_build_pairs.py`.

**GPU**

| Ngày | Việc |
|---|---|
| 08/12 | `smoke` trên A100: đo tốc độ judge chính (`gpu_queue_A.sh bench`), ước lượng giờ cho rubrics_main. Chốt ngân sách. |
| ngay sau | `gen_pilot20` trên Kaggle (stage `gen_*` tự cài bộ vẽ ảnh của từng mô hình bằng `setup_render.sh` và vẽ ảnh đầu vào trên chính máy đó trước khi sinh; ảnh được giữ trong state nên phiên sau không vẽ lại): 20 ECG (4 mỗi siêu lớp của e9.csv), ghi giây / báo cáo vào `outputs/generation/speed/`. Xem bằng `python scripts/09_generate_reports.py speed --set pilot20`. Đây là mốc tốc độ để quyết định kế hoạch dự phòng (mục 7). |
| từ 08/12 | Kaggle: `gen_e9`, `gen_e7`, `train_b`, `rewrite_pilot`, `rewrite`. |
| sau eval-sets (~10/12) | A100: `judge_tune` (chỉ dev_tuning, không cần tag; mỗi lượt chỉnh = một commit + một bundle). |
| sau rules-frozen | Kaggle: `encoders_labels`, `transfer_ratescore` (cả hai cần tag `rules-frozen`). |
| 12/12 07:00 | Hạn mức Kaggle đặt lại: `gen_e7_cf`. |
| sau rules-frozen | A100: `rubrics_main`, `e5`, `e9_backbones`, rồi (sau judge-frozen) `judges_heldout`; L4/A100: `transfer_crimson`, `transfer_green`. |
| 19/12 07:00 | Hạn mức Kaggle đặt lại: phần còn lại của bộ sinh / chạy bù. |

**Sau khi sinh báo cáo E7**: chạy `collect` ở nhà, dựng lại cặp (`10_build_pairs.py`), đóng bản mới bằng `pack_for_gpu.py`,
rồi chạy bù rubric / judge cho các cặp E7 mới (các khóa đã chấm được bỏ qua).

## 7. Kế hoạch dự phòng khi thiếu giờ GPU

Theo thứ tự, mỗi bước cần thầy đồng ý trước:

1. Bỏ ECG-LLM rubric và RaTEScore.
2. E5 trên tập con nhỏ hơn.
3. Gộp còn 1.000 ECG.

Mốc so sánh là tốc độ pilot20 và bảng TABLE 19.

## 8. E5 rút gọn

Đây là quyết định ngân sách ngày 06/12: nó dùng sớm bước 2 của mục 7 (E5 trên tập nhỏ hơn) trước bước 1, nên khác thứ
tự của TABLE 24 và đang **chờ thầy** xác nhận (RULES.md §16).

- Backbone chính: run 1 và 2 (run 0 đã có từ `rubrics_main`); các backbone khác: một run (run 0).
- MedGemma 27B (4-bit): chỉ trên `splits/e5_medgemma.csv` (2.000 bộ ba của eval5000, seed `seeds.e5_medgemma` trong
  `configs/experiments.yaml`) cộng dev_tuning.
- E5 không dùng R_as_Cpos (`--no-r-as-cpos`).
- Trong cùng phiên, mỗi backbone chấm luôn tập con E9 (`--subset e9`: bộ e7, điều kiện `real`, ECG trong `splits/e9.csv`).
  Chạy riêng: stage `e9_backbones`.

## 9. Đem kết quả về H:

```bash
# Colab: tải MyDrive/ecgmeta/state/<stage> về (rclone copy) rồi ráp lại
PYTHONPATH=src python -m ecgmeta.stages state assemble --target <thư mục đã tải> --out H:/incoming/<stage>
# Kaggle: ráp thẳng từ repo HF riêng tư (cần HF_TOKEN_STATE trong môi trường), hoặc tải output của version đã lưu:
#   kaggle kernels output <user>/<notebook> -p H:/incoming/<stage>     (thư mục có state/; sync_home tự nhận)
PYTHONPATH=src python -m ecgmeta.stages state assemble --target hf:<user>/ecgmeta-state/<stage> --out H:/incoming/<stage>

PYTHONPATH=src python scripts/sync_home.py --incoming H:/incoming/<stage>            # chỉ in báo cáo
PYTHONPATH=src python scripts/sync_home.py --incoming H:/incoming/<stage> --apply    # chép thật
```

- `sync_home.py` kiểm từng phiên: guard không bị tắt, cây git sạch, commit nằm trong lịch sử, có tag cần thiết khi đụng
  held-out, một biến thể chỉ một lớp số học, lớp số học khớp cấu hình. Phiên không đạt → cách ly vào
  `outputs/quarantine/<phiên>/`. File nhà mới hơn hoặc mâu thuẫn → báo, không ghi đè.
- Mã thoát: 0 ổn, 2 có cách ly / mâu thuẫn, 3 bị từ chối. Báo cáo ở `outputs/sync_reports/<UTC>.json`.
- File rewrite cần thay thế: `python scripts/sync_home.py --supersede <file> --reason "..."` (ghi sha256 vào
  `ecgerr/rewrites/_superseded.jsonl`, không xóa file).
- Sau buổi `smoke` đầu tiên: commit các file `outputs/sessions/<phiên>.freeze*.txt` thành `env/lock-gpu.txt`,
  `env/lock-crimson.txt`, `env/lock-green.txt`, `env/lock-ratescore.txt`. Các phiên sau cài theo lock đó.
