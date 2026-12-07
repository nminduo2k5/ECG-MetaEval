# Chạy phần GPU trên Colab / Kaggle

Tài liệu này hướng dẫn chạy mọi bước cần GPU của dự án trên Colab Pro+ và Kaggle, rồi đem kết quả về ổ H:.
Máy nhà không có GPU. Mọi việc CPU (dựng ECG-Err, dựng cặp, phân tích) vẫn làm ở nhà.

> **Cây git phải sạch và đã commit.** `scripts/pack_for_gpu.py` (ở nhà) và `scripts/preflight.py` (trên GPU) từ chối
> chạy khi còn file đã track mà khác `HEAD`. Phiên GPU chạy đúng commit ghi trong `MANIFEST.json`. Thay đổi chưa commit
> không bao giờ tới được phiên GPU. Trước mỗi lần đóng gói: `git status`, rồi commit.

## 0. Lần đầu tiên (07/12): chạy stage `smoke` trên Colab

Làm đúng 6 bước sau. Cần đã có secret `HF_TOKEN` trên Colab (mục 2.1).

1. **Ở nhà, kiểm đầu vào.** Mở Git Bash ở `H:\ecg_metaval`:
   ```bash
   git status                                                    # phải sạch; nếu không: commit trước
   PYTHONPATH=src python -m ecgmeta.stages inputs smoke --missing # in ra trống = đủ
   ```
   Nếu báo thiếu `ecgerr/all_generated_pilot.parquet`: chạy `PYTHONPATH=src python scripts/07_ecgerr.py pilot`.
2. **Đóng gói.**
   ```bash
   PYTHONPATH=src python scripts/pack_for_gpu.py --stages smoke smoke_e5
   ```
   Dòng cuối in đường dẫn `H:/ecg_metaval_transfer/<YYYYmmdd>_<sha7>/MANIFEST.json`. Tên thư mục `<YYYYmmdd>_<sha7>`
   là `TRANSFER`.
3. **Tải lên Drive.** Chép cả thư mục `<YYYYmmdd>_<sha7>` vào `MyDrive/ecgmeta/transfer/` (kéo thả trên
   drive.google.com, hoặc `rclone copy`, mục 2.3).
4. **Mở notebook trên Colab.** colab.research.google.com → File → Upload notebook → chọn
   `H:\ecg_metaval\notebooks\run_on_gpu.ipynb`. Runtime → Change runtime type → **A100**.
5. **Điền ô tham số rồi Run all.** Chỉ sửa ô 1: `STAGE = "smoke"`, `TRANSFER = "<YYYYmmdd>_<sha7>"`. Các ô khác giữ
   nguyên. Colab hỏi quyền Drive: bấm cho phép. Chờ dòng `notebook_main exit 0`. Có dòng `[FAIL]` thì đọc nó (mục 4).
6. **Đem kết quả về.** Tải `MyDrive/ecgmeta/state/smoke` về, ráp lại và đồng bộ (mục 9). Sau đó tạo
   `env/lock-gpu.txt` (mục 10).

Còn giờ trong cùng phiên A100: đổi `STAGE = "smoke_e5"` rồi chạy lại ô 4 (cùng `TRANSFER`). Xem mục 6.2.

## Mã liên quan

| File | Việc |
|---|---|
| `scripts/pack_for_gpu.py` | Ở nhà: đóng git bundle + tar đầu vào của stage + `MANIFEST.json` (sha256 từng file, commit, tag) |
| `notebooks/run_on_gpu.ipynb` | Notebook mỏng: đọc secret, kiểm bundle, checkout đúng commit, gọi `notebook_main.py` |
| `scripts/notebook_main.py` | Trên GPU: kiểm sha256, giải nén (không ghi đè), kéo state cũ, cài môi trường, chạy stage, đẩy state định kỳ |
| `scripts/bootstrap_env.sh` | Cài venv bằng uv (ghim vLLM 0.32.0 / torch 2.13.0), venv riêng cho CRIMSON / GREEN / RaTEScore / bộ sinh |
| `scripts/generators/setup_render.sh` | Stage `gen_*`: cài bộ vẽ ảnh của từng mô hình sinh trên chính máy GPU |
| `scripts/run_stage.sh` | Mở phiên (`session-start`), chạy `preflight.py`, chạy lệnh của stage, đóng phiên |
| `scripts/preflight.py` | Kiểm trước khi tốn giờ GPU: cây git sạch, tag, profile, đầu vào, bản ghi smoke, lock, mô hình, quyền tải, đĩa, hạn giờ |
| `scripts/state_sync.sh` | Kéo / đẩy state bằng tay (Drive hoặc repo HF riêng tư) |
| `scripts/sync_home.py` | Ở nhà: kiểm từng phiên rồi mới chép kết quả vào `outputs/` |
| `scripts/bench_vllm.py` | Đo tốc độ judge trên cặp **dev** (không bao giờ đọc held-out) |
| `src/ecgmeta/stages.py` | Danh sách stage: lệnh, đầu vào, profile GPU, mô hình, tag cần có, giờ ước lượng |

Xem danh sách stage: `PYTHONPATH=src python -m ecgmeta.stages list`. Xem một stage: `... stages show <stage>`.

## 1. Ngân sách và lịch

- Colab Pro+ cộng **một** gói trả theo lượng (pay-as-you-go). Tổng khoảng **80-110 USD**. Con số chốt sau buổi đo tốc độ
  đầu tiên (stage `smoke`, mục 0).
- Kaggle: 30 giờ GPU / tuần (2×T4). Hạn mức đặt lại lúc **07:00 giờ Việt Nam** ngày **12/12** và **19/12**. Mỗi phiên
  Kaggle tối đa 12 giờ.
- A100: khoảng **170-205 giờ** cho kế hoạch đầy đủ. Kế hoạch E5 rút gọn (mục 8) cắt bớt phần lớn số giờ E5.
- Việc nào chạy được trên T4 thì đưa sang Kaggle (bộ sinh, train_b, rewrite, encoders_labels, RaTEScore) để giữ giờ
  A100 cho rubric, judge và E5.

| Stage | Profile được phép | Giờ ước lượng | Tag phải có |
|---|---|---|---|
| smoke | mọi profile | 0.5-1 | - |
| smoke_e5 | A100 / H100 | 1.5-4 | - |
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
| e5 | A100 / H100 | 25-45 | rules-frozen (+ bản ghi smoke_e5) |
| e9_backbones | A100 / H100 | 1-3 | rules-frozen (+ bản ghi smoke_e5) |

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

### 2.3 Công cụ ở nhà (Windows)

Hai công cụ này chỉ để chuyển file. Không bắt buộc: cách dùng trình duyệt ở cuối mục.
File khóa của chúng (`kaggle.json`, `rclone.conf`) nằm trong thư mục người dùng. Không bao giờ chép vào repo.

**Kaggle CLI**

1. Cài: `python -m pip install kaggle` (Git Bash hoặc PowerShell).
2. Lấy khóa: kaggle.com → ảnh đại diện → Settings → mục API → **Create New Token**. Trình duyệt tải về `kaggle.json`.
3. Đặt khóa: tạo thư mục `%USERPROFILE%\.kaggle` (vd. `C:\Users\HP\.kaggle`), chuyển `kaggle.json` vào đó.
   Trong Git Bash: `mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/`.
4. Thử: `kaggle datasets list --mine`. Có danh sách (có thể trống) là xong.
5. Dùng:
   ```bash
   # đóng gói kèm dataset-metadata.json
   PYTHONPATH=src python scripts/pack_for_gpu.py --stages gen_e9 --kaggle-dataset <user>/ecgmeta-transfer
   # lần đầu (dataset mới, mặc định Private)
   kaggle datasets create -p H:/ecg_metaval_transfer/<transfer>
   # các lần sau (version mới của cùng dataset)
   kaggle datasets version -p H:/ecg_metaval_transfer/<transfer> -m "<transfer>"
   # lấy output của notebook đã "Save Version" về
   kaggle kernels output <user>/<notebook> -p H:/incoming/<stage>
   ```

**rclone (Drive)**

1. Tải rclone cho Windows từ rclone.org (bản zip). Giải nén, vd. vào `C:\Tools\rclone\`. Thêm thư mục đó vào PATH,
   hoặc gọi thẳng `C:/Tools/rclone/rclone.exe`.
2. Tạo remote: `rclone config` → `n` (new remote) → tên `gdrive` → storage: chọn `drive` (Google Drive) →
   `client_id` và `client_secret`: Enter (để trống) → scope: `1` (full access) → `service_account_file`: Enter →
   advanced config: `n` → auto config: `y` (trình duyệt mở, đăng nhập đúng tài khoản Colab, bấm Allow) →
   shared drive: `n` → `y` để lưu → `q`.
3. Thử: `rclone lsd gdrive:` (thấy các thư mục của My Drive).
4. Dùng:
   ```bash
   # tải bản đóng gói lên
   rclone copy H:/ecg_metaval_transfer/<transfer> gdrive:ecgmeta/transfer/<transfer> --progress
   # kéo state của một stage về
   rclone copy gdrive:ecgmeta/state/<stage> H:/incoming_raw/<stage> --progress
   ```
   Chỉ dùng `rclone copy`. Không dùng `rclone sync` (lệnh đó xóa file ở đích).

**Không dùng CLI (trình duyệt)**

- Drive, tải lên: drive.google.com → My Drive → tạo thư mục `ecgmeta`, trong đó `transfer`. Kéo thả cả thư mục
  `<transfer>` từ Explorer vào `transfer`. Chờ hết thanh tiến trình.
- Drive, tải về: chuột phải `ecgmeta/state/<stage>` → Download. Drive nén thành một hay nhiều file zip. Giải nén mọi
  zip vào cùng một thư mục: `PYTHONPATH=src python scripts/unzip_resume.py <file>.zip H:/incoming_raw`. Rồi ráp lại
  bằng `state assemble` (mục 9), `--target` là thư mục `<stage>` vừa giải nén.
- Kaggle, tải lên: kaggle.com → Datasets → New Dataset → kéo các file trong `<transfer>` vào (bundle, các tar,
  `MANIFEST.json`) → tên `ecgmeta-transfer` → để **Private** → Create. Lần sau: trang dataset → New Version → tải
  file mới. Sau khi tải, mở trang dataset và xem các file `.tar.gz.bin` và `.bundle` vẫn còn nguyên tên (đuôi `.bin` để Kaggle không tự giải nén). Nếu thiếu, notebook
  sẽ dừng với mã 11 (sha256 sai hoặc thiếu file).
- Kaggle, tải về: trang notebook → tab Output của version đã lưu → Download. Giải nén vào `H:/incoming/<stage>`.

## 3. Đóng gói ở nhà

Nhắc lại: cây git phải sạch và đã commit (đầu tài liệu).

```bash
PYTHONPATH=src python -m ecgmeta.stages inputs rubrics_main --missing    # thiếu gì thì làm bước CPU trước
PYTHONPATH=src python scripts/pack_for_gpu.py --stages rubrics_main judge_tune
#   -> H:/ecg_metaval_transfer/<transfer>/{code_<sha7>.bundle, inputs_<stage>_<sha7>.tar.gz.bin, MANIFEST.json}
PYTHONPATH=src python scripts/pack_for_gpu.py --stages gen_e7 --kaggle-dataset <user>/ecgmeta-transfer
```

- Thư mục tạm của Python được đặt trên ổ chứa bản đóng gói (H:), không phải ổ C:.
- `--with-state <stage>` gói thêm state đã có ở nhà (dùng khi chạy tiếp một stage đã bắt đầu).
- `MANIFEST.json` ghi commit; notebook lấy `EXPECT_COMMIT` từ đó và chỉ chạy khi `HEAD` đúng commit đó. Không gõ commit bằng tay.
- Mã đi bằng **git bundle** (`code_<sha7>.bundle`: mọi nhánh và tag). Notebook kiểm sha256 của bundle, `git clone` từ nó
  rồi checkout đúng commit. Vừa tạo tag mới (vd. `rules-frozen`) thì đóng gói lại: bundle cũ thiếu tag sẽ được đóng lại,
  nhớ tải lại cả bundle lẫn `MANIFEST.json`.
- Dữ liệu (`outputs/pairs.parquet`, bản ghi PTB-XL, ...) không có trong git: chúng đi trong `inputs_<stage>_<sha7>.tar.gz.bin`.
  Dựng lại dữ liệu cùng commit (vd. `10_build_pairs.py` sau khi sinh E7) thì `pack_for_gpu.py` từ chối dùng lại tar cũ:
  đóng vào thư mục mới bằng `--out <thư mục khác>`.
- Danh sách tập con (`splits/eval5000.csv`, `splits/dev_tuning.csv`, `splits/e5_medgemma.csv`, `splits/e9.csv`) phải
  được **commit** (đóng băng cùng tag): `pack_for_gpu.py` và `preflight.py` từ chối nếu chưa commit.
- `pack_for_gpu.py` in `[cảnh báo]` khi `e5` / `e9_backbones` chưa có bản ghi smoke (mục 6.2), hoặc khi stage held-out
  chưa có lock đã commit (mục 10). Đọc cảnh báo trước khi tải lên.
- Nếu thông báo lỗi nhắc tới chính `H:\` thì ổ H: đã rời ra: cắm lại rồi chạy lại.

### Tải lên

- **Colab**: chép cả thư mục `<transfer>` vào `MyDrive/ecgmeta/transfer/` bằng trình duyệt hoặc `rclone copy` (mục 2.3).
  Không dùng Google Drive for desktop để đồng bộ thư mục `outputs/` (nó có thể ghi đè hoặc xóa).
- **Kaggle**: `kaggle datasets version -p H:/ecg_metaval_transfer/<transfer> -m "<transfer>"` (lần đầu: `kaggle datasets create`),
  hoặc tải lên qua trình duyệt (mục 2.3). Trong notebook Kaggle: Add Data → dataset đó.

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
| `BENCH_MODELS="q30b_4bit medgemma27b_4bit q14b_8bit"` | stage `smoke_e5` (và `smoke`): chỉ bench các backbone này. Mặc định của `smoke_e5`: mọi backbone E5 sẽ chạy (`main q14b_8bit q30b_4bit medgemma27b_4bit q14b_4bit`) |
| `E5_BACKBONES="q14b_8bit q30b_4bit"` | chỉ chạy một phần backbone của E5 / e9_backbones. Preflight chỉ đòi bản ghi smoke của các backbone này |
| `E9_WITH_E5=0` | không chấm tập con E9 ngay trong phiên E5 (đặt cả khi đóng gói ở nhà, mục 6.3) |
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

### 6.1 Bước CPU ở nhà quanh tag `rules-frozen`

Làm theo đúng thứ tự. Mỗi lệnh chạy trong Git Bash ở `H:\ecg_metaval`, có `PYTHONPATH=src` phía trước.

Ba danh sách tập con (`eval5000`, `dev_tuning`, `e5_medgemma`) được rút **sau** tag, bằng code và seed đã khóa ở tag,
chỉ từ ID và tầng, không nhìn điểm nào (RULES.md quyết định 36). Code không cho ghi đè một danh sách đã có.

1. `python scripts/07_ecgerr.py pilot` → `ecgerr/all_generated_pilot.parquet`. Mọi dòng `split=dev`. Đây là cặp cho
   `smoke` và `smoke_e5` (`bench_vllm.py` từ chối file có dòng ngoài dev và bỏ các loại lỗi held-out).
2. Kiểm trước khi đóng băng: `python scripts/04_freeze_rules.py`. Lệnh này chỉ kiểm và tạo gói OSF. Sửa hết mục CHẶN,
   commit, chạy lại cho tới khi sạch. Cảnh báo "chưa có splits/eval5000.csv ..." là bình thường ở bước này.
3. Gắn tag (chỉ khi nhóm đồng ý): `python scripts/04_freeze_rules.py --commit`. Lệnh này commit phần còn lại (nếu có)
   rồi tạo tag `rules-frozen`.
4. `python scripts/07_ecgerr.py full`, `mimic`, `e8`. Xong trước stage `rewrite` (rewrite đọc các file đó).
   Sau `rewrite` (GPU) và `sync_home.py`: `python scripts/07_ecgerr.py finalize`.
5. `python scripts/07_ecgerr.py eval-sets` → `splits/eval5000.csv`, `splits/dev_tuning.csv`.
6. `python scripts/11_run_metric.py --write-medgemma-subset` → `splits/e5_medgemma.csv` (2.000 bộ ba cố định cho
   MedGemma trong E5, rút từ ID, chưa nhìn điểm nào).
7. Commit ba file tập con:
   `git add splits/eval5000.csv splits/dev_tuning.csv splits/e5_medgemma.csv && git commit -m "Add the evaluation subsets"`.
8. `python scripts/10_build_pairs.py` → `outputs/pairs.parquet` (dữ liệu, không vào git).
9. Đóng gói lại (`pack_for_gpu.py`) trước mọi stage held-out: bundle cũ không có tag hay tập con, preflight sẽ FAIL.

Stage nào chạy được trước tag, stage nào phải chờ (theo `needs_tags` trong `src/ecgmeta/stages.py`):

| Khi nào | Stage |
|---|---|
| Trước tag, bất cứ lúc nào | `smoke`, `smoke_e5`, `gen_pilot20`, `gen_e9`, `gen_e7`, `gen_e7_cf`, `train_b`, `rewrite_pilot`, `rewrite` |
| Sau bước 7 và 8 | `judge_tune` (chỉ dev_tuning; cần `splits/dev_tuning.csv` đã commit và `outputs/pairs.parquet`) |
| Sau `rules-frozen` | `encoders_labels`, `rubrics_main`, `transfer_ratescore`, `transfer_crimson`, `transfer_green`, `e5`, `e9_backbones` |
| Sau `rules-frozen` và `judge-frozen` | `judges_heldout` |

### 6.2 Smoke các backbone E5 (`smoke_e5`)

- Mục đích (METR-09 mục 3): mỗi backbone E5 nạp được và trả lời được trên **đúng họ GPU** của E5, trước khi tốn giờ E5.
  Cần nhất là ba backbone lớn: `q30b_4bit`, `medgemma27b_4bit`, `q14b_8bit`.
- Stage `smoke_e5` chạy `gpu_queue_A.sh bench` cho từng backbone trong `BENCH_MODELS`, trên cặp pilot **dev**. Kết quả:
  `outputs/bench/summary_<UTC>_<phiên>.jsonl`. Không đụng held-out.
- Chạy trên A100 (họ GPU mặc định của E5). Nếu E5 chuyển sang H100 (`ECGMETA_E5_GPU_FAMILY`) thì smoke lại trên H100.
- Mặc định bench mọi backbone mà `e5` sẽ chạy. Chỉ cần một phần thì đặt `STAGE_ENV`, vd.
  `{"BENCH_MODELS": "q30b_4bit medgemma27b_4bit q14b_8bit"}` (khi `main` và `q14b_4bit` đã có bản ghi trên A100).
- Đem về: assemble + `sync_home.py --apply` (mục 9). File summary vào `outputs/bench/`.
- Rồi mới đóng gói `e5` / `e9_backbones`: các file summary đi trong tar đầu vào.
- Cổng preflight: `e5` và `e9_backbones` **từ chối chạy** (FAIL `smoke`) nếu một backbone sẽ chạy (theo `E5_BACKBONES`)
  không có bản ghi thành công trên cùng họ GPU. Thành công = mọi dòng của backbone trong một file summary chạy trên họ
  GPU đó và mọi lời gọi đều trả lời (`n_ok == n_calls > 0`). Dòng FAIL ghi rõ backbone thiếu và lệnh cần chạy.

### 6.3 E9 trước bước `--subset e9` của E5

Stage `e5` chấm luôn tập con E9 (`--subset e9`) trên cùng server. Stage `e9_backbones` chỉ chấm E9. Cả hai cần báo cáo
E9 đã nằm trong `outputs/pairs.parquet`. Thứ tự:

1. GPU: stage `gen_e9` (Kaggle).
2. Ở nhà: đem state về, `sync_home.py --apply` (mục 9).
3. `PYTHONPATH=src python scripts/09_generate_reports.py collect`.
4. `PYTHONPATH=src python scripts/10_build_pairs.py`.
5. Đóng gói lại `e5` / `e9_backbones` vào thư mục mới (`--out <thư mục khác>` nếu cùng commit, mục 3).

`src/ecgmeta/stages.py` mã hóa thứ tự này: đầu vào `pairs_e9_e5` (stage `e5`) và `pairs_e9` (stage `e9_backbones`) chỉ
đủ khi `pairs.parquet` có báo cáo thật (bộ e7, điều kiện `real`) của ECG trong `splits/e9.csv`. Chưa có thì
`pack_for_gpu.py` từ chối và preflight FAIL `inputs`. Muốn chạy `e5` trước khi có E9: đặt `E9_WITH_E5=0` khi đóng gói
**và** trong `STAGE_ENV`; rồi chạy `e9_backbones` sau.

### 6.4 Vòng chỉnh judge (`judge_tune`) và tag `judge-frozen`

`judge_tune` chỉ chấm `dev_tuning` (ECG dev × loại lỗi dev). Không cần tag. Mỗi lượt chỉnh:

1. Sửa prompt / mã judge (`prompts/ecgjudge`, `prompts/single_judge`, `src/ecgmeta/judges`).
2. **Một commit** cho lượt đó.
3. **Một bundle**: `PYTHONPATH=src python scripts/pack_for_gpu.py --stages judge_tune` (commit mới → thư mục transfer mới).
4. Tải lên, chạy notebook với `STAGE = "judge_tune"` và `TRANSFER` mới.
5. Đem về (mục 9). Xem trên dev: `PYTHONPATH=src python scripts/12_analyze.py e6-precision`. Không chạy bước `e6`
   (bảng held-out) trong vòng chỉnh: bước đó chỉ chạy sau `judges_heldout`.

Khi chỉnh xong:

1. `PYTHONPATH=src python scripts/12_analyze.py e6-precision` trên kết quả của lượt cuối (luật pilot H7a, chỉ trên
   dev). Chạy **trước** tag. Nếu nó đòi tăng `eval_set.n`: ghi vào LOG.md, hỏi thầy, rồi mới gắn tag.
2. `git tag judge-frozen` trên commit cuối cùng (cây sạch).
3. Đóng gói lại: `PYTHONPATH=src python scripts/pack_for_gpu.py --stages judges_heldout`. Bundle cũ thiếu tag nên được
   đóng lại. Tải lại cả bundle lẫn `MANIFEST.json`. Không làm bước này thì preflight của `judges_heldout` FAIL
   (`tag judge-frozen does not exist`).

### 6.5 Lịch GPU

| Ngày | Việc |
|---|---|
| 07/12 | `smoke` trên A100 (mục 0): đo tốc độ judge chính, ước lượng giờ cho rubrics_main. Chốt ngân sách. Commit `env/lock-gpu.txt` (mục 10). |
| 07-08/12 | `smoke_e5` trên A100 (mục 6.2). |
| ngay sau | `gen_pilot20` trên Kaggle (stage `gen_*` tự cài bộ vẽ ảnh của từng mô hình bằng `scripts/generators/setup_render.sh` và vẽ ảnh đầu vào trên chính máy đó trước khi sinh; ảnh được giữ trong state nên phiên sau không vẽ lại): 20 ECG (4 mỗi siêu lớp của e9.csv), ghi giây / báo cáo vào `outputs/generation/speed/`. Xem bằng `python scripts/09_generate_reports.py speed --set pilot20`. Đây là mốc tốc độ để quyết định kế hoạch dự phòng (mục 7). |
| từ 08/12 | Kaggle: `gen_e9`, `gen_e7`, `train_b`, `rewrite_pilot`, `rewrite`. |
| sau eval-sets (~10/12) | A100: `judge_tune` (mục 6.4; không cần tag). |
| sau rules-frozen | Kaggle: `encoders_labels`, `transfer_ratescore` (cả hai cần tag `rules-frozen`). |
| 12/12 07:00 | Hạn mức Kaggle đặt lại: `gen_e7_cf`. |
| sau rules-frozen | A100: `rubrics_main`, `e5` và `e9_backbones` (sau `smoke_e5` và mục 6.3), rồi (sau judge-frozen) `judges_heldout`; L4/A100: `transfer_crimson`, `transfer_green`. |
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
  Chạy riêng: stage `e9_backbones`. Cả hai cần mục 6.2 và 6.3 xong trước.

## 9. Đem kết quả về H:

```bash
# Colab: tải MyDrive/ecgmeta/state/<stage> về (rclone copy, hoặc trình duyệt: mục 2.3) rồi ráp lại
PYTHONPATH=src python -m ecgmeta.stages state assemble --target H:/incoming_raw/<stage> --out H:/incoming/<stage>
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

## 10. Lock môi trường (`env/lock-*.txt`)

Mỗi phiên ghi `uv pip freeze` của từng venv vào `outputs/sessions/<phiên>.freeze*.txt` (không có dòng của chính repo).
`scripts/bootstrap_env.sh` dùng lock đã commit làm ràng buộc (`-c`), nên các phiên sau cài đúng cùng phiên bản.

1. Sau `smoke` đầu tiên (mục 0) và `sync_home.py --apply`:
   ```bash
   cp outputs/sessions/<phiên>.freeze.txt env/lock-gpu.txt
   git add env/lock-gpu.txt && git commit -m "Pin the GPU venv from the first smoke session"
   ```
   Làm việc này **trước** các stage held-out. Commit mới → đóng gói lại.
2. Lock riêng chỉ có sau phiên đầu của stage đó. Sau phiên `transfer_crimson` đầu tiên: chép
   `<phiên>.freeze-crimson.txt` thành `env/lock-crimson.txt`. Tương tự `freeze-green.txt` → `env/lock-green.txt`,
   `freeze-ratescore.txt` → `env/lock-ratescore.txt`. Commit, đóng gói lại.
3. Preflight in **WARN** `locks` cho stage held-out (cần `rules-frozen`) khi lock của stage đó chưa commit: venv khi đó
   cài không ghim. Phiên đầu của `transfer_*` sẽ có WARN này; các phiên sau thì không được có.
4. Thư mục `env/` không thuộc phần đóng băng của `rules-frozen`, nên commit lock sau tag vẫn hợp lệ.
