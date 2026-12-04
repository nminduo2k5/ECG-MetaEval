#!/usr/bin/env bash
# Mục 2.3: tải PTB-XL v1.0.3, PTB-XL+ v1.0.1 (toàn bộ) và 2 tệp CSV của MIMIC-IV-ECG v1.0.
# Cả ba bộ truy cập mở trên PhysioNet. Chạy từ gốc repo:  bash scripts/01_download_data.sh
#
# Có wget (Linux, máy GPU): mirror thư mục files/ của PhysioNet, kiểm SHA256.
# Không có wget (Windows + Git Bash): dùng curl tải tệp ZIP rồi giải nén vào đúng đường dẫn
# trong configs/paths.yaml. Ép cách ZIP kể cả khi có wget:  USE_ZIP=1 bash scripts/01_download_data.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python}
cd "${ECGMETA_ROOT:-$HERE/..}"     # gốc repo, giống REPO_ROOT trong config.py
DATA_ROOT=${ECGMETA_DATA_ROOT:-data}            # giống data_root trong configs/paths.yaml
mkdir -p "$DATA_ROOT"
cd "$DATA_ROOT"

PTBXL_DIR=physionet.org/files/ptb-xl/1.0.3
PLUS_DIR=physionet.org/files/ptb-xl-plus/1.0.1
PTBXL_ZIP=https://physionet.org/content/ptb-xl/get-zip/1.0.3/
PLUS_ZIP=https://physionet.org/content/ptb-xl-plus/get-zip/1.0.1/
MIMIC_URL=https://physionet.org/files/mimic-iv-ecg/1.0

fetch() {  # fetch URL OUTFILE  (resumable). Parallel range requests when Python is there: ~10x faster on S3
  if command -v "$PY" >/dev/null && [ "${NO_PARALLEL:-0}" != "1" ]; then "$PY" "$HERE/fetch_parallel.py" "$1" "$2"
  elif command -v wget >/dev/null; then wget -c -O "$2" "$1"
  else curl -fL --retry 8 --retry-all-errors -C - -o "$2" "$1"; fi
}

zip_into() {  # zip_into URL TARGET_DIR ZIPNAME: download, unzip, put the single top folder at TARGET_DIR
  local url=$1 target=$2 zip=$3 tmp top
  if [ -f "$target/SHA256SUMS.txt" ]; then echo "đã có $target, bỏ qua"; return; fi
  if [ -e "$target" ]; then
    echo "[dừng] $target đã có nhưng thiếu SHA256SUMS.txt (lần giải nén trước dở dang?). Xóa thư mục đó rồi chạy lại."
    exit 1
  fi
  fetch "$url" "$zip"
  tmp="./unzip.${zip%.zip}"          # fixed name on the same disk: a re-run resumes, the move below is a rename
  mkdir -p "$tmp"
  echo "giải nén $zip (tiếp tục nếu lần trước dở dang)..."
  if command -v "$PY" >/dev/null; then   # extracts only what is missing + checks SHA256 (writes .sha256_ok)
    "$PY" "$HERE/unzip_resume.py" "$zip" "$tmp"
  else
    unzip -n -q "$zip" -d "$tmp"       # -n: keep files extracted by an interrupted run
  fi
  top=$tmp   # PhysioNet ZIPs hold one top folder; use it when that is all there is
  if [ "$(find "$tmp" -mindepth 1 -maxdepth 1 | wc -l)" -eq 1 ]; then top=$(find "$tmp" -mindepth 1 -maxdepth 1 -type d); fi
  if [ -f "$top/SHA256SUMS.txt" ] && [ ! -f "$top/.sha256_ok" ]; then   # verify before moving; re-extract what fails
    local bad prefix
    prefix=${top#"$tmp"/}; [ "$prefix" = "$top" ] && prefix="" || prefix="$prefix/"
    bad=$(cd "$top" && sha256sum -c --quiet SHA256SUMS.txt 2>/dev/null | sed -n 's/: FAILED.*$//p' || true)
    if [ -n "$bad" ]; then
      echo "giải nén lại $(echo "$bad" | wc -l) tệp sai SHA256"
      while IFS= read -r f; do unzip -o -q "$zip" "$prefix$f" -d "$tmp"; done <<< "$bad"
      (cd "$top" && sha256sum -c --quiet SHA256SUMS.txt) || { echo "[LỖI] SHA256 vẫn sai trong $tmp"; exit 1; }
    fi
    touch "$top/.sha256_ok"
    echo "OK SHA256 $target"
  fi
  mkdir -p "$(dirname "$target")"
  mv "${top:-$tmp}" "$target"
  rmdir "$tmp" 2>/dev/null || true   # empty now (or already moved)
  echo "giải nén xong -> $target (giữ lại $zip; có thể xóa sau khi kiểm SHA256)"
}

if command -v wget >/dev/null && [ "${USE_ZIP:-0}" != "1" ]; then
  wget -r -N -c -np "https://$PTBXL_DIR/"
  wget -r -N -c -np "https://$PLUS_DIR/"
else
  echo "Không dùng wget: tải ZIP bằng curl"
  zip_into "$PTBXL_ZIP" "$PTBXL_DIR" ptb-xl-1.0.3.zip
  zip_into "$PLUS_ZIP" "$PLUS_DIR" ptb-xl-plus-1.0.1.zip
fi

mkdir -p mimic-iv-ecg
(
  cd mimic-iv-ecg
  for f in machine_measurements.csv machine_measurements_data_dictionary.csv; do
    fetch "$MIMIC_URL/$f" "$f"
  done
  # SHA256SUMS.txt của MIMIC nặng 168 MB (băm cả 90 GB dạng sóng): chỉ tải khi VERIFY_MIMIC=1
  if [ "${VERIFY_MIMIC:-0}" = "1" ]; then fetch "$MIMIC_URL/SHA256SUMS.txt" SHA256SUMS.txt || true; fi
  if [ -f SHA256SUMS.txt ]; then
    grep -E " machine_measurements(_data_dictionary)?\.csv$" SHA256SUMS.txt | sha256sum -c - \
      && echo "OK mimic-iv-ecg (2 tệp CSV)" || echo "[LỖI] SHA256 MIMIC không khớp"
  fi
)

# Kiểm tra toàn vẹn: mỗi bộ có SHA256SUMS.txt
for d in "$PTBXL_DIR" "$PLUS_DIR"; do
  if [ -f "$d/.sha256_ok" ]; then
    echo "OK $d (đã kiểm khi giải nén)"
  elif [ -f "$d/SHA256SUMS.txt" ]; then
    (cd "$d" && sha256sum -c --quiet --ignore-missing SHA256SUMS.txt) && echo "OK $d" || echo "[LỖI] SHA256 $d"
  else
    echo "[cảnh báo] thiếu $d/SHA256SUMS.txt"
  fi
done

echo "Tiếp theo: python scripts/01b_inspect_ptbxl_plus.py (điền tên cột vào configs/ptbxl_plus_columns.yaml)"
