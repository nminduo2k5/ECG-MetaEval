# Mã gốc CRIMSON (chép nguyên, giấy phép MIT)

Thư mục `CRIMSON/` là gói `crimson-score` **0.2.2** trên PyPI, chép nguyên không sửa một byte.
- File wheel: `crimson_score-0.2.2-py3-none-any.whl`, sha256 `339c07ab6b2e96be51ac8fa5f53d1f3ba095a61e7ba9c45901030fa81721a1b2`. Khớp sha256 do PyPI công bố.
- Bốn file `.py` và `LICENSE` trùng từng byte với github.com/rajpurkarlab/CRIMSON @ `07e333152f2cb9c3429ec4d4eba12a1a7fce979e`. Ở commit đó `pyproject.toml` ghi version 0.2.0, nhưng mã giống hệt bản 0.2.2.
- Kiểm ngày 04/12/2026.

**Vì sao chép vào repo thay vì `pip install crimson-score`:**
- Gói đòi Python ≥ 3.12, `transformers>=5.3`, `torch>=2.10`, `numpy>=2.4.3`, xung khắc với môi trường chính. Mô hình vẫn phải chạy với `transformers>=5.3` (xem dưới), nên CRIMSON chạy trong môi trường riêng cài từ `requirements-crimson.txt` (biến `CRIMSON_PY` của `scripts/gpu_queue_A.sh`).
- Mã chỉ dùng cú pháp Python 3.11. Đã kiểm bằng `ast` (feature_version 3.11) và tokenizer, không có f-string kiểu 3.12.

**Cách dùng:** `src/ecgmeta/metrics/transfer.py`, metric `crimson`.
- `CRIMSON.generate_score.CRIMSONScore` dựng prompt, đọc JSON và tính điểm.
- Mô hình chấm là `rajpurkarlab/medgemma-4b-it-crimson` @ `02e8a99bb55fe427bab965222c0c60ee0e76b125`, chạy bằng vLLM như đường `api="vllm"` của gói:
  - cùng system prompt;
  - prompt không có các mục hướng dẫn, như gói làm với mô hình mặc định;
  - greedy, `max_tokens` 8192, `max_model_len` 8192.

**Chỗ khác duy nhất có thể có:** `dtype` (RULES.md quyết định 22).
- Gói cố định bfloat16, cần GPU có compute capability ≥ 8.0. Trên GPU như vậy (Colab L4/A100), `dtype: auto` chọn bfloat16, tức giống hệt gói.
- T4 (Colab/Kaggle) không có bfloat16. Chỉ chạy được `--dtype float32 --tp 2` (Kaggle 2×T4):
  - vLLM ≥ 0.10.2 từ chối float16 với `model_type` `gemma3_text` của mô hình này ("numerical instability");
  - float32 cần ~14,5 GiB cho trọng số (3.880.263.168 tham số × 4 byte), không vừa một T4 16 GB.
- **Phiên bản thư viện theo pin của gói:** `transformers>=5.3.0`, `vllm>=0.18.0` (`requirements-crimson.txt`). `config.json` của mô hình chỉ ghi RoPE dạng `rope_parameters` lồng nhau (lớp toàn cục: linear ×8). transformers 4.x bỏ qua khóa này: vLLM ≤ 0.11.2 chạy mà không có hệ số ×8 (không báo lỗi, điểm khác), các bản sau thì không nạp được. `check_crimson_runtime` từ chối chạy khi sai phiên bản, sai dtype hoặc thiếu bộ nhớ, trước khi tải mô hình. Phiên bản transformers, vLLM, torch ghi trong config của mỗi lần chạy.
- Mọi dtype khác bfloat16 phải qua `scripts/14_crimson_smoke.py` trên đúng GPU trước khi chấm thật. dtype ghi trong config của mỗi lần chạy.
- `CRIMSONScore.__init__` bị bỏ qua vì nó cố định dtype và tải mô hình không ghim commit. `CRIMSONMetric` đặt đúng các thuộc tính mà `__init__(api="vllm")` đặt; test đối chiếu các hằng số với mã gốc.
- sha256 từng file được kiểm mỗi lần nạp (`transfer.py`) và trong `tests/test_rubrics_original.py`.
