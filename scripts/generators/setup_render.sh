#!/usr/bin/env bash
# ECG plotting tools of the report generators (CPU only, Linux): render_profiles in configs/models.yaml.
#   WORK=/content bash scripts/generators/setup_render.sh
# Then, from the repo (main environment, PTB-XL records500 present):
#   python scripts/09_generate_reports.py render --model PULSE-7B --set e7 --conditions real zeroed swap \
#       --render-py $WORK/venv-render/bin/python --tool-dir $WORK/ecg-image-kit
#   python scripts/09_generate_reports.py render --model GEM --set e7 --conditions real zeroed swap \
#       --render-py $WORK/venv-render-gem/bin/python --tool-dir $WORK/GEM   # shared with ECG-R1
source "$(dirname "$0")/_setup_lib.sh"
VENV=${RENDER_VENV:-$WORK/venv-render}
KIT=$WORK/ecg-image-kit
GEM=$WORK/GEM
KIT_COMMIT=27b90f56896c9fc78b05a83ca14844ea2637aa0b   # tag v1.0.0
GEM_COMMIT=c8a580faae819c57c008e94fa080f5d3c6881769

make_venv "$VENV"
clone_at https://github.com/alphanumericslab/ecg-image-kit "$KIT" "$KIT_COMMIT"
clone_at https://github.com/lanxiang1017/GEM "$GEM" "$GEM_COMMIT"
# the tool's own pins (Python >=3.9,<3.11: numpy 1.26.4, wfdb 4.1.2, tensorflow 2.14, spacy 3.2.6, ...)
uv pip install -q --python "$VENV/bin/python" -r "$KIT/codes/ecg-image-generator/requirements.txt"
# GEM's copy imports HandwrittenText and CreasesWrinkles at top level but does not ship them (never called with
# the authors' settings): take them from ecg-image-kit at the same pinned commit
for d in HandwrittenText CreasesWrinkles; do
  [ -e "$GEM/gem_generation/ecg-image-generator/$d" ] || cp -r "$KIT/codes/ecg-image-generator/$d" "$GEM/gem_generation/ecg-image-generator/"
done
"$VENV/bin/python" -c "import wfdb, matplotlib; print('render venv: wfdb', wfdb.__version__, 'matplotlib', matplotlib.__version__)"
freeze "$VENV/bin/python" render
# GEM profile (GEM, ECG-R1): the training and test PNGs of GEM / ECG-R1 carry 'Matplotlib version3.9.4' (LANSG
# ECG-Grounding mimic_gen and ptb-xl-gen-image, 2200x1700, 200 dpi, opaque), so this profile gets its own venv with
# that matplotlib. Pass --render-py $WORK/venv-render-gem/bin/python for --model GEM.
GEMV=${RENDER_GEM_VENV:-$WORK/venv-render-gem}
make_venv "$GEMV"
uv pip install -q --python "$GEMV/bin/python" -r "$KIT/codes/ecg-image-generator/requirements.txt"
uv pip install -q --python "$GEMV/bin/python" "matplotlib==3.9.4"
"$GEMV/bin/python" -c "import matplotlib as m; assert m.__version__ == '3.9.4', m.__version__; print('gem render venv ok')"
freeze "$GEMV/bin/python" render_gem
