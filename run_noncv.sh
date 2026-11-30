#!/bin/bash
# Product #3, non-Common-Voice line on one L4 (runs while the MDC terms are pending):
# probe -> prep (VCTK, speechocean762, LibriTTS-R) -> 30-step smoke -> interim 6L run (2 epochs) ->
# export dropin+auto -> held-out eval vs audeering 6L/24L (evaluation only).
# The interim model is a pipeline check, not a release: without CV, ages 40+ are untrained.
# Usage (on the VM, code in /content/ag): [SKIP_PROBE=1] bash run_noncv.sh > noncv.log 2>&1
cd /content/ag
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
fail(){ stamp "STAGE_FAILED $1"; exit 1; }
stamp install
python -c "import soundfile, pyarrow, datasets, scipy" 2>/dev/null || pip install -q soundfile pyarrow datasets scipy 2>&1 | tail -2
command -v ffmpeg >/dev/null || { apt-get -qq update && apt-get -qq install -y ffmpeg >/dev/null; } || fail install
df -h /content | tail -1; nproc; free -g | head -2
[ -n "$SKIP_PROBE" ] || { stamp probe; python probe.py --budget-s 270 || fail probe; }
stamp prep;   python prep_data.py --out /content/data_noncv --sources vctk,speechocean,libritts_r || fail prep
stamp smoke;  python train.py --data /content/data_noncv --out /content/runs/smoke --limit 512 --max-steps 30 --eval-every 15 || fail smoke
stamp train6; python train.py --data /content/data_noncv --out /content/runs/6L-noncv --layers 6 --epochs 2 || fail train6
stamp export
for v in dropin auto; do
  python export_layout.py --src /content/runs/6L-noncv/best --out /content/export/6L-noncv-$v --variant $v || fail export
done
stamp eval
python eval.py --data /content/data_noncv --ours /content/export/6L-noncv-dropin --ours-auto /content/export/6L-noncv-auto \
  --with-audeering --audeering-id audeering/wav2vec2-large-robust-6-ft-age-gender,audeering/wav2vec2-large-robust-24-ft-age-gender \
  --out /content/eval/6L-noncv || fail eval
stamp ALL_DONE
