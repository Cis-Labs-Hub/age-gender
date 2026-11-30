#!/bin/bash
# Product #3 v1 full run on the `ag` L4. Waits for the Common Voice fetch (run_cv_fetch.sh) to finish,
# preps every source into /content/data, waits for the non-CV pipeline check (run_noncv.sh) to release
# the GPU, then trains 24L and 6L. Each model is exported (dropin + auto) and evaluated on held-out
# speakers. audeering's checkpoints run once, for evaluation only.
# Budget: about TARGET clip-samples per model (default 600k, roughly 5.4 h for 24L and 2.2 h for 6L on an L4).
# Usage: [TARGET=600000] bash run_full.sh > full.log 2>&1
cd /content/ag
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
fail(){ stamp "STAGE_FAILED $1"; exit 1; }
TARGET=${TARGET:-600000}
stamp wait_cv
while ! grep -q CV_ALL_DONE /content/cv_fetch.log 2>/dev/null; do sleep 60; done
CVDIRS=""; for d in /content/cv/*/; do d=${d%/}; [ -f "$d/fetch_stats.json" ] && CVDIRS="$CVDIRS --cv-dir $d"; done
[ -n "$CVDIRS" ] || fail no_cv
echo "cv dirs:$CVDIRS"
stamp prep
python prep_data.py --out /content/data --sources cv,vctk,speechocean,libritts_r $CVDIRS \
  --cv-version cv-corpus-27.0-2026-09-11 || fail prep
NTRAIN=$(python -c "import json; m=json.load(open('/content/data/manifest.json')); print(sum(v for k,v in m['written'].items() if k.endswith(':train') and not k.startswith('drop')))" 2>/dev/null)
[ -n "$NTRAIN" ] && [ "$NTRAIN" -gt 0 ] 2>/dev/null || NTRAIN=$(python -c "
import sys; sys.path.insert(0,'.'); from metrics import ShardDataset; print(len(ShardDataset('/content/data','train')))")
EPOCHS=$(python -c "print(round(min(4.0, $TARGET / $NTRAIN), 2))")
echo "train clips $NTRAIN -> epochs $EPOCHS"
stamp wait_gpu
while pgrep -f "[r]un_noncv.sh" >/dev/null; do sleep 60; done
for L in 24 6; do
  stamp train$L
  python train.py --data /content/data --out /content/runs/${L}L --layers $L --epochs $EPOCHS --batch-size 32 \
    --lr 1e-4 --warmup-steps 500 --schedule linear --val-limit 6000 --eval-every 2000 --ckpt-every 1000 || fail train$L
  stamp export$L
  for v in dropin auto; do
    python export_layout.py --src /content/runs/${L}L/best --out /content/export/${L}L-$v --variant $v || fail export$L
  done
  stamp eval$L
  if [ $L = 24 ]; then
    AUD="--with-audeering --audeering-id audeering/wav2vec2-large-robust-24-ft-age-gender,audeering/wav2vec2-large-robust-6-ft-age-gender"
  else AUD=""; fi
  python eval.py --data /content/data --ours /content/export/${L}L-dropin --ours-auto /content/export/${L}L-auto $AUD \
    --out /content/eval/${L}L || fail eval$L
done
stamp ALL_DONE
