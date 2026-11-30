#!/bin/bash
# Fetch every Common Voice locale whose presigned-URL json is pushed into /content/mdc (largest first),
# PAR at a time, via cv_fetch.py. Keeps polling for new jsons until /content/mdc/ALL_PUSHED exists and
# nothing is left to start or running. Each json (a short-lived presigned URL, not the MDC key) is
# deleted once its locale is fetched.
# Usage: PAR=3 bash run_cv_fetch.sh > cv_fetch.log 2>&1
cd /content/ag
PAR=${PAR:-3}
stamp(){ echo "=== [$(date '+%F %T')] $*"; }
mkdir -p /content/cv /content/cvlogs
running(){ ls /content/cvlogs/*.running 2>/dev/null | wc -l; }
stamp cv_fetch
while true; do
  started_any=0
  for j in $(python -c "
import json,glob,os
js=[(json.load(open(p)).get('sizeBytes',0),p) for p in glob.glob('/content/mdc/*.json')]
print(' '.join(p for _,p in sorted(js,reverse=True)))"); do
    l=$(basename "$j" .json)
    [ -e /content/cvlogs/$l.started ] && continue
    while [ "$(running)" -ge "$PAR" ]; do sleep 20; done
    touch /content/cvlogs/$l.started /content/cvlogs/$l.running; started_any=1
    echo "CV_START $l $(date '+%T')"
    ( if python cv_fetch.py --url-json "$j" --out /content/cv > /content/cvlogs/$l.log 2>&1; then
        echo "CV_OK $l $(date '+%T') $(grep CV_FETCH_DONE /content/cvlogs/$l.log | cut -c1-300)"; rm -f "$j"
      else
        echo "CV_FAIL $l $(date '+%T') $(tail -n 2 /content/cvlogs/$l.log | tr '\n' ' ' | cut -c1-300)"
      fi
      rm -f /content/cvlogs/$l.running ) &
    sleep 2
  done
  if [ -e /content/mdc/ALL_PUSHED ] && [ "$(running)" -eq 0 ] && [ $started_any -eq 0 ]; then
    left=0; for j in /content/mdc/*.json; do [ -e "$j" ] && [ ! -e /content/cvlogs/$(basename "$j" .json).started ] && left=1; done
    [ $left -eq 0 ] && break
  fi
  sleep 30
done
wait
du -sh /content/cv; ls /content/cv
stamp CV_ALL_DONE
