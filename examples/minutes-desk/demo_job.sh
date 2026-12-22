#!/bin/zsh
# demo_job.sh ESPETERO MODEL_DIR HARNESS_DIR INPUTS RUN_DIR [run.mjs options]: serves the model, runs, stops the server.
set -u
E=$1 M=$2 H=$3 I=$4 O=$5; shift 5
mkdir -p $O
$E serve --model $M --port 18942 --harness spark-ace --min-p 0.05 --context 65536 --users 1 > $O/server.log 2>&1 & S=$!
trap 'kill $S 2>/dev/null; wait $S 2>/dev/null' EXIT
for i in {1..180}; do curl -s -m 2 http://127.0.0.1:18942/health | grep -q ok && break; kill -0 $S 2>/dev/null || { tail -20 $O/server.log; exit 1; }; sleep 1; done
node ${0:A:h}/run.mjs --harness $H --inputs $I --out $O --base http://127.0.0.1:18942/v1 "$@"; rc=$?
curl -s -m 5 http://127.0.0.1:18942/v1/config > $O/server_config.json
exit $rc
