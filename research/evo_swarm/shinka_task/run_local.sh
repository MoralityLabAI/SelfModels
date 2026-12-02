#!/usr/bin/env bash
# Run inside the trial's offline CPU container. Source, checkpoint and binary are read-only mounts.
set -eu
test "$(cat /sys/fs/cgroup/memory.max)" = "6442450944"
test "$(cat /sys/fs/cgroup/memory.swap.max)" = "0"
export EVO_SWARM_ROOT=/study SHINKA_PRICING_MODE=offline
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONHASHSEED=17
export PATH=/deps/venv/bin:$PATH
/engine/llama-server --model /model/inkling.gguf --alias inkling-2-mini \
  --host 127.0.0.1 --port 18090 -ngl 0 --threads 4 --parallel 1 --ctx-size 4096 \
  --no-warmup --no-repack --no-webui --cache-ram 0 --reasoning off --skip-chat-parsing --seed 17 \
  --grammar-file /study/shinka_task/policy.gbnf \
  > /output/server.log 2>&1 &
server=$!
trap 'cat /sys/fs/cgroup/memory.peak > /output/peak-bytes.txt; kill "$server" 2>/dev/null || true' EXIT
for attempt in $(seq 1 90); do
  if curl -fsS --max-time 2 http://127.0.0.1:18090/health >/dev/null 2>&1; then break; fi
  kill -0 "$server"
  sleep 2
done
curl -fsS --max-time 5 http://127.0.0.1:18090/v1/models > /output/models.json
timeout 480 python /study/shinka_task/seeded_runner.py --task-dir /study/shinka_task --config-fname local.yaml \
  --results_dir /output/search --num_generations 2 --max-evaluation-jobs 1 \
  --max-proposal-jobs 1 --max-db-workers 1 --set evo.max_patch_resamples=1 \
  --set evo.max_patch_attempts=1 --set 'evo.llm_kwargs={"temperatures":[0.0],"max_tokens":384}' \
  > /output/search.log 2>&1
cat /sys/fs/cgroup/memory.peak > /output/peak-bytes.txt
