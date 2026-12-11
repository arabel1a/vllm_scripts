#!/usr/bin/env bash
# One-shot decode/prefill-window NPU profiler for the LoRA path: per-arm
# streaming load (TTFT + decode-TPOT measured per request), profile window,
# offline finalization, csv attribution, spec-decode acceptance telemetry
# scrape, and analysis -- all in a single run.
#
# Requires: vllm serve ALREADY RUNNING, launched with a profiler config
# (torch_profiler_dir), e.g. scripts/run_ds_lora.sh / run_ds_lora_prof.sh.
#
# Usage:  bash lora_prof_capture_2.sh
# Env:
#   PHASE=decode             decode=prefill|decode (prefill: short PRE_WAIT,
#                            long window, small MAX_TOKENS so the window is
#                            dominated by prefill work)
#   PORT=1995                serve port
#   ARMS="ds lora-adapter1"  model arms to capture, in order (default matches
#                            the benchmark order: base first; the analyzer
#                            identifies the base arm by kernel content, so
#                            order only affects warmth, not the diff)
#                            (MODEL=... still works: single arm)
#   PARALLEL=8               request concurrency (match the benchmark)
#   MAX_TOKENS=1024          decode length per request (64 in prefill phase;
#                            caps dataset values)
#   CAPTURE_SECS=8           profiler window length (15 in prefill phase)
#   PRE_WAIT=30              seconds to wait before the window (3 in prefill)
#   DATASET=                 optional .jsonl chat dataset
#                            ({"messages": [...], "max_tokens": n})
#   IGNORE_EOS=1             keep decoding to MAX_TOKENS (steady window)
#   WARM_TOKENS=128          decode tokens per warmup request
#   GLOBAL_WARMUP=1          short burst on every arm before the first
#                            capture window
#   SERVE_LOG=               serve log for acceptance telemetry scrape
#                            (auto-discovered from the serve process stdout)
#   OUT_DIR=...              output dir
#   PROF_DIR=...             where the serve WRITES profiles -- auto-detected
#                            from the serve cmdline/env; this only controls
#                            search + finalization, it cannot redirect the
#                            serve's output. To avoid analyse() re-parsing
#                            old captures, wipe the serve's profiler dir
#                            between runs while the serve is idle.
#   KILL_SERVE=0
#
# Note: Ascend finalization (torch_npu analyse) runs once after all arms and
# re-parses every capture dir under PROF_DIR; older finalized generations are
# ignored during attribution by capture timestamp.
set -u
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-1995}
PHASE=${PHASE:-decode}
if [ "${PHASE}" = "prefill" ]; then
  PRE_WAIT=${PRE_WAIT:-3}
  CAPTURE_SECS=${CAPTURE_SECS:-15}
  MAX_TOKENS=${MAX_TOKENS:-64}
else
  PRE_WAIT=${PRE_WAIT:-30}
  CAPTURE_SECS=${CAPTURE_SECS:-8}
  MAX_TOKENS=${MAX_TOKENS:-1024}
fi
PARALLEL=${PARALLEL:-8}
DATASET=${DATASET:-}
IGNORE_EOS=${IGNORE_EOS:-1}
WARM_TOKENS=${WARM_TOKENS:-128}
GLOBAL_WARMUP=${GLOBAL_WARMUP:-1}
OUT_DIR=${OUT_DIR:-${SCRIPT_DIR}/lora_prof_out_2}
if [ -n "${MODEL:-}" ]; then ARMS="${MODEL}"; fi
ARMS=${ARMS:-"ds lora-adapter1"}
URL=http://localhost:${PORT}
mkdir -p "${OUT_DIR}"

echo "== provenance =="
npu-smi info 2>/dev/null | tee "${OUT_DIR}/npu_smi.txt" | head -20
cat /usr/local/Ascend/cann-*/version.info 2>/dev/null > "${OUT_DIR}/cann_version.txt"; head -3 "${OUT_DIR}/cann_version.txt"
SO=$(ls /vllm-workspace/vllm-ascend/vllm_ascend/vllm_ascend_C*.so 2>/dev/null | head -1)
[ -n "$SO" ] && { ls -la "$SO" | tee "${OUT_DIR}/so_info.txt"; strings "$SO" 2>/dev/null | grep -im2 "ascend910" | tee -a "${OUT_DIR}/so_info.txt"; }
GIT_REV=$(git -C /vllm-workspace/vllm-ascend rev-parse --short=10 HEAD 2>/dev/null || echo unknown)
GIT_DIRTY=$(git -C /vllm-workspace/vllm-ascend status --porcelain 2>/dev/null | wc -l)
GIT_LINE="vllm-ascend git: ${GIT_REV} dirty_entries=${GIT_DIRTY}"
echo "${GIT_LINE}" | tee "${OUT_DIR}/git_info.txt"

SPID=$(ps -ef | awk '/vllm serve/ && !/awk/ {print $2; exit}')
if [ -n "${SPID}" ]; then
  echo "serve pid ${SPID}" | tee "${OUT_DIR}/serve_info.txt"
  tr '\0' '\n' < /proc/${SPID}/cmdline > "${OUT_DIR}/serve_cmdline.txt"
  echo "serve flags:" $(tr '\0' '\n' < /proc/${SPID}/cmdline | grep -E "^--" | tr '\n' ' ') | tee -a "${OUT_DIR}/serve_info.txt"
  tr '\0' '\n' < /proc/${SPID}/environ | grep -E "^(VLLM_|HCCL_|OMP_|TASK_QUEUE|PYTORCH_NPU|ASCEND_RT|SOC_VERSION|LD_PRELOAD)" | tee "${OUT_DIR}/serve_env.txt"
else
  echo "WARNING: serve process not found for env capture" | tee "${OUT_DIR}/serve_info.txt"
fi

SERVE_LOG=${SERVE_LOG:-}
if [ -z "${SERVE_LOG}" ] && [ -n "${SPID}" ]; then
  SERVE_LOG=$(readlink -f /proc/${SPID}/fd/1 2>/dev/null)
  [ -f "${SERVE_LOG}" ] || SERVE_LOG=""
fi
echo "${SERVE_LOG}" > "${OUT_DIR}/serve_log_path.txt"
echo "serve log (acceptance telemetry): ${SERVE_LOG:-NOT FOUND (set SERVE_LOG=...)}"

curl -sf -m 3 -o /dev/null "${URL}/health" || { echo "serve not healthy on port ${PORT}"; exit 1; }

PROF_DIR=${PROF_DIR:-}
if [ -z "${PROF_DIR}" ]; then
  PROF_DIR=${VLLM_TORCH_PROFILER_DIR:-}
  [ -z "${PROF_DIR}" ] && PROF_DIR=$(grep -E "^VLLM_TORCH_PROFILER_DIR=" "${OUT_DIR}/serve_env.txt" 2>/dev/null | head -1 | cut -d= -f2-)
  if [ -z "${PROF_DIR}" ] && [ -s "${OUT_DIR}/serve_cmdline.txt" ]; then
    PROF_DIR=$(tr '\n' ' ' < "${OUT_DIR}/serve_cmdline.txt" | grep -oE '"torch_profiler_dir"[[:space:]]*:[[:space:]]*"[^"]+"' | head -1 | sed -E 's/.*"([^"]+)"$/\1/')
  fi
  PROF_DIR=${PROF_DIR:-/root}
fi
echo "profiler dir: ${PROF_DIR}" | tee "${OUT_DIR}/prof_dir.txt"

LOAD_MODE=filler
N_REQS=${PARALLEL}
if [ -n "${DATASET}" ]; then
  [ -f "${DATASET}" ] || { echo "DATASET not found: ${DATASET}"; exit 1; }
  LOAD_MODE=dataset
  N_REQS=$(grep -c . "${DATASET}")
  echo "dataset mode: ${N_REQS} requests from ${DATASET}, max_tokens capped at ${MAX_TOKENS}, ignore_eos=${IGNORE_EOS}"
fi

CAP_START=$(date +%Y%m%d%H%M%S)
printf '%s\n' "${CAP_START}" > "${OUT_DIR}/.cap_start"
read -ra ARM_LIST <<< "${ARMS}"
printf '%s\n' "${ARM_LIST[@]}" > "${OUT_DIR}/.arms_order"
: > "${OUT_DIR}/.arms_times"

cat > "${OUT_DIR}/load.py" <<'PYEOF'
import json, sys, time, urllib.request, concurrent.futures
port, model, par, max_tok = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
mode, dataset, ignore_eos = sys.argv[5], sys.argv[6], sys.argv[7] == "1"
URL = f"http://localhost:{port}/v1/chat/completions"
FILLER = ("This is a filler sentence used to expand the token count for "
          "performance profiling of long-input decode. ") * 420
REQS = None
if mode == "dataset":
    REQS = [json.loads(l)["messages"] for l in open(dataset) if l.strip()]

def hit(i):
    msgs = REQS[i % len(REQS)] if REQS else [{"role": "user", "content": FILLER}]
    body = {"model": model, "messages": msgs, "max_tokens": max_tok,
            "temperature": 0.0, "ignore_eos": ignore_eos, "stream": True,
            "stream_options": {"include_usage": True}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    n = 0
    with urllib.request.urlopen(req, timeout=3600) as r:
        for raw in r:
            if not raw.startswith(b"data: "):
                continue
            payload = raw[6:].strip()
            if payload == b"[DONE]":
                continue
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            ch = ev.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                if ttft is None and (d.get("content") or d.get("reasoning_content")):
                    ttft = time.time() - t0
            u = ev.get("usage")
            if u and u.get("completion_tokens"):
                n = u["completion_tokens"]
    dt = time.time() - t0
    if ttft is None:
        ttft = dt
    return n, dt, ttft

t_start = time.time()
tots, dts, ttfts = [], [], []
with concurrent.futures.ThreadPoolExecutor(par) as ex:
    for n, dt, ttft in ex.map(hit, range(len(REQS) if REQS else par)):
        tots.append(n); dts.append(dt); ttfts.append(ttft)
        print(f"req{len(tots)-1}: {n} tok ttft={ttft:.2f}s "
              f"decode={dt-ttft:.1f}s tpot={(dt-ttft)/max(n-1,1)*1000:.2f} ms/tok",
              flush=True)

def pct(v, p):
    s = sorted(v)
    return s[min(len(s)-1, int(len(s)*p/100))]

delivered, wall = sum(tots), time.time() - t_start
mean_tpot = sum(d/t for d, t in zip(dts, tots)) / len(tots) * 1000.0
dec_tpot = sum((d-f)/max(t-1, 1) for d, f, t in zip(dts, ttfts, tots)) / len(tots) * 1000.0
print(f"TOTAL delivered={delivered} tok requests={len(tots)} "
      f"wall={wall:.1f}s mean_tpot={mean_tpot:.2f} ms/tok "
      f"ttft_mean={sum(ttfts)/len(ttfts):.2f}s ttft_p50={pct(ttfts,50):.2f}s "
      f"ttft_p90={pct(ttfts,90):.2f}s ttft_max={max(ttfts):.2f}s "
      f"ttft_min={min(ttfts):.2f}s decode_tpot={dec_tpot:.2f} ms/tok", flush=True)
PYEOF

if [ "${GLOBAL_WARMUP}" = "1" ] && [ "${#ARM_LIST[@]}" -gt 1 ]; then
  echo; echo "== global warmup (short burst per arm, no capture) =="
  for ARM in "${ARM_LIST[@]}"; do
    echo "   warming ${ARM}"
    python3 "${OUT_DIR}/load.py" "${PORT}" "${ARM}" "${PARALLEL}" 16 filler "" 1
  done
fi

for ARM in "${ARM_LIST[@]}"; do
  arm_dir="${OUT_DIR}/${ARM}"; mkdir -p "${arm_dir}"
  echo; echo "===== arm ${ARM} ====="
  echo "-- warmup (${WARM_TOKENS}-tok decode) --"
  python3 "${OUT_DIR}/load.py" "${PORT}" "${ARM}" "${PARALLEL}" "${WARM_TOKENS}" "${LOAD_MODE}" "${DATASET}" "${IGNORE_EOS}"

  arm_t0=$(date +%s)
  echo "-- main load (${N_REQS} reqs x <=${MAX_TOKENS} tok, ignore_eos=${IGNORE_EOS}), background --"
  setsid nohup python3 "${OUT_DIR}/load.py" "${PORT}" "${ARM}" "${PARALLEL}" "${MAX_TOKENS}" \
      "${LOAD_MODE}" "${DATASET}" "${IGNORE_EOS}" > "${arm_dir}/load.log" 2>&1 < /dev/null &
  echo "   waiting ${PRE_WAIT}s (phase=${PHASE})..."
  sleep "${PRE_WAIT}"

  echo "-- profile window: ${CAPTURE_SECS}s --"
  curl -sf -X POST "${URL}/start_profile" || { echo "start_profile failed (serve needs profiler config at launch)"; exit 1; }
  sleep "${CAPTURE_SECS}"
  curl -sf -X POST "${URL}/stop_profile" || echo "WARNING: stop_profile failed"

  echo "-- waiting for load to drain (${N_REQS} reqs) --"
  for i in $(seq 1 90); do
    N=$(grep -c " tok " "${arm_dir}/load.log" 2>/dev/null) ; [ -z "$N" ] && N=0
    [ "$N" -ge "$N_REQS" ] && break
    sleep 10
  done
  arm_t1=$(date +%s)
  printf '%s\t%s\t%s\n' "${ARM}" "${arm_t0}" "${arm_t1}" >> "${OUT_DIR}/.arms_times"
  cat "${arm_dir}/load.log"

  curl -sf -X POST "${URL}/reset_prefix_cache" || echo "WARNING: reset_prefix_cache failed"
done

echo; echo "== offline finalization (torch_npu analyse, may take minutes) =="
python3 -c "from torch_npu.profiler.profiler import analyse; analyse('${PROF_DIR}')" \
    > "${OUT_DIR}/analyse.log" 2>&1 \
    || { echo "analyse() failed, see ${OUT_DIR}/analyse.log"; exit 1; }
tail -2 "${OUT_DIR}/analyse.log"

echo "== attributing csvs to arms by capture timestamp =="
python3 - "${OUT_DIR}" "${PROF_DIR}" "${PARALLEL}" "${MAX_TOKENS}" \
    "${CAPTURE_SECS}" "${LOAD_MODE}" "${DATASET}" "${GIT_LINE}" <<'PYEOF'
import json, os, re, shutil, sys, time
out_dir, prof_dir = sys.argv[1], sys.argv[2]
parallel, max_tokens, csecs = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
mode, dataset, git_line = sys.argv[6], sys.argv[7] or None, sys.argv[8]
arms = [l.strip() for l in open(os.path.join(out_dir, ".arms_order")) if l.strip()]
cap_start = int(open(os.path.join(out_dir, ".cap_start")).read().strip())
times = {}
tpath = os.path.join(out_dir, ".arms_times")
if os.path.exists(tpath):
    for line in open(tpath):
        a, t0, t1 = line.rstrip("\n").split("\t")
        times[a] = (int(t0), int(t1))
rows = []
for d in os.listdir(prof_dir):
    m = re.search(r"rank(\d+)_(\d+)_(\d{17})_ascend_pt$", d)
    if not m:
        continue
    csv = os.path.join(prof_dir, d, "ASCEND_PROFILER_OUTPUT",
                       "kernel_details.csv")
    rows.append((int(m.group(3)), int(m.group(1)), csv))
rows.sort()
rows = [r for r in rows if r[0] // 1000 >= cap_start - 60]
gens, prev = [], None
for ts, rank, csv in rows:
    if prev is None or ts - prev > 30:
        gens.append([])
    gens[-1].append((ts, rank, csv))
    prev = ts
print(f"capture generations: {len(gens)} timestamps={[g[0][0] for g in gens]}")
print(f"arms requested: {arms}")
if len(gens) < len(arms):
    print("!! fewer generations than arms (a profile window failed?); "
          "continuing with what exists")
if len(gens) > len(arms):
    print("NOTE: dropping extra newer generations")
    gens = gens[-len(arms):]

def scrape_acceptance(log_path, t0, t1):
    vals = []
    if not log_path or not os.path.exists(log_path):
        return None, 0
    pat_ts = re.compile(r"(\d{2})-(\d{2}) (\d{2}):(\d{2}):(\d{2})")
    pat_acc = re.compile(r"Mean acceptance length: ([0-9.]+),")
    pat_n = re.compile(r"Accepted: (\d+) tokens,")
    year = time.localtime().tm_year
    for line in open(log_path, errors="replace"):
        if "Mean acceptance length" not in line:
            continue
        m = pat_ts.search(line)
        if not m:
            continue
        mo, d, h, mi, s = map(int, m.groups())
        ts = time.mktime((year, mo, d, h, mi, s, 0, 0, -1))
        if not (t0 + 15 <= ts <= t1 - 10):
            continue
        mn = pat_n.search(line)
        if not mn or int(mn.group(1)) < 500:
            continue
        ma = pat_acc.search(line)
        if ma:
            vals.append(float(ma.group(1)))
    return (sum(vals) / len(vals) if vals else None), len(vals)

serve_log = ""
slp = os.path.join(out_dir, "serve_log_path.txt")
if os.path.exists(slp):
    serve_log = open(slp).read().strip()
tsv = os.path.join(out_dir, "arms.tsv")
open(tsv, "w").close()
meta_arms = []
for gen, arm in zip(gens, arms):
    adir = os.path.join(out_dir, arm)
    os.makedirs(adir, exist_ok=True)
    entries = []
    for ts, rank, csv in gen:
        if not os.path.exists(csv):
            print(f"  !! missing {csv}")
            continue
        dest = os.path.join(adir, f"kernel_details_rank{rank}.csv")
        shutil.copy2(csv, dest)
        with open(tsv, "a") as fh:
            fh.write(f"{arm}\t{dest}\t{csv}\t{rank}\n")
        entries.append({"path": dest, "orig_path": csv, "rank": rank})
    acc, nlines = (None, 0)
    if arm in times:
        acc, nlines = scrape_acceptance(serve_log, *times[arm])
    acc_str = f"{acc:.2f}" if acc else "n/a"
    print(f"  arm {arm}: {len(entries)} csv(s), acceptance(telemetry)={acc_str}"
          f" (n={nlines} steady lines)")
    meta_arms.append({"arm": arm, "csvs": entries,
                      "load_log": os.path.join(adir, "load.log"),
                      "acc_telemetry": acc, "acc_lines": nlines})
meta = {"parallel": parallel, "max_tokens": max_tokens, "capture_secs": csecs,
        "load_mode": mode, "dataset": dataset, "node": {"git": git_line},
        "serve_log": serve_log or None, "arms": meta_arms}
json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=1)
print(f"wrote {os.path.join(out_dir, 'meta.json')}")
PYEOF

echo; echo "== analysis =="
python3 "${SCRIPT_DIR}/lora_prof_analyze_2.py" --meta "${OUT_DIR}/meta.json" \
    --out "${OUT_DIR}/lora_prof_report_2.json" | tee "${OUT_DIR}/lora_prof_report_2.txt"

if [ "${KILL_SERVE:-0}" = "1" ]; then
  PID=$(ps -ef | awk '/vllm serve/ && !/awk/ {print $2; exit}')
  [ -n "$PID" ] && kill $PID 2>/dev/null && echo "killed serve: $PID"
fi
echo "done. report: ${OUT_DIR}/lora_prof_report_2.txt"
