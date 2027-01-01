#!/bin/bash
# 档级评测（chroot 版，无 docker）：
#   eval_a800.sh <TIER> <FORM:auto|adapter|full|native_rank> <CKPT> <SERVE_GPUS> [SIDE:both|after|teacher]
# CKPT = 容器内路径（/runs/… /models/… /evalout/…）; SERVE_GPUS 如 0,1
#
# 形态由**实测**决定（⛔ 不按 tuner_type 猜）：本脚本在训练 rootfs 里跑
#   `scripts/run_guards.py form --checkpoint <CK>` 现判；FORM=auto ⇒ 用实测值；
#   给了显式值就必须与实测一致，不一致即拒跑（rc=7）。
#   full ⇒ 零 merge（vLLM 直指 CK）；adapter / native_rank ⇒ 先 `graspo eval export`
#   合并到 /evalout/merged-hf-<档号>（native_rank 由 export 先转 adapter 再合）。
#
# SIDE=teacher ⇒ **OPD 教师侧**（判据② 的 teacher_after_acc 唯一来源，只跑这一侧）：
#   TIER = OPD 档；CKPT = 教师产物（已合并的整模型，如 /models/teacher-m041-merged-real），
#   形态必须实测为 full（教师侧不做合并）。教师档由 `scripts/gen_eval.py::find_teacher_tier`
#   现算（文档第 3 章口径 27B / SFT / LoRA / dp=1 ⇒ 本矩阵 = M041），⛔ 本脚本不写死档号。
#   服务目录名取 `merged-hf-teacher-<教师档号>`（record_checks 的教师身份门槛认这个目录名
#   组件）；该落点不存在时本脚本建软链指向 CKPT 的宿主路径。
#   报告落 <eval-dir>/.local/reports/teacher/eval_report.json（role=other）。
#   ★ 教师侧**要占卡**：同样起 vLLM（27B ⇒ 至少 1 张 80GB 卡；本脚本不设 TP）。
#   ★ 本矩阵 68 档的清单 data.subset_sha256 是**同一个值**、subset_size 都是 100，而教师门槛
#     只核 sha / 条数 / 身份 ⇒ **一份教师报告可给 8 个 OPD 档共用**
#     （`scripts/record_checks.py --teacher-report`；成文口径见 docs/run-discipline.md §20）。
#
# ⚠️ 主机侧 harness：**只在评测主机上直接执行**（自身不进容器）。
# 两个主机相关量：
#   GRASPO_EVAL_HOST_ROOT  主机侧数据根（**必填**，无缺省：§15.1 不写宿主路径字面量，
#                          且错一个字符就是拿错大盘的 rootfs ⇒ 缺省即报错退出）
#   GRASPO_EVAL_PORT       vLLM 端口（默认 8103，与 gen_eval --port 同源）
#
# 退出码：0 完成；1 用法；3 端口停不干净（拒继续）；4 待评测产物不存在；5 评测配置未生成；
#         7 形态实测不过 / 教师前置不成立（⛔ 不猜通道）；8 after|teacher 服务未就绪；9 base 服务未就绪
set -uo pipefail
HOST_ROOT="${GRASPO_EVAL_HOST_ROOT:?未设置 GRASPO_EVAL_HOST_ROOT：请给出主机侧数据根（其下有 rootfs/、mnt-eval.json、run_in_rootfs.py）}"
TIER="${1:?}"; FORM_ARG="${2:?}"; CK="${3:?}"; GPUS="${4:-0,1}"; SIDE="${5:-both}"
RT=$HOST_ROOT/rootfs/graspo; RV=$HOST_ROOT/rootfs/vllm
MS=$HOST_ROOT/mnt-eval.json; EV=$HOST_ROOT/eval/$TIER
PORT="${GRASPO_EVAL_PORT:-8103}"; LOWER=$(echo "$TIER" | tr 'A-Z' 'a-z')
MD=/evalout/merged-hf-$LOWER
MDH=$HOST_ROOT/eval/merged-hf-$LOWER
export GRASPO_EVAL_DIR=/evalout/$TIER
mkdir -p "$EV/evidence" "$EV/.local/reports/after" "$EV/.local/reports/base"
LOG="$EV/eval.log"; say(){ printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$LOG"; }
TRAIN(){  # 在训练 rootfs 里跑
  ROOTFS=$RT MOUNT_SPEC=$MS CUDA_VISIBLE_DEVICES="${CV:-$GPUS}" \
    unshare -r -m -p -f --mount-proc --kill-child python3 $HOST_ROOT/run_in_rootfs.py "$@"
}
VLLM_PID=  # 本脚本起的 vLLM 服务 pid（setsid 起 ⇒ 同时是它的进程组 id）；停服务只认它
VSERVE_BG(){ # $1=模型目录(容器路径) $2=日志 $3=§10 并发上限（`--max-num-seqs N`，缺则空）
  ROOTFS=$RV MOUNT_SPEC=$MS CUDA_VISIBLE_DEVICES="$GPUS" \
    TRITON_LIBCUDA_PATH=/usr/lib/x86_64-linux-gnu \
    setsid nohup unshare -r -m -p -f --mount-proc --kill-child python3 $HOST_ROOT/run_in_rootfs.py \
      python3 -m vllm.entrypoints.openai.api_server --model "$1" --served-model-name graspo-eval \
      --port $PORT --max-model-len 8192 --gpu-memory-utilization 0.85 --trust-remote-code \
      --enable-auto-tool-choice --tool-call-parser qwen3_xml ${3:-} >> "$2" 2>&1 < /dev/null &
  VLLM_PID=$!
}

# §10 并发上限：`gen_eval` 按该档/该教师档形态**现算**并写进它渲染的 run 脚本的 `MAXSEQS=` 行
# （27B(Mamba) ⇒ 需要限并发）。⛔ 本脚本不另算一份，只把它取出来喂给 vLLM；
# 取不到（缺件/缺该行）⇒ 空 ⇒ 按 vLLM 缺省起（gen_eval 的产物级断言已在该行上把关）。
maxseqs_of(){ [ -f "$1" ] && grep -m1 '^MAXSEQS="' "$1" 2>/dev/null | sed 's/^MAXSEQS="\([^"]*\)".*/\1/'; }
wait_ready(){ for i in $(seq 1 120); do
    if curl -s -m 3 "http://127.0.0.1:$PORT/v1/models" 2>/dev/null | grep -q graspo-eval; then return 0; fi; sleep 10; done; return 1; }
stop_vllm(){ # 只停本脚本起的服务（自有 pid/进程组）；停不干净即返回非零，由调用处停手
  local pid=${VLLM_PID:-} holders
  if [ -n "$pid" ]; then kill -KILL -- "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true; fi
  VLLM_PID=; sleep 3
  # 端口只用来判定"能否继续"，⛔ 不用来杀陌生进程（他人的服务一律不碰）
  if [ -n "$(ss -ltnH "sport = :$PORT" 2>/dev/null)" ]; then
    holders=$(ss -ltnpH "sport = :$PORT" 2>/dev/null | grep -o 'pid=[0-9]*' | cut -d= -f2 | sort -u | tr '\n' ' ')
    say "★ stop_vllm: 端口 $PORT 仍是 LISTEN${holders:+（占者 pid: ${holders% }）}，停不干净"
    return 1
  fi
  return 0
}

# 报告同步（**每侧评完立刻做**，SIDE=after 也要留证）
#   评测配置的 output_dir 是容器内 `/evalout/.local/reports/<role>`，而 `/evalout ← $HOST_ROOT/eval`
#   ⇒ 报告先落在**共享**目录；矩阵取证读的是**本档** `<eval-dir>/.local/reports/<role>/eval_report.json`
#   （与 scripts/record_checks.py::AFTER_REPORT_REL、scripts/make_result_json.py::eval_block 同源）。
#   ⛔ 不同步 = 本档永远缺判据②④ 证据。★ 必须先拷再算 delta（delta 读的正是本档副本）。
sync_reports(){ mkdir -p "$EV/.local/reports"; cp -a "$HOST_ROOT/eval/.local/reports/." "$EV/.local/reports/" 2>/dev/null; }

# 容器内路径 ⇒ 宿主路径（与 `mnt-eval.json` 的挂载同源；只覆盖本脚本用得上的三处）
host_path(){
  case "$1" in
    /models/*)  printf '%s/models/%s'   "$HOST_ROOT" "${1#/models/}" ;;
    /runs/*)    printf '%s/runs/%s'     "$HOST_ROOT" "${1#/runs/}" ;;
    /evalout/*) printf '%s/eval/%s'     "$HOST_ROOT" "${1#/evalout/}" ;;
    *)          printf '%s' "$1" ;;
  esac
}

# ── §7 形态实测（⛔ 不靠 tuner_type 猜）────────────────────────────────────────
measure_form(){  # $1=容器内 checkpoint 路径 ⇒ full|adapter|native_rank|unknown|none
  TRAIN python3 /workspace/graspo/scripts/run_guards.py form --checkpoint "$1" 2>/dev/null \
    | sed -n 's/^\[\([A-Za-z_]*\)\].*/\1/p' | head -1
}
FORM="$(measure_form "$CK")"
case "$FORM" in
  full|adapter|native_rank) : ;;
  *) say "★ §7 形态实测未过：CK=$CK → form=${FORM:-<无输出>} ⇒ 拒跑（⛔ 不猜通道；见 run_guards form）"; exit 7 ;;
esac
# 显式 FORM 只核**通道**（直服 vs 需合并），实测值才决定 merge 与否：
#   full ⇒ 零 merge；adapter / native_rank ⇒ 先合并。`adapter` 也接受实测 native_rank 的产物
#   （两者同走 `graspo eval export`，实测原生形态由它先转 adapter 再合）。
case "$FORM_ARG" in
  auto) : ;;
  full) [ "$FORM" = full ] || { say "★ 显式 FORM=full 但实测 $FORM ⇒ 拒跑（⛔ 拿错通道会白跑一趟且没有报告）"; exit 7; } ;;
  adapter|native_rank) [ "$FORM" != full ] || { say "★ 显式 FORM=$FORM_ARG 但实测 full ⇒ 拒跑（⛔ 拿错通道会白跑一趟且没有报告）"; exit 7; } ;;
  *) say "★ FORM=$FORM_ARG 不在允许集 {auto adapter full native_rank} ⇒ 拒跑"; exit 1 ;;
esac

rm -rf $HOST_ROOT/eval/.local/reports
say "=== $TIER eval START side=$SIDE form=$FORM（实测）ckpt=$CK gpus=$GPUS port=$PORT"

# ── SIDE=teacher：OPD 教师侧（只跑这一侧，没有 base）────────────────────────────
if [ "$SIDE" = teacher ]; then
  [ "$FORM" = full ] || { say "★ 教师产物形态=$FORM（须为 full：教师侧不做合并）⇒ 先合并成整模型再来"; exit 7; }
  # 教师档号与合并落点目录名**都取现算的那一份真相源**（⛔ 本脚本不写档号、不写目录名模板）：
  #   gen_eval.find_teacher_tier ← 文档第 3 章口径；record_checks.teacher_merge_dirname ← 消费端
  #   的身份门槛认的就是这个目录名组件。
  TIERINFO="$(TRAIN python3 -c "import sys
sys.path.insert(0, '/workspace/graspo/scripts')
import gen_eval as g, record_checks as rc
tt = g.find_teacher_tier(g.load_manifest(g.MANIFEST))['tier_id']
print(tt + ' ' + rc.teacher_merge_dirname(tt))" 2>/dev/null | tail -1)"
  TT="${TIERINFO%% *}"; TMDIR="${TIERINFO##* }"
  [[ "$TT" =~ ^M[0-9]{3}$ && -n "$TMDIR" ]] \
    || { say "★ 算不出教师档号/落点名（gen_eval.find_teacher_tier 无输出/不唯一）⇒ 拒跑（⛔ 不填档号凑数）"; exit 7; }
  TMD=/evalout/$TMDIR; TMH=$HOST_ROOT/eval/$TMDIR
  CKH="$(host_path "$CK")"
  [ -d "$CKH" ] || { say "★ 教师产物宿主目录不存在：$CKH（CK=$CK）⇒ 拒跑"; exit 4; }
  if [ ! -e "$TMH" ]; then ln -s "$CKH" "$TMH" || { say "★ 建不了教师服务落点软链：$TMH"; exit 4; }; fi
  say "teacher tier=$TT 服务落点=$TMD（宿主 $TMH ⇒ $CKH）"
  TRAIN python3 /workspace/graspo/scripts/gen_eval.py --tier "$TIER" --role teacher --gpu "$GPUS" \
    --port $PORT --no-ssh --form full --checkpoint "$TMD" --tmp-dir /evalout/$TIER >> "$LOG" 2>&1
  say "gen_eval(teacher) rc=$?"
  TY=/evalout/$TIER/eval-$LOWER-teacher.yaml
  [ -f "$HOST_ROOT/eval/$TIER/eval-$LOWER-teacher.yaml" ] || { say "★ 教师侧评测配置未生成：$TY"; exit 5; }
  MSQ="$(maxseqs_of "$HOST_ROOT/eval/$TIER/run-$LOWER-teacher-eval.sh")"
  say "§10 teacher max_num_seqs：${MSQ:-<gen_eval 未给 ⇒ vLLM 缺省>}"
  stop_vllm || { say "✗ 端口 $PORT 停不干净，拒绝继续（避免读到旧服务的假读数）"; exit 3; }
  VSERVE_BG "$TMD" "$EV/evidence/vllm-teacher.log" "$MSQ"
  if wait_ready; then
    say "vLLM teacher READY"
    CV="$GPUS" TRAIN /usr/local/bin/graspo eval run --eval-config "$TY" > "$EV/evidence/06-eval-teacher.txt" 2>&1
    say "eval teacher rc=$?"
    sync_reports
  else
    say "★ vLLM teacher 未就绪"; tail -5 "$EV/evidence/vllm-teacher.log" >> "$LOG"; stop_vllm; exit 8
  fi
  stop_vllm
  say "=== $TIER TEACHER DONE（报告 $EV/.local/reports/teacher/eval_report.json）"
  exit 0
fi
case "$SIDE" in
  both|after) : ;;
  *) say "★ SIDE=$SIDE 不在允许集 {both after teacher} ⇒ 拒跑"; exit 1 ;;
esac

# 1) 口径生成（gen_eval 现算 caliber / §7 / §10）
TRAIN python3 /workspace/graspo/scripts/gen_eval.py --tier "$TIER" --gpu "$GPUS" --port $PORT \
  --no-ssh --form "$FORM" --checkpoint "$CK" --tmp-dir /evalout/$TIER >> "$LOG" 2>&1
say "gen_eval rc=$?"
# ★ 只有**要合并**的形态（adapter / native_rank）才把 after 侧的 checkpoint 改指到**合并落点**
#   $MD（yaml 由 gen_eval 写好）。⛔ 全参档（实测 form=full）保持 gen_eval 写的训练产物路径：
#   无条件改指会指向一个**不会被创建**的 merged-hf-<档号> 目录 ⇒ `graspo eval run` 在
#   resolve_eval_target 就报 "checkpoint directory not found" ⇒ rc≠0 且无报告
#   ⇒ 该档永远缺判据②④ 证据。实测对照：全参档 M013 / M035 的报告里 checkpoint_path
#   一直是 /runs/...（零 merge 直服）。
if [ "$FORM" != full ]; then
  sed -i "s#^checkpoint_path:.*#checkpoint_path: $MD#" "$HOST_ROOT/eval/$TIER/eval-$LOWER-after.yaml" 2>/dev/null || true
fi
AFTER_Y=/evalout/$TIER/eval-$LOWER-after.yaml; BASE_Y=/evalout/$TIER/eval-$LOWER-base.yaml
MSQ="$(maxseqs_of "$HOST_ROOT/eval/$TIER/run-$LOWER-eval.sh")"
say "§10 max_num_seqs：${MSQ:-<gen_eval 未给 ⇒ vLLM 缺省>}"
MP=$(grep -m1 "^base_model_path:" "$HOST_ROOT/eval/$TIER/eval-$LOWER-after.yaml" | awk "{print \$2}")
say "base_model=$MP"
# 2) after 侧：要合并的形态（adapter / native_rank）先 merge
if [ "$FORM" != full ]; then
  rm -rf "$MDH"
  cat > "$EV/export.yaml" <<Y
dataset_path: /work/elam-v5/subsets-v2/$TIER.jsonl
output_dir: /evalout/.local/reports/after
base_model_path: $MP
checkpoint_path: $CK
merged_output_dir: $MD
gpus: "$GPUS"
role: after
Y
  CV=$GPUS TRAIN /usr/local/bin/graspo eval export --eval-config "/evalout/$TIER/export.yaml" >> "$EV/evidence/02-export.txt" 2>&1
  say "export rc=$? → $(du -sh "$MDH" 2>/dev/null | cut -f1)"
  SERVE=$MD
else
  say "实测 form=full ⇒ 零 merge（vLLM 直指训练产物 $CK）"
  SERVE=$CK
fi
[ -f "$EV/export.yaml" ] && LORA_MERGED=true || LORA_MERGED=false
[ "$FORM" = full ] && LORA_MERGED=na
# 3) after 服务 + 评测
stop_vllm || { say "✗ 端口 $PORT 停不干净，拒绝继续（避免读到旧服务的假读数）"; exit 3; }; VSERVE_BG "$SERVE" "$EV/evidence/vllm-after.log" "$MSQ"
if wait_ready; then
  say "vLLM after READY"
  CV="$GPUS" TRAIN /usr/local/bin/graspo eval run --eval-config "$AFTER_Y" > "$EV/evidence/03-eval-after.txt" 2>&1
  say "eval after rc=$?"
  sync_reports
else
  say "★ vLLM after 未就绪"; tail -5 "$EV/evidence/vllm-after.log" >> "$LOG"; stop_vllm; exit 8
fi
[ "$SIDE" = after ] && { stop_vllm; say "=== $TIER AFTER-ONLY DONE"; exit 0; }
stop_vllm || { say "✗ 端口 $PORT 停不干净，拒绝继续（避免读到旧服务的假读数）"; exit 3; }
# 4) base 服务 + 评测（base 侧 = 底座模型）
VSERVE_BG "$MP" "$EV/evidence/vllm-base.log" "$MSQ"
if wait_ready; then
  say "vLLM base READY"
  CV="$GPUS" TRAIN /usr/local/bin/graspo eval run --eval-config "$BASE_Y" > "$EV/evidence/04-eval-base.txt" 2>&1
  say "eval base rc=$?"
  sync_reports
else
  say "★ vLLM base 未就绪"; tail -5 "$EV/evidence/vllm-base.log" >> "$LOG"; stop_vllm; exit 9
fi
stop_vllm
# 5) 两侧报告已各自在评完时同步进 $EV/.local/reports/（见 sync_reports）⇒ delta 读的就是本档副本
#    （工具修复 2026-10-29：原顺序把 delta 放在拷贝之前 ⇒ 必然 not found ⇒ delta rc=1；
#     只挪顺序，delta 的计算逻辑与 judge4 口径**均未改动**）
# 6) delta
TRAIN /usr/local/bin/graspo eval delta --before /evalout/$TIER/.local/reports/base/eval_report.json \
  --after /evalout/$TIER/.local/reports/after/eval_report.json --eval-config "$AFTER_Y" \
  > "$EV/evidence/05-delta.txt" 2>&1
say "delta rc=$?"
# 7) judge4.json（字段名按指挥官指定）
python3 - "$EV" "$TIER" "$LORA_MERGED" <<'PY'
import json, sys, os
ev, tier, merged = sys.argv[1], sys.argv[2], sys.argv[3]
evr = ev + "/.local/reports"
def load(p):
    try: return json.load(open(p))
    except Exception: return None
a = load(f"{evr}/after/eval_report.json")
b = load(f"{evr}/base/eval_report.json")
def pick(d, *names):
    for n in names:
        if isinstance(d, dict) and n in d and d[n] is not None: return d[n]
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            r = pick(v, *names)
            if r is not None: return r
    return None
out = {"tier": tier, "lora_merged": merged, "served_by_vllm": bool(a is not None),
       "after_acc": pick(a, "accuracy", "acc", "overall_acc", "score"),
       "base_acc": pick(b, "accuracy", "acc", "overall_acc", "score"),
       "parse_rate": pick(a, "parse_rate", "parseable_rate"),
       "parse_rate_base": pick(b, "parse_rate", "parseable_rate")}
if out["after_acc"] is not None and out["base_acc"] is not None:
    out["delta_pp"] = round((out["after_acc"] - out["base_acc"]) * 100, 2)
else: out["delta_pp"] = None
json.dump(out, open(f"{ev}/judge4.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False))
PY
say "=== $TIER EVAL DONE"
