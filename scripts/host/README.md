# scripts/host/ —— 主机侧 harness

本目录存放**只在评测/训练主机上直接执行、不进容器**的脚本（与 `scripts/` 下的 Python 工具分开，
避免"主机脚手架"和"可移植代码"混在一起，也让这些入口进入版本控制、跑次可复现）。

## `eval_a800.sh` —— 档级评测入口（chroot 版，无 docker）

```bash
# 用法
bash scripts/host/eval_a800.sh <TIER> <FORM:auto|adapter|full|native_rank> <CKPT> <SERVE_GPUS> [SIDE:both|after|teacher]

# 例 1｜评一个训练档（形态由脚本实测，FORM 给 auto 即可）
bash scripts/host/eval_a800.sh M016 auto /runs/M016/M016/final 2,3 both

# 例 2｜只评 after（base 已有报告）
bash scripts/host/eval_a800.sh M016 auto /runs/M016/M016/final 2,3 after

# 例 3｜OPD 档的**教师侧**（只跑这一侧；CKPT 给教师产物，形态须为 full）
bash scripts/host/eval_a800.sh M068 auto /models/teacher-m041-merged-real 2,3 teacher
```

| 入参 | 含义 |
|---|---|
| `<TIER>` | 档号（如 `M016`）；教师侧给 **OPD 档**（那 100 条数据是它的），决定数据集、评测配置与输出目录 `$GRASPO_EVAL_HOST_ROOT/eval/<TIER>` |
| `<FORM>` | `auto` = 用**实测**形态（推荐）；显式值只用来**核通道**：`full`（零 merge，vLLM 直指 CKPT）vs `adapter` / `native_rank`（先 `graspo eval export` 合并）。与实测不符即拒跑（rc=7） |
| `<CKPT>` | **容器内路径**：训练产物（`/runs/...`）、模型目录（`/models/...`）或 `/evalout/...` |
| `<SERVE_GPUS>` | 给 vLLM 的卡，如 `2,3` |
| `[SIDE]` | `both`（默认，先 after 再 base，产出 Δ）、`after`（只评 after）、`teacher`（只评 OPD 教师侧） |

**形态是实测的**（⛔ 不看 `tuner_type` 猜）：脚本在训练 rootfs 里跑
`scripts/run_guards.py form --checkpoint <CK>` 现判 `full | adapter | native_rank`；
判不出（`unknown` / `none`，例如 `graspo-native` 形态目前没有自动合并通道）即拒跑。

**教师侧是什么**：OPD 档的判据② 还要「教师在训练数据集上的完全正确率」。教师 =
文档第 3 章口径那一档（27B / SFT / LoRA / dp=1 ⇒ 本矩阵 M041）训练完成后的**合并产物**
（33 上是 `/data/zhangzy30/models/teacher-m041-merged-real`，挂成 `/models/teacher-m041-merged-real`）。
教师档号由 `scripts/gen_eval.py::find_teacher_tier` 现算，⛔ 本脚本不写死；服务目录名取
`record_checks.teacher_merge_dirname`（= `merged-hf-teacher-<教师档号>`，消费端的教师身份门槛
认这个目录名组件），该落点不存在时脚本建软链指向 CKPT 的宿主路径。报告落
`<eval-dir>/.local/reports/teacher/eval_report.json`（`role=other`）。
**教师侧要占卡**（同样起 vLLM，27B ⇒ 至少 1 张 80GB；本脚本不设 TP）。
★ 教师评测**不必每档跑一遍**：清单 68 档的 `data.subset_sha256` 是同一个值、`subset_size`
都是 100，而教师门槛只核 sha / 条数 / 身份 ⇒ **一份教师报告可给 8 个 OPD 档共用**
（`scripts/record_checks.py --teacher-report <那份报告>`）。

**环境变量**

| 变量 | 默认 | 说明 |
|---|---|---|
| `GRASPO_EVAL_HOST_ROOT` | **必填**（无缺省） | 主机侧数据根（rootfs、eval 目录、mounts 清单都在其下）；未设置即报错退出 |
| `GRASPO_EVAL_PORT` | `8103` | vLLM 端口，须与内部 `gen_eval --port` 同源 |

**产出**：`$GRASPO_EVAL_HOST_ROOT/eval/<TIER>/` 下的
`.local/reports/{after,base,teacher}/eval_report.json`（**矩阵取证读的就是这份落点**）+
`judge4.json`（`base_acc` / `after_acc` / `delta_pp` / `parse_rate` / `served_by_vllm`）+ `evidence/` 各步日志。

**并发**：⛔ **一档一档来**。评测配置的 `output_dir` 指向**共享**目录
`$GRASPO_EVAL_HOST_ROOT/eval/.local/reports/<role>/`，脚本开头会 `rm -rf` 它、每侧评完立刻
`sync_reports` 进本档目录 ⇒ 两档重叠会互相删掉报告；端口（`GRASPO_EVAL_PORT`）也要避开别人的服务。

**执行前提**（缺一不可）：`$GRASPO_EVAL_HOST_ROOT` 下有 `rootfs/{graspo,vllm}`、`mnt-eval.json`、`run_in_rootfs.py`，
且 `eval/<TIER>` 的数据子集与 `mnt-eval.json` 的挂载点一致；vLLM 由本脚本自行起停。

**已知边界**

- `delta` 的 `passed` 字段由工具按固定阈值（如判据② 的 `+5.0 pp`）**无条件套算** ⇒ 只对**等量训练**的矩阵跑有效；
  诊断跑/短档跑引用 `passed` 属口径错误（本次 M016-pdb2 诊断跑即为此踩坑点）。
- `accuracy_percent_excluding_overlap` 在**训练集自评（fit 口径）**时退化：全部样本都在 overlap 里 ⇒ 该字段恒为 0，不可引用。
- 历史变更：2026-10-29「仅挪 delta 顺序」——原顺序把 `graspo eval delta` 排在报告副本拷贝之前，
  delta 读 `$EV/.local/reports/` 副本必然 `not found`（`delta rc=1`），**计算逻辑与阈值未改**。
  原主机版本备份为 `eval_a800.sh.bak-20261029-1740`（md5 `0da546a54332b21a28ed1fb1b024ef8b`）。
- 报告先落在**共享**目录 `$GRASPO_EVAL_HOST_ROOT/eval/.local/reports/<role>/`（评测配置的
  `output_dir` 就是这么写的），`sync_reports` 每侧评完立刻同步进本档目录 ⇒ **别在一个档还在一半时
  并发跑第二个档**（脚本开头会 `rm -rf` 那个共享目录）。
- 教师侧不做合并：CKPT 必须是**已合并的整模型**（实测 `full`），否则 rc=7。
- `--max-num-seqs`（§10 并发上限）不在本脚本里另算：从 `gen_eval` 渲染的 `run-<档号>-…-eval.sh`
  的 `MAXSEQS=` 行取，取不到就按 vLLM 缺省起（27B(Mamba) 档需要它）。

## 矩阵取证走这条（机器上没有 docker 时）

无 docker 的主机（容器走 pod / chroot 的环境）上，判据②④ 的评测读数由**这一条**产出
（判据③ 认签署件，与评测通路无关）；判据与阈值一字不动：

```bash
# 1) <FORM> 给 auto（脚本实测形态）；<CKPT> 给容器内路径（训练产物，如 /runs/M0xx/M0xx/final）
# 2) 起 vLLM + 跑两侧评测（占 <SERVE_GPUS> 的卡）
GRASPO_EVAL_HOST_ROOT=<数据根> bash scripts/host/eval_a800.sh M0xx auto /runs/M0xx/M0xx/final 2,3 both
# 3) OPD 档另跑一次教师侧（一份报告给 8 个 OPD 档共用）
GRASPO_EVAL_HOST_ROOT=<数据根> bash scripts/host/eval_a800.sh M0xx auto /models/teacher-m041-merged-real 2,3 teacher
# 4) 取证链照旧，只是 --eval-dir 指到本档评测目录
python3 scripts/record_checks.py --tier M0xx --run-dir <RUN_DIR> --eval-dir <数据根>/eval/M0xx
python3 scripts/make_result_json.py --tier M0xx --run-dir <RUN_DIR> --eval-dir <数据根>/eval/M0xx --out <RUN_DIR>/M0xx.json
```

**为什么消费端一个字都不用改**：报告落点与契约和 docker 通路**同一份** ——
`<EVAL_DIR>/.local/reports/after|base/eval_report.json`，由同一个 `graspo eval run` 在 rootfs 里写出
（`graspo-eval-report-1`）。两处形态差异消费端本来就认：合并产物是预先 merge 好的整模型目录
（`model.export_format="base-model"`、`model.path == model.checkpoint_path`、目录名 `merged-hf-<档号>`）
⇒「已合并」按目录名认；报告没有 `engine` 字段 ⇒「用 vLLM 启动」按 `model.served_name` 认。
