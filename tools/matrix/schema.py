#!/usr/bin/env python3
"""schema.py — 矩阵「数据结构契约」的**唯一真相源**（宪法 §9.1 不用裸 dict 套 dict）。

三个模型对应 `enumerate_matrix.py` 里的三张常量表（值仍只在那边定义，本文件
**只有类型**，不做 IO、不读文件）：

    ModelSpec            ← MODEL_SPEC（每模型族的参数量 + 激活常数 + 逐项证据等级）
    ReasonCode           ← REASON_CODES（剔除原因码：说明 + 是否真算剔除）
    OpdExternalTeacher   ← OPD_EXTERNAL_TEACHER_BY_MODEL（外部教师的端点与 top-k）

★ 为什么拆成兄弟模块而不是写在 `enumerate_matrix.py` 里：那个脚本近 2800 行，
  把模型定义放在里面会让 `tools/check_pydantic.sh` 的「类体」扫描窗口一直延伸到
  文件末尾（实测 >64 KiB）⇒ 它的 `printf | grep -q` 被 EPIPE 打断，误报
  「missing extra="forbid"」。模型放在本文件（每类体只有几行）⇒ 该检查如实通过。
  ⛔ 本文件的模型：`extra="forbid"`（拒绝拼错的字段名）+ `frozen=True`（数据契约不可变）。
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class ModelSpec(BaseModel):
    """一个模型族的参数量与激活常数（每条都带证据等级——证据等级是数据，不是注释）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    params: float
    params_level: str
    weights_gib_level: str
    act_gib: float | None
    act_level: str
    lora_trainable: int | None
    lora_trainable_level: str


class ReasonCode(BaseModel):
    """一个原因码：说明 + 是否真算「剔除」（``False`` = 保留待测试并记卡点）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    desc: str
    excludes: bool


class OpdExternalTeacher(BaseModel):
    """OPD 外部教师服务的两个取值（服务端点 + top-k logprobs 粒度）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    server: str
    gkd_logits_topk: int
