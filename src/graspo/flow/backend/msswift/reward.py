"""graspo 奖励在 ms-swift 奖励通道上的适配器（设施层，算法仍在 ``ripple``）。"""

import json
from typing import Any

from graspo.core.schema import RewardConfig
from graspo.ripple.parsing.qwen_tool_parser import parse_qwen_tool_completion
from graspo.ripple.reward.reward import GraspoReward

#: ms-swift 奖励注册表里的名字（argv ``--reward_funcs <此名>``）。
GRASPO_REWARD_NAME = "graspo"

#: GRPO 数据集里承载 graspo targets 的列名（单一真相源，一致）。
GRASPO_TARGETS_COLUMN = "targets"

#: GRPO 数据集里承载工具 schema 的列名（``tools`` 列一致）。
#: 列缺失时**透明降级**为 ``None``：XML 路径的 required 参数校验不再生效，
#: 但工具调用的名称/参数比对（dict_compare_score）仍然完整——缺失只影响
#: 「少给参数」这一种失败形态的检出率，不影响奖励非零这一必要条件。
GRASPO_TOOLS_COLUMN = "tools"


def expects_tool_calls(targets: Any) -> bool:
    """判据与同源：目标里有 ``tool_calls``。"""
    if not isinstance(targets, list):
        return False
    for target in targets:
        output = target.get("output") if isinstance(target, dict) else None
        if isinstance(output, dict) and output.get("tool_calls") is not None:
            return True
    return False


def _parse_targets(raw: Any) -> Any:
    """把数据集列还原成 graspo 的 ``targets`` 结构（JSON 字符串 → list）。"""
    if raw is None:
        raise ValueError(
            f"GRPO dataset is missing the '{GRASPO_TARGETS_COLUMN}' column required by the "
            "graspo reward; refusing to score with a default of 0.0 (that would silently "
            "train on a constant reward)."
        )
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _parse_tools(raw: Any) -> list[dict[str, Any]] | None:
    """把 ``tools`` 列还原成工具 schema 列表；列缺失/为空时返回 ``None``（透明降级）。"""
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = json.loads(raw)
    if not isinstance(raw, list) or not raw:
        return None
    return raw


class GraspoMsSwiftReward:
    """ms-swift ORM：``(completions, targets, **columns) -> List[float]``。

    实例由 ms-swift 的 ``GRPOTrainer._prepare_rewards`` 用 ``GraspoMsSwiftReward(args=args)``
    构造（因此签名必须接受 ``args``），打分委托给 ``ripple`` 的 ``GraspoReward``。
    """

    def __init__(self, args: Any = None, reward_config: RewardConfig | None = None) -> None:
        self.args = args
        self._reward = GraspoReward(reward_config)

    def __call__(self, completions: list[str], **columns: Any) -> list[float]:
        targets_column = columns.get(GRASPO_TARGETS_COLUMN)
        if targets_column is None:
            raise ValueError(
                f"GRPO reward received no '{GRASPO_TARGETS_COLUMN}' column; "
                f"available columns: {sorted(columns)}"
            )
        tools_column = columns.get(GRASPO_TOOLS_COLUMN)
        scores: list[float] = []
        for index, completion in enumerate(completions):
            raw = targets_column[index] if isinstance(targets_column, list) else targets_column
            targets = _parse_targets(raw)
            # 每条的格式族由它自己的 targets 决定，不由批次猜测（同组样本同源，
            # 但逐条判定不会因批次混装而误判）。
            is_tool_call = expects_tool_calls(targets)
            if is_tool_call:
                tools_raw = tools_column[index] if isinstance(tools_column, list) else tools_column
                tools = _parse_tools(tools_raw)
                parsed = parse_qwen_tool_completion(
                    str(completion),
                    expect_tool_calls=True,
                    tools=tools,
                )
                reward = self._reward.score_parsed(parsed, targets, is_tool_call=True).reward
            else:
                reward = self._reward.score(str(completion), targets).reward
            scores.append(float(reward))
        return scores


def register_graspo_reward() -> None:
    """
    把 ``graspo`` 注册进 ms-swift 的 ``orms`` 表（幂等）。
    注册到 ms-swift 的公开扩展点而不是改 ms-swift 源码，
    符合「新增实现只注册、不改现有代码」。
    """
    from swift.rewards import orms  # 延迟导入：无 ms-swift 环境不触发

    orms[GRASPO_REWARD_NAME] = GraspoMsSwiftReward
