"""GraspoFlow — 设施层：GPU / 分布式 / 网络 / 文件 IO 的执行载体。"""

from graspo.flow.backend.native.runtime import GraspoFlowRuntime
from graspo.flow.backend.native.trainer import GraspoFlowTrainer

# ★ X4：flow 的 entry_points 开发回退表**由本层自己登记**（core 不硬编码
# flow 路径）。导入即注册（幂等）。
from graspo.flow import registry as _registry  # noqa: E402,F401

__all__ = ["GraspoFlowTrainer", "GraspoFlowRuntime"]
