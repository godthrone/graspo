"""graspo-ripple 算法层：GRASPO 训练方法论的算法实现。"""

# ★ X4：ripple 的 entry_points 开发回退表**由本层自己登记**（core 不硬编码
# ripple 路径）。导入即注册（幂等）。
from graspo.ripple import registry as _registry  # noqa: E402,F401
from graspo.ripple.algorithm_core import GraspoAlgorithmCore

__all__ = ["GraspoAlgorithmCore"]
