"""ripple 侧的开发模式回退注册表（★ X4：core 不硬编码 ripple 路径）。"""

from graspo.core.discovery import register_dev_fallbacks

register_dev_fallbacks(
    "graspo.rewards",
    {
        "graspo": "graspo.ripple.reward.reward:GraspoReward",
    },
)

__all__: list[str] = []
