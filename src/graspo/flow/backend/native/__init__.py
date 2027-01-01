"""flow.backend.native — native 后端实现。"""

# ★ P3：ABC 工厂（`graspo.backends` 注册表项）—— 返回 `RLBackend` 实现。
def create_native_backend(config: object, selection: object | None = None) -> object:
    """
    native 后端的 ABC 工厂（入口：`graspo.backends` 注册表 ）。
    返回 :class:实现（``NativeBackend``）；
    惰性导入，构造不触发 GPU / torch.distributed 初始化。
    """
    from graspo.flow.backend.native.backend import NativeBackend

    return NativeBackend(config, selection)


__all__ = [*globals().get("__all__", []), "create_native_backend"]
