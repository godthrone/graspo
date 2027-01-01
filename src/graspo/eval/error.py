"""评测链路的异常类型：单类文件的文件名必须编码类名的功能部分）。"""


class OrchestrationError(RuntimeError):
    """编排失败。调用方应终止并把这条信息原样报给上级。"""
