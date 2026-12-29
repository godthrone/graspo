"""``tools/matrix`` 的共享异常类型（§12.2：单类文件的文件名必须编码类名的功能部分）。

**职责**：只定义 ``PlanError`` 一个异常类，不做任何切换逻辑。
切换逻辑（源三重校验 / 计划表 / 备份与回滚 / 落盘后自检）在 ``switch_corpus.py``——
它的主体是 CLI 与逐件改写函数，异常只是附带物，因此按 §12.2 把类抽到本文件，
文件名 ``plan_error`` 即类名 ``PlanError`` 的 snake 形态。
``switch_corpus.py`` 留一行 import 把类接回（该文件内 9 处 ``raise PlanError(...)``
与 1 处 ``except PlanError`` 零改动）。

**本文件不 import 任何东西**（无依赖 ⇒ 不可能引入导入环）。
"""


class PlanError(RuntimeError):
    """在盘状态与计划前提不符（零写入退出，rc=4）。"""
