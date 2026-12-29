"""``tools/matrix`` 的共享异常类型（§12.2：单类文件的文件名必须编码类名的功能部分）。

**职责**：只定义 ``Refusal`` 一个异常类，不做任何签署逻辑。
签署逻辑（第 9 节解析 / 证据校验 / 逐档判定 / 落盘）在 ``sign_graspo_invariants.py``——
它的主体是 CLI 与判定函数，异常只是附带物，因此按 §12.2 把类抽到本文件，
文件名 ``refusal`` 即类名 ``Refusal`` 的 snake 形态。
``sign_graspo_invariants.py`` 留一行 import 把类接回（该文件内 42 处
``raise Refusal(...)`` 与 1 处 ``except Refusal`` 零改动）。

**本文件不 import 任何东西**（无依赖 ⇒ 不可能引入导入环）。
"""


class Refusal(Exception):
    """拒签（rc=2）。消息必须点名**缺什么证据 / 违反了哪条**。"""
