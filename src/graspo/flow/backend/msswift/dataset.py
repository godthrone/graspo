"""graspo / ARD JSONL → ms-swift 数据集（SFT / GRPO / CPT / OPD 四种形态）。"""

import json
import logging
import os
from pathlib import Path
from typing import Any

from graspo.flow.backend.msswift._config_mapping import Stage
from graspo.flow.backend.msswift.reward import GRASPO_TARGETS_COLUMN, GRASPO_TOOLS_COLUMN
from graspo.flow.sample_composition import expand_samples_by_repeat_count

logger = logging.getLogger(__name__)

#: ms-swift SFT / GRPO 行统一的对话列名（ms-swift AutoPreprocessor 的标准键）。
MESSAGES_KEY = "messages"

#: ms-swift 侧的**数据集列**：chat template 参数（如 ``enable_thinking``）。
#: T1 复验（4.5.3）：它不是命令行参数，而是 per-sample 列
#: （只消费这一列）。
CHAT_TEMPLATE_KWARGS_KEY = "chat_template_kwargs"


def _first_target_output(record: dict[str, Any]) -> dict[str, Any] | None:
    targets = record.get("targets")
    if not isinstance(targets, list) or not targets:
        return None
    first = targets[0]
    if not isinstance(first, dict):
        return None
    output = first.get("output")
    return output if isinstance(output, dict) else None


def is_ard_record(record: dict[str, Any]) -> bool:
    """ARD v3 记录判据：``targets[0].output.content`` 是 **str**（graspo 原生为 dict）。"""
    output = _first_target_output(record)
    return output is not None and isinstance(output.get("content"), str)


def load_graspo_samples(path: str | Path) -> list[Any]:
    """读取训练 JSONL 并归一到 graspo ``Sample`` 契约（ARD 记录先过适配器）。

    Raises:
        ArdContractError: ARD 记录不符合共享基座契约。
        ValueError: JSONL 解析失败或记录格式非法（带行号定位）。
    """
    from graspo.core.schema import Sample
    from graspo.flow.backend.msswift.ard_records import GraspoToMsSwiftAdapter
    from graspo.ripple.data import sample_from_record

    adapter = GraspoToMsSwiftAdapter()
    samples: list[Sample] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_no}: record must be a JSON object")
            try:
                normalized = adapter.convert_sample(record) if is_ard_record(record) else record
                samples.append(sample_from_record(normalized))
            except Exception as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not samples:
        raise ValueError(f"no training samples found in {path}")
    return samples


def _chat_template_column(config: Any) -> dict[str, Any]:
    """``model.chat_template_kwargs`` → ms-swift 数据集列（空则不加列）。

    ms-swift 把 chat template 参数当**数据集列**消费（per-sample），因此这里逐行带上，
    语义与 graspo 的全局配置等价（同一份值应用到每一行）。
    """
    kwargs = dict(getattr(config.model, "chat_template_kwargs", None) or {})
    return {CHAT_TEMPLATE_KWARGS_KEY: kwargs} if kwargs else {}


#: 历史轮渲染里工具返回的展示上限（字符）。超长截断只影响"给模型看的历史文本"，
#: 不影响任何被判定的目标内容（targets 不经过本函数）。
_HISTORY_TOOL_RESPONSE_LIMIT = 500

#: 评测题面的帧标记（评测侧 ``chat_template.jinja`` 的产物）。RL 训练视图要与评测题面
#: 同形，**只能**把这些帧写成文本：ms-swift 4.5.3 的 swift 后端要求 messages 严格
#: ``(query, response)`` 交替，而评测题面把
#: ``tool`` 响应也渲染成 ``user`` 帧 ⇒ 连续两个 ``user`` 帧，结构化 messages 表达不了
#: （实测 ``AssertionError: response_role: "user"``）。
_EVAL_TURN_END = "<|im_end|>\n"
_EVAL_USER_OPEN = "<|im_start|>user\n"
_EVAL_ASSISTANT_OPEN = "<|im_start|>assistant\n"

#: content 块里的媒体类型。这些块**原样**进训练行，由 ms-swift 抽出
#: ``images`` / ``videos`` / ``audios`` 数据集列（``remove_messages_media`` 的同一张表）。
_MEDIA_BLOCK_TYPES = frozenset({"image", "image_url", "video", "video_url", "audio", "audio_url"})


def resolve_sample_media_paths(samples: list[Any], data_dir: str | Path | None) -> int:
    """
    把每个样本的**相对图像/视频路径就地解析为绝对路径**；返回改写的路径数。
    **锚点与判定规则**与 native 侧逐字一致（``::
    resolve_messages_media_paths`` 的前缀白名单 + ``image``/``path``/``url`` 三个键；
    native 传的锚点见：``Path(train_path).parent``）。
    **唯一有意偏离**：拼路径只用，**不调任何会规范化 ``..`` 的函数**。
    实测（本机 Python 3.13 与目标容器 Python 3.12 均复现）、
    ``Path.resolve``、``Path.absolute`` 都会把 ``..`` 折叠掉——数据写
    ``/subsets/../images/x.jpg`` 时它们产出 ``/images/x.jpg``，锚点当场失效、图像全找不到
    （本修复第一版踩的坑）。ms-swift 的 ``_check_path``（由操作系统
    解析 ``..``），因此"绝对路径 + 原样保留 ``..``"才是与消费方一致的口径。
    Args:
    samples:产出的 ``Sample`` 列表（就地修改）。
    data_dir: 相对路径的锚点（本模块传训练 JSONL 的父目录）；``None`` 时不动任何路径。
    Returns:
    被改写的路径条数（供调用方/测试断言——0 表示没有任何相对路径需要改写）。
    """
    if data_dir is None:
        return 0
    base = _absolute_without_normalizing(data_dir)
    rewritten = 0
    for sample in samples:
        messages = getattr(sample, "messages", None)
        if not isinstance(messages, list):
            continue
        for message in messages:
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                kind = str(block.get("type") or "").lower()
                if kind not in {"image", "image_url", "video", "video_url"}:
                    continue
                for key in ("image", "path", "url", "video"):
                    value = block.get(key)
                    if isinstance(value, str) and _is_relative_media_path(value):
                        block[key] = os.path.join(base, value)
                        rewritten += 1
    return rewritten


def _absolute_without_normalizing(path: str | Path) -> str:
    """
    把路径变绝对，但**不**折叠 ``..``、**不**解析符号链接（显式即防呆）。
    为什么不用现成函数/ ``Path.resolve`` / ``Path.absolute``
    在本项目实测环境下都会把 ``..`` 规范化掉。
    """
    text = os.fspath(path)
    return text if os.path.isabs(text) else os.path.join(os.getcwd(), text)


def _is_relative_media_path(value: str) -> bool:
    """相对路径判据（与 ``resolve_messages_media_paths`` 的前缀白名单逐字一致）。"""
    return not value.startswith(("http://", "https://", "/", "data:"))


def _block_text(block: Any) -> str:
    """把 ms-swift/OpenAI 形态的 content 块渲染成纯文本（图像块 → ``<image>``）。"""
    if isinstance(block, str):
        return block
    if not isinstance(block, dict):
        return ""
    kind = str(block.get("type") or "").lower()
    if kind == "text":
        return str(block.get("text") or "")
    if kind in {"image", "image_url"}:
        return "<image>"
    if kind in {"video", "video_url"}:
        return "<video>"
    if kind == "tool_call":
        return json.dumps(
            {
                "name": block.get("name"),
                "arguments": block.get("arguments"),
            },
            ensure_ascii=False,
        )
    return ""


def _content_text(content: Any) -> str:
    """消息 ``content`` → 纯文本（``str`` 原样；list 逐块渲染；``None`` → 空串）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_block_text(block) for block in content)
    return str(content)


def _final_user_message(messages: list[Any], index: int) -> dict[str, Any]:
    """取末轮 user 消息的**浅拷贝**（内容列表深拷贝，避免改动调用方的样本）。"""
    message = messages[index]
    if not isinstance(message, dict):
        raise ValueError(f"messages[{index}] must be a JSON object, got {type(message).__name__}")
    content = message.get("content")
    if content is None:
        raise ValueError(f"messages[{index}] (user) has no content; cannot build a prompt")
    if isinstance(content, list):
        content = [dict(block) if isinstance(block, dict) else block for block in content]
    return {"role": "user", "content": content}


def _system_message(messages: list[Any]) -> list[dict[str, Any]]:
    """首条 system 消息（样本以 system 开头且内容非空时）→ 归一化后的消息列表。

    ``content`` 是 **str**（不是块列表）：ms-swift 的 system 段按字符串拼。
    """
    first = messages[0]
    if (
        isinstance(first, dict)
        and str(first.get("role") or "").lower() == "system"
        and first.get("content") is not None
    ):
        return [{"role": "system", "content": _content_text(first.get("content"))}]
    return []


def _is_media_block(block: Any) -> bool:
    """content 块是否是媒体块（媒体块原样进训练行，由 ms-swift 抽成媒体列）。"""
    return isinstance(block, dict) and str(block.get("type") or "").lower() in _MEDIA_BLOCK_TYPES


def _content_pieces(content: Any) -> list[Any]:
    """消息 ``content`` → 有序**片段**列表：文本片段是 ``str``，媒体块是原样浅拷贝。

    顺序即块在 content 列表里的原顺序（图像位置因此不丢）。``None`` → 空列表。
    """
    if content is None:
        return []
    if isinstance(content, str):
        return [content] if content else []
    if isinstance(content, list):
        pieces: list[Any] = []
        for block in content:
            if _is_media_block(block):
                pieces.append(dict(block))
            else:
                text = _block_text(block)
                if text:
                    pieces.append(text)
        return pieces
    return [str(content)]


def _tool_calls_text(message: dict[str, Any]) -> str:
    """``tool_calls`` → ``name(arguments) name(arguments)`` 单行文本（无则空串）。"""
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list) or not tool_calls:
        return ""
    rendered = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        arguments = json.dumps(function.get("arguments"), ensure_ascii=False)
        rendered.append(f"{function.get('name')}({arguments})")
    return " ".join(rendered)


def _cap_text_pieces_at(pieces: list[Any], limit: int) -> list[Any]:
    """按**文本总长**截断片段列表；媒体块不计长度、也不被丢弃。"""
    remaining = limit
    capped: list[Any] = []
    for piece in pieces:
        if not isinstance(piece, str):
            capped.append(piece)
            continue
        if remaining <= 0:
            continue
        capped.append(piece[:remaining])
        remaining -= len(piece)
    return capped


def _history_line_pieces(message: dict[str, Any]) -> list[Any]:
    """
    一条历史消息 → 有序片段（``[role] `` 前缀 + 正文 + 媒体块）；空消息 → 空列表。
    渲染规则与旧实现**逐字符一致**（不猜字段类型）：
    - ``system`` 轮 → 空列表（它单独作为 system 消息保留，不重复进历史）；
    - 正文 = ``content`` 的各块（文本原样、媒体块留在原位），两端去空白；
    - ``tool_calls`` 的 ``name(arguments)`` 用**一个空格**接在正文之后；
    - ``tool`` 轮的正文超截断；
    - 正文与图像都空 ⇒ 整条跳过。
    媒体块**不进正文文本**：它以原块形态留在原位，由 ms-swift 换成 ``<image>`` 占位并
    收进 ``images`` 列——占位与图像因此一一对应（模块 docstring「图像口径」）。
    """
    role = str(message.get("role") or "").lower()
    if role == "system":
        return []
    pieces = _content_pieces(message.get("content"))
    if pieces and isinstance(pieces[0], str):
        pieces[0] = pieces[0].lstrip()
    if pieces and isinstance(pieces[-1], str):
        pieces[-1] = pieces[-1].rstrip()
    calls = _tool_calls_text(message)
    if calls:
        if pieces and isinstance(pieces[-1], str) and pieces[-1]:
            pieces[-1] = f"{pieces[-1]} {calls}"
        else:
            pieces.append(calls)
    if role == "tool":
        pieces = _cap_text_pieces_at(pieces, _HISTORY_TOOL_RESPONSE_LIMIT)
    pieces = [piece for piece in pieces if not (isinstance(piece, str) and not piece)]
    if not pieces:
        return []
    prefix = f"[{role}] "
    if isinstance(pieces[0], str):
        pieces[0] = prefix + pieces[0]
    else:
        pieces.insert(0, prefix)
    return pieces


def _content_blocks(pieces: list[Any]) -> list[dict[str, Any]]:
    """片段列表 → ms-swift content 块列表；相邻文本并成一块（媒体块位置不变）。"""
    blocks: list[dict[str, Any]] = []
    for piece in pieces:
        if isinstance(piece, str):
            if blocks and blocks[-1]["type"] == "text":
                blocks[-1]["text"] += piece
            else:
                blocks.append({"type": "text", "text": piece})
        else:
            blocks.append(dict(piece))
    return blocks


def _history_pieces(messages: list[Any], last_user_index: int) -> list[Any]:
    """末轮 user **之前**的历史 → 有序片段（各轮渲染行用换行相连，顺序不变）。"""
    pieces: list[Any] = []
    for message in messages[:last_user_index]:
        if not isinstance(message, dict):
            continue
        line = _history_line_pieces(message)
        if not line:
            continue
        if pieces:
            pieces.append("\n")
        pieces.extend(line)
    return pieces


def _render_history_line(message: dict[str, Any]) -> str:
    """一条历史消息 → **纯文本**一行（CPT 行渲染 tool_calls 文本用，媒体块变占位）。"""
    return "".join(
        piece if isinstance(piece, str) else _block_text(piece)
        for piece in _history_line_pieces(message)
    )


def _eval_argument_text(value: Any) -> str:
    """评测模板对参数值的渲染：mapping / sequence 走 ``tojson``，其余走 ``str``。"""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _eval_tool_calls_text(tool_calls: list[Any]) -> str:
    """``tool_calls`` → 评测模板的 ``<tool_call>`` 帧文本（与 ``chat_template.jinja`` 逐字符对齐）。"""
    rendered: list[str] = []
    for position, call in enumerate(tool_calls):
        if not isinstance(call, dict):
            continue
        function = call.get("function") if isinstance(call.get("function"), dict) else call
        rendered.append(
            ("<tool_call>\n" if position == 0 else "\n<tool_call>\n")
            + f"<function={function.get('name')}>\n"
        )
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            for key, value in arguments.items():
                rendered.append(
                    f"<parameter={key}>\n{_eval_argument_text(value)}\n</parameter>\n"
                )
        rendered.append("</function>\n</tool_call>")
    return "".join(rendered)


def _eval_frame_pieces(messages: list[Any], last_user_index: int) -> list[Any]:
    """
    末轮 user 之前的轮次 + 末轮本身 → 评测题面同形的片段序列（帧写成文本）。
    逐条对齐评测侧 ``chat_template.jinja``：
    - ``user`` 轮 → ``<|im_start|>user`` + 内容 + ``<|im_end|>``（首轮的开帧由 ms-swift 加）；
    - ``assistant`` 轮 → ``<|im_start|>assistant`` + 正文 + ``<tool_call>`` 帧 + ``<|im_end|>``
    （历史轮不加 ``<think>`` 前缀——模板只给末轮之后的 assistant 加）；
    - ``tool`` 轮 → ``<|im_start|>user`` + ``<tool_response>…</tool_response>`` + ``<|im_end|>``
    （连续多条 tool 只开/关一次帧，同模板的 ``previtem`` / ``nextitem`` 判定）。
    媒体块仍以原块留在原位（真图由 ms-swift 换成占位、按顺序绑定），因此占位与图像
    一一对应、顺序即对话顺序。
    单轮样本（末轮 user 之前没有别的轮次）返回空列表：那时本函数与
    渲染出来的题面本就逐字节相同，调用方沿用原口径。
    """
    first_index = 1 if _system_message(messages) else 0
    if last_user_index <= first_index:
        return []
    pieces: list[Any] = []
    for index in range(first_index, last_user_index + 1):
        message = messages[index]
        if not isinstance(message, dict):
            raise ValueError(f"messages[{index}] must be a JSON object")
        role = str(message.get("role") or "").lower()
        if role == "user":
            if index != first_index:
                pieces.append(_EVAL_USER_OPEN)
            pieces.extend(_content_pieces(message.get("content")))
            if index != last_user_index:
                pieces.append(_EVAL_TURN_END)
        elif role == "assistant":
            text = _content_text(message.get("content")).strip()
            calls = message.get("tool_calls")
            pieces.append(_EVAL_ASSISTANT_OPEN)
            if text:
                pieces.append(text)
            if isinstance(calls, list) and calls:
                pieces.append(("\n\n" if text else "") + _eval_tool_calls_text(calls))
            pieces.append(_EVAL_TURN_END)
        elif role == "tool":
            previous = messages[index - 1] if index > first_index else None
            following = messages[index + 1] if index < last_user_index else None
            if _role_of(previous) != "tool":
                pieces.append(_EVAL_USER_OPEN)
            pieces.append(
                "<tool_response>\n"
                + _content_text(message.get("content")).strip()
                + "\n</tool_response>"
            )
            if _role_of(following) != "tool":
                pieces.append(_EVAL_TURN_END)
        else:
            raise ValueError(
                f"messages[{index}] has role {role!r}; cannot render an eval-form frame"
            )
    return pieces


def _role_of(message: Any) -> str:
    """消息的 role（小写）；非 dict / 无 role → 空串。"""
    if not isinstance(message, dict):
        return ""
    return str(message.get("role") or "").lower()


def build_ms_swift_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """graspo ``Sample.messages`` → ms-swift 可编码的消息序列（system + 单轮 user）。

    这是本模块对 ms-swift 4.5.3 消息契约的**唯一**适配点（模块 docstring 的两条实测
    约束在此落实）。产出的序列满足：

    - ``system``（若原样本首条是 system）：``content`` 为 **str**（不是块列表）。
    - ``user``：一条，内容 = **历史片段在前 + 末轮 user 的内容在后**。历史片段里
      ``assistant`` / ``tool`` 轮以文本呈现，媒体块原样留在原位 ⇒ 该样本的
      **全部图像**（历史轮 + 末轮）按原对话顺序进入这一个 content 列表，
      占位数量与图像数量相等（模块 docstring「图像口径」）。
    - 长度恒为 1 或 2，且末条是 user——SFT 侧追一条 assistant 后即成为
      ms-swift 要求的 ``(user, assistant)`` 交替对；GRPO 侧直接就是提示词。

    历史恒在**最前**（旧实现把历史文本插在末轮第一个图像块之前；语料里末轮 user 的
    content 恒为 ``[image, image, text]``，两个插入点重合 ⇒ 文本逐字符不变）。
    末轮 content 是 ``str`` 且历史非空时，历史与末轮仍用 ``\\n`` 相连（同旧口径）。

    Args:
        messages: 样本的 ``messages``（``core.schema`` 已保证非空、且末条不是 assistant）。

    Returns:
        ``[{"role": "system", "content": str}, {"role": "user", "content": str | list}]``
        或 ``[{"role": "user", ...}]``。

    Raises:
        ValueError: 消息列表里没有任何 user 轮（无法构造提示词——拒绝静默产出行）。
    """
    last_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], dict)
            and str(messages[index].get("role") or "").lower() == "user"
        ),
        None,
    )
    if last_user_index is None:
        raise ValueError("messages contains no 'user' turn; cannot build an ms-swift prompt")

    normalized: list[dict[str, Any]] = _system_message(messages)
    final_user = _final_user_message(messages, last_user_index)
    history = _history_pieces(messages, last_user_index)
    if history:
        content = final_user["content"]
        # 末轮 content 是 str 时旧实现用换行把它接在历史之后；块列表则各块接着排
        # （ms-swift 的 remove_messages_media 会把文本块原样累加、媒体块换占位）。
        separator = ["\n"] if isinstance(content, str) and content else []
        final_user["content"] = _content_blocks([*history, *separator, *_content_pieces(content)])
    normalized.append(final_user)
    return normalized


def build_eval_form_messages(messages: list[Any]) -> list[dict[str, Any]]:
    """
    graspo ``Sample.messages`` → ms-swift 行（system + 单轮 user），**题面与评测题面同形**。
    差别只有一处：历史轮的**帧**按评测侧
    ``chat_template.jinja`` 渲染成文本（``<|im_start|>assistant`` / ``<tool_call>`` /
    ``<|im_start|>user`` + ``<tool_response>``），真图仍以媒体块留在评测那个落点。
    于是 ms-swift 渲出来的 prompt 与 vLLM 评测渲出来的 prompt 逐字节相同
    （帧为什么只能写成文本：说明）。
    单轮样本与的输出完全相同（那时两条路径本就一致）。
    Args:
    messages: 样本的 ``messages``（``core.schema`` 已保证非空、且末条不是 assistant）。
    Returns:
    ``[{"role": "system", "content": str}, {"role": "user", "content": str | list}]``
    或 ``[{"role": "user", ...}]``。
    Raises:
    ValueError: 消息列表里没有任何 user 轮，或出现无法渲染成评测帧的 role。
    """
    last_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if _role_of(messages[index]) == "user"
            and not _content_text(messages[index].get("content")).strip().startswith(
                "<tool_response>"
            )
        ),
        None,
    )
    if last_user_index is None:
        raise ValueError("messages contains no 'user' turn; cannot build an ms-swift prompt")

    normalized: list[dict[str, Any]] = _system_message(messages)
    final_user = _final_user_message(messages, last_user_index)
    pieces = _eval_frame_pieces(messages, last_user_index)
    if pieces:
        final_user["content"] = _content_blocks(pieces)
    normalized.append(final_user)
    return normalized


def build_sft_rows(samples: list[Any], *, config: Any = None) -> list[dict[str, Any]]:
    """
    graspo 样本 → ms-swift SFT 行（messages 末条为 assistant 目标文本）。
    消息序列先过（system + 末轮 user，图像块保留），
    再追一条 ``{"role": "assistant", "content": <纯文本>}``。assistant 侧**必须**是
    ``str``：ms-swift 的 ``Qwen3_5Template`` 对 assistant 内容有
    - ``Template._swift_encode`` 的 ``assert response_role in {'assistant'}`` 配对约束；
    - 以及"assistant ``content`` 若是裸 JSON 字符串，``datasets`` 的 Arrow 会把它推断成
    ``Json`` 并解码为 dict"这一实测坑（``task-lora-multicard`` 复现踩坑 ③）。
    ``build_sft_target_text`` 产出的正是 Qwen 原生 XML 纯文本，两条都满足。
    """
    from graspo.ripple.parsing.xml import build_sft_target_text

    extra_columns = _chat_template_column(config) if config is not None else {}
    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        if not sample.targets:
            raise ValueError(f"samples[{index}] has no targets; cannot build an SFT row")
        target_text = build_sft_target_text(sample.targets[0].get("output") or {})
        if not target_text.strip():
            raise ValueError(
                f"samples[{index}] produced an empty SFT target text "
                "(check targets[0].output.content / tool_calls)"
            )
        messages = build_ms_swift_messages(sample.messages)
        rows.append(
            {
                MESSAGES_KEY: [*messages, {"role": "assistant", "content": target_text}],
                # 工具调用样本必须带上 ``tools`` schema——理由与
                # 同源：**评测请求恒发 tools**，ms-swift 侧
                # 只有在行里有该列时才会把 tools 渲染进 system 段
                # （``StdTemplateInputs.from_dict`` 读 ``tools`` →
                # ``Template._preprocess_tools`` → ``_get_system``/``_jinja_encode``）。
                # 缺列 ⇒ 训练 system 段比评测**短 441 token**（4.5.3 实测：1970 vs 2411），
                # 训练与推理的上下文错配。列名与 ``json.dumps`` 编码**逐字复用 GRPO 行**，
                # ⛔ 不另造写法（4.5.3 实测字符串列由上游 ``agent_template._parse_json``
                # 解析，与行内 Python list 等价）。
                **(
                    {GRASPO_TOOLS_COLUMN: json.dumps(sample.tools, ensure_ascii=False)}
                    if getattr(sample, "tools", None)
                    else {}
                ),
                **extra_columns,
            }
        )
    return rows


def build_grpo_rows(samples: list[Any], *, config: Any = None) -> list[dict[str, Any]]:
    """
    graspo 样本 → ms-swift GRPO 行（提示词 + ``targets`` 奖励列）。
    GRPO 只喂提示词：completion 由 ms-swift 现场采样（这正是 RL 与 SFT 的区别）。
    提示词过——RL 的题面要与**评测题面同形**
    （帧按评测模板渲染、真图在评测那个落点），否则模型学到的是另一段上下文。
    ``content=null`` 与相对图像路径的规整与 SFT 侧同源（单一真相源）。
    ``targets`` 以 JSON 字符串承载，避免 ms-swift 数据集层对嵌套结构做非预期展开。
    """
    extra_columns = _chat_template_column(config) if config is not None else {}
    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        if not sample.messages:
            raise ValueError(f"samples[{index}] has no messages; cannot build a GRPO prompt")
        if not sample.targets:
            raise ValueError(
                f"samples[{index}] has no targets; the graspo reward needs them "
                "(refusing to build a GRPO row that would train on a constant reward)"
            )
        rows.append(
            {
                MESSAGES_KEY: build_eval_form_messages(sample.messages),
                GRASPO_TARGETS_COLUMN: json.dumps(sample.targets, ensure_ascii=False),
                # 工具调用样本必须带上 ``tools`` schema：奖励适配器在 tool-call
                # 路径上把它交给严格 XML 解析器做 required 参数校验（native 侧
                # 走 ``Sample.tools``，同源）。没有工具的样本不带该列，奖励
                # 适配器按 ``None`` 透明降级。
                **(
                    {GRASPO_TOOLS_COLUMN: json.dumps(sample.tools, ensure_ascii=False)}
                    if getattr(sample, "tools", None)
                    else {}
                ),
                **extra_columns,
            }
        )
    return rows


def _flatten_blocks(messages: list[Any]) -> list[dict[str, Any]]:
    """
    把样本的全部消息内容摊平成 ms-swift 的 content 块列表（顺序不变）。
    文本块原样保留为 ``{"type": "text", "text": ...}``；媒体块（``image`` /
    ``image_url`` / ``video`` / ``video_url`` / ``audio`` / ``audio_url``）**原样透传**——
    ms-swift 的 ``StdTemplateInputs.remove_messages_media`` 会扫描**每条**消息的
    content 列表、把它们抽成 ``images``/``videos``/``audios`` 数据集列，并在原位留下
    ``<image>`` / ``<video>`` / ``<audio>`` 占位。因此"多模态通路可用"不需要我们
    自己拼媒体列：把块放回 content 里交给上游即可（不重复实现上游职责）。
    """
    blocks: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, str):
            if content:
                blocks.append({"type": "text", "text": content})
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    blocks.append(dict(block))
                elif isinstance(block, str):
                    blocks.append({"type": "text", "text": block})
        # content 为 None（ELAM 的工具调用轮）或其它类型：由 tool_calls 分支处理
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list) and tool_calls:
            rendered = _render_history_line(message)
            if rendered:
                blocks.append({"type": "text", "text": rendered})
    return blocks


def build_cpt_rows(samples: list[Any], *, config: Any = None) -> list[dict[str, Any]]:
    """
    graspo 样本 → ms-swift **CPT（预训练）** 行。
    行形态取自 ms-swift 4.5.3 **官方预训练数据格式**
    （§Pre-training）：
    .. code-block:: json
    {"messages": [{"role": "assistant", "content": "Pre-trained text goes here"}]}
    多模态样本额外把媒体块留在 content 里 ⇒ ms-swift 抽出 ``images`` / ``videos``
    列（"所有训练都支持多模态"这一范围约束因此在 CPT 通道上同样成立）。
    **★ 数据口径（不得误读）**：本函数把一条**指令形态的样本**（ELAM V5 / ARD 形态）
    摊平成**一条纯文本续训行**，目的是让 CPT 通道**能跑通一步**（判据 A1–A6），
    **不是**"CPT 语料已就绪"。真正的预训练语料是本期未决事项，见工作包 report §⑤
    （用户 2026-09-18 拍板：CPT 只判跑通、语料问题"回头再说"，**不得为此造语料**）。
    文本 = 全部消息内容（含 ``<image>`` 等占位）+ 首条 target 的答案文本。
    答案文本用 :func:生成——
    与 SFT 通道**同一个函数**（单一真相源），不另写一套渲染。
    Raises:
    ValueError: 某条样本摊平后没有任何文本（拒绝产出空行去"训练"）。
    """
    from graspo.ripple.parsing.xml import build_sft_target_text

    extra_columns = _chat_template_column(config) if config is not None else {}
    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        blocks = _flatten_blocks(sample.messages)
        if sample.targets:
            target_text = build_sft_target_text(sample.targets[0].get("output") or {})
            if target_text.strip():
                blocks.append({"type": "text", "text": target_text})
        if not any(
            block.get("type") == "text" and str(block.get("text") or "").strip() for block in blocks
        ):
            raise ValueError(
                f"samples[{index}] produced no plain text; refusing to write an empty "
                "CPT row (an all-empty corpus would train on padding only)"
            )
        rows.append({MESSAGES_KEY: [{"role": "assistant", "content": blocks}], **extra_columns})
    return rows


def build_opd_rows(samples: list[Any], *, config: Any = None) -> list[dict[str, Any]]:
    """
    graspo 样本 → ms-swift **OPD（on-policy 蒸馏）** 行 = **纯提示词**。
    OPD 与 GRPO 同属"completion 由学生现场采样"的一类，因此数据集只喂提示词；
    差别是**不带 ``targets`` 奖励列**——GKD 的
    监督信号来自教师模型的现场 logits，不是 graspo 奖励函数。带一个没人消费的
    ``targets`` 列等于制造"看起来生效、实际被忽略"的假配置。
    除 ``targets`` 外的列与 GRPO **一致**：带工具的样本照带 ``tools`` 列，列名与
    ``json.dumps`` 编码逐字复用 SFT/GRPO 行（缺列则工具 schema 不进 system 段，
    M039 实测：学生只回裸工具名、prompt 1941 vs 2382 token）。
    提示词同样过——相对媒体路径、``content=null``
    配对这两条 4.5.3 实测约束在此**复用同一次修复**。
    """
    extra_columns = _chat_template_column(config) if config is not None else {}
    rows: list[dict[str, Any]] = []
    for index, sample in enumerate(samples):
        if not sample.messages:
            raise ValueError(f"samples[{index}] has no messages; cannot build an OPD prompt")
        rows.append(
            {
                MESSAGES_KEY: build_ms_swift_messages(sample.messages),
                # 工具调用样本必须带上 ``tools`` schema：列名与 ``json.dumps`` 编码逐字复用
                # SFT/GRPO 行（单一真相源），取值同源 ``sample.tools``。缺列 ⇒ ms-swift
                # 不会把工具定义渲染进 system 段（``StdTemplateInputs.from_dict`` →
                # ``_preprocess_tools`` → ``_get_system``），学生只回裸工具名、参数永不被监督。
                **(
                    {GRASPO_TOOLS_COLUMN: json.dumps(sample.tools, ensure_ascii=False)}
                    if getattr(sample, "tools", None)
                    else {}
                ),
                **extra_columns,
            }
        )
    return rows


def write_rows(path: str | Path, rows: list[dict[str, Any]]) -> int:
    """把行写成 JSONL；返回写入条数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def prepare_ms_swift_dataset(
    config: Any,
    *,
    stage: Stage,
    work_dir: str | Path,
) -> str:
    """
    → ms-swift 数据集文件路径（本次运行的隔离目录内）。
    流程（四步，逐项显式）：读样本 → **把相对媒体路径解析为绝对路径** → 按 stage 建行
    → 写盘。第二步是 F-3 的修复落点：ms-swift 按 cwd 打开图像路径，只在写盘前解析
    成绝对路径才能与容器 cwd 解耦（模块 docstring「ms-swift 4.5.3 的消息契约」第 1 条）。
    Args:
    config: ``GraspoConfig`` 实例（只用 ``data.train_path``）。
    stage: ``"sft"`` / ``"rlhf"`` / ``"cpt"`` / ``"opd"``——决定行形态
    （CPT = 纯文本续训行；OPD = 纯提示词行；SFT = 提示词 + 目标答案；
    RLHF = 提示词 + 奖励用 ``targets`` 列）。
    work_dir: 本次运行的隔离目录（数据集是运行产物，不写回源码树）。
    Returns:
    写好的 JSONL 路径。
    Raises:
    SystemExit: 输入文件不存在 / 无样本（边界校验，失败即退出，不静默用空数据训练）。
    """
    source = Path(str(config.data.train_path or ""))
    if not source.is_file():
        raise SystemExit(f"data.train_path does not exist: {source}")

    samples = load_graspo_samples(source)
    # 锚点与 native 后端逐字一致：相对媒体路径相对**数据文件所在目录**解析
    # ）。
    rewritten = resolve_sample_media_paths(samples, source.parent)
    logger.info(
        "msswift dataset: resolved %d relative media path(s) against %s", rewritten, source.parent
    )
    # 「题目构成比例」旋钮（2026-12-22 主席裁定）：题目 id → 该题在训练表里出现几次。
    # RL 表是"提示词行"，所以「重复」= 把这道题的行多写几份进数据集 —— 与 native 侧
    # 题表展开**同一个函数、同一条语义**，不另造一套采样/权重机制。
    # 缺省/空 ⇒ 训练表逐项不变（与不配置**逐位一致**）。
    # ⚠ 2026-12-22 追加：在跑的 12-17/12-21 那批 801 步臂都是 ``backend: msswift``，
    # 只在 native 生效的旋钮对它们零作用 ⇒ 接到这里。**只允许 RL 用它**：这条边界由
    # 配置校验守，
    # 不在这里再判一次 stage（⛔ 同一件事只有一处判据）。
    samples = expand_samples_by_repeat_count(samples, config.data.sample_repeat_counts)
    builders = {
        "sft": build_sft_rows,
        "rlhf": build_grpo_rows,
        "cpt": build_cpt_rows,
        "opd": build_opd_rows,
    }
    builder = builders.get(stage)
    if builder is None:
        raise ValueError(f"stage must be one of {sorted(builders)}, got {stage!r}")
    rows = builder(samples, config=config)
    target = Path(work_dir) / f"ms_swift_{stage}.jsonl"
    write_rows(target, rows)
    return str(target)
