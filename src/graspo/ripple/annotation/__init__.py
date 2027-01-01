"""标注模块（Annotation）：rollout 完成后对 completion 的逐字符结构标注。"""

from graspo.ripple.annotation.char_tag import CharTag
from graspo.ripple.annotation.labeler import AnnotationInput, AnnotationResult, annotate

__all__ = ["CharTag", "AnnotationInput", "AnnotationResult", "annotate"]
