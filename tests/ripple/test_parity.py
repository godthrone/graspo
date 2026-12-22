"""公式 A 核心算法（graspo.ripple.group_decision，需 torch）的单元测试。"""

import pytest

torch = pytest.importorskip("torch", exc_type=ImportError)

from graspo.ripple.group_decision import lower_median  # noqa: E402


def test_lower_median_matches_torch_median_for_even_group():
    values = [0.0, 0.2, 0.4, 1.0]

    assert lower_median(values) == pytest.approx(torch.tensor(values).median().item())
    assert lower_median(values) == 0.2
