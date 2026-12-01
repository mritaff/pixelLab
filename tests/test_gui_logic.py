import pytest

from core.models import Param, Process, ProcessResult
from gui.logic import history_label, main_image_size, snap_to_step, unavailable_reason


def empty_process(name, *, gray=True, color=True):
    return Process(name, lambda image: ProcessResult(image), gray=gray, color=color)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("-1", 0.0),
        ("1.5", 1.0),
        ("127", 127),
        (" 127 ", 127),
        ("1e2", 100),
        ("0,5", 0.5),
        ("0.30000000000000004", 0.3),
    ],
)
def test_snap_to_step_clamps_and_parses_numeric_text(text, expected):
    param = Param("value", "Valor", kind="float", min=0, max=1, step=0.1)
    if isinstance(expected, int):
        param = Param("value", "Valor", kind="int", min=0, max=255, step=1)
    assert snap_to_step(text, param, current=0.7) == expected


@pytest.mark.parametrize("text", ["abc", "", "nan", "inf"])
def test_snap_to_step_keeps_current_for_invalid_or_non_finite_text(text):
    param = Param("value", "Valor", min=0, max=1, step=0.1)
    assert snap_to_step(text, param, current=0.4) == 0.4


def test_snap_to_step_keeps_odd_kernel_sizes_within_bounds():
    param = Param("ksize", "Janela", kind="int", min=3, max=7, step=2)
    assert snap_to_step("3", param, 5) == 3
    assert snap_to_step("4", param, 5) == 3
    assert snap_to_step("6", param, 5) == 7
    assert snap_to_step("2", param, 5) == 3
    assert snap_to_step("8", param, 5) == 7


@pytest.mark.parametrize(
    ("width", "height", "panels", "expected"),
    [
        (1366, 768, 2, 384),
        (1366, 768, 3, 384),
        (1920, 1080, 2, 540),
        (1920, 1080, 3, 540),
    ],
)
def test_main_image_size_respects_width_and_height(width, height, panels, expected):
    size = main_image_size(width, height, panels)
    assert size == expected
    assert size * panels <= width - 48
    assert size <= height * 0.5


def test_unavailable_reason_matches_image_type():
    gray_only = empty_process("Cinza", gray=True, color=False)
    color_only = empty_process("Cor", gray=False, color=True)

    assert unavailable_reason(gray_only, is_gray=True) is None
    assert unavailable_reason(gray_only, is_gray=False) == (
        "disponível apenas para imagens em escala de cinza "
        "(marque 'Converter para escala de cinza')"
    )
    assert unavailable_reason(color_only, is_gray=False) is None
    assert unavailable_reason(color_only, is_gray=True) == (
        "disponível apenas para imagens coloridas"
    )


def test_history_label_includes_optional_parameter_text():
    assert history_label(2, "Sobel", "Janela = 3") == "2. Sobel  (Janela = 3)"
    assert history_label(1, "RGB", "") == "1. RGB"
