"""Regras puras compartilhadas pela interface e pelos testes sem display."""
import math

from core.models import Param, Process


def snap_to_step(text: str, param: Param, current: float) -> float:
    """Valida e ajusta o texto ao intervalo e ao passo do parâmetro."""
    try:
        value = float(text.strip().replace(",", "."))
        if not math.isfinite(value) or param.step <= 0:
            return current
        steps = round((value - param.min) / param.step)
        value = min(max(round(param.min + steps * param.step, 9), param.min), param.max)
    except (ValueError, ZeroDivisionError):
        return current

    return int(round(value)) if param.kind == "int" else float(value)


def main_image_size(width: int, height: int, panels: int) -> int:
    """Limita o tamanho das imagens pela largura e altura disponíveis."""
    panels = max(panels, 1)
    available_width = max(width - 48, 0)
    size_width = min(max(int(available_width / panels), 200), 640)
    size_height = min(max(int(height * 0.5), 200), 640)
    return min(size_width, size_height)


def unavailable_reason(process: Process, is_gray: bool) -> str | None:
    """Explica por que o processo não está disponível para o tipo de imagem."""
    if process.available_for(is_gray):
        return None
    if not process.color:
        return "disponível apenas para imagens em escala de cinza (marque 'Converter para escala de cinza')"
    if not process.gray:
        return "disponível apenas para imagens coloridas"
    return None


def history_label(index: int, step_name: str, params_text: str) -> str:
    """Formata uma linha do histórico, incluindo parâmetros quando existirem."""
    label = f"{index}. {step_name}"
    return f"{label}  ({params_text})" if params_text else label
