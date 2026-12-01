import sys
from pathlib import Path


def resource_path(relative: str) -> str:
    """Resolve o caminho de um recurso no código-fonte ou no executável."""
    base = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parents[1]
    return str(base / relative)
