import sys
import shutil
import uuid
from pathlib import Path

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture
def tmp_path():
    """Diretório temporário de teste dentro do repositório, removido ao final."""
    root = Path(__file__).resolve().parent / ".pytest-work"
    root.mkdir(exist_ok=True)
    path = root / uuid.uuid4().hex
    path.mkdir()
    yield path
    shutil.rmtree(path)
    if not any(root.iterdir()):
        root.rmdir()
