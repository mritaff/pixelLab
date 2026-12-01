from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class ProcessResult:
    """O que um processo devolve para a interface exibir."""
    image: np.ndarray | None                                    # saída principal
    images: dict[str, np.ndarray] = field(default_factory=dict)  # imagens acessórias
    histograms: dict[str, np.ndarray] = field(default_factory=dict)
    info: dict[str, Any] = field(default_factory=dict)          # métricas em texto


@dataclass
class Param:
    """
    Parâmetro ajustável de um processo.

    kind define o controle que a interface cria:
      "int" / "float" -> slider entre min e max, com passo step
      "bool"          -> checkbox
      "choice"        -> lista de opções (choices)
    """
    name: str          # nome do argumento na função
    label: str         # texto exibido
    kind: str = "float"
    default: Any = 0
    min: float = 0
    max: float = 1
    step: float = 1
    choices: list[str] = field(default_factory=list)


# Categorias exibidas no menu Processos e no dropdown da tela de processos
CATEGORIES = ("Decomposição", "Transformação", "Filtros", "Frequência", "Ruído")


@dataclass
class Process:
    """Descreve um processo: nome no menu, função, parâmetros e tipos de imagem aceitos."""
    name: str
    run: Callable[..., ProcessResult]
    params: list[Param] = field(default_factory=list)
    gray: bool = True    # disponível para imagem em cinza
    color: bool = True   # disponível para imagem colorida
    category: str = ""   # uma das CATEGORIES (preenchida em processes.py)
    description: str = ""

    def available_for(self, is_gray: bool) -> bool:
        return self.gray if is_gray else self.color

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def apply(self, image: np.ndarray, **values) -> ProcessResult:
        # Parâmetros não informados usam o valor padrão
        return self.run(image, **(self.defaults() | values))