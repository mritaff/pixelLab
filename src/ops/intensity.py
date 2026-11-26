import cv2
import numpy as np

def threshold(image, value):
    """Limiarização: pixels acima de `value` viram 255, o resto vira 0."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, result = cv2.threshold(image, value, 255, cv2.THRESH_BINARY)
    return result


def _apply_lut(image, curve):
    # Converte a curva (256 valores float) em tabela uint8 e aplica.
    # Em imagem colorida, a mesma tabela é aplicada em cada canal.
    lut = np.clip(np.rint(curve), 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def log_transformation(image, gain=1.0):
    """
    Transformação logarítmica: s = c * log(1 + r), com r em [0, 255].

    A curva é escalada por 255 / log(256) para que, com c = 1, a saída
    ocupe exatamente [0, 255]. Com c > 1 os tons claros saturam em 255;
    com c < 1 a imagem fica mais escura.
    """
    r = np.arange(256, dtype=np.float64)
    s = gain * np.log1p(r) * (255.0 / np.log(256.0))
    return _apply_lut(image, s)


def power_law_transformation(image, gain=1.0, gamma=1.0):
    """
    Transformação de potência (gama): s = c * r^γ, com r normalizado em [0, 1].

    γ < 1 clareia (expande os tons escuros), γ > 1 escurece.
    O resultado é multiplicado por 255 e saturado em [0, 255].
    """
    if gamma <= 0:
        raise ValueError("gamma deve ser maior que zero")

    r = np.arange(256, dtype=np.float64) / 255.0
    s = gain * np.power(r, gamma) * 255.0
    return _apply_lut(image, s)