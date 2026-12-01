import cv2
import numpy as np

def threshold(image: np.ndarray, value: int) -> np.ndarray:
    """Limiarização: pixels acima de `value` viram 255, o resto vira 0."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    _, result = cv2.threshold(image, value, 255, cv2.THRESH_BINARY)
    return result


def _apply_lut(image: np.ndarray, curve) -> np.ndarray:
    # Converte a curva (256 valores float) em tabela uint8 e aplica.
    # Em imagem colorida, a mesma tabela é aplicada em cada canal.
    lut = np.clip(np.rint(curve), 0, 255).astype(np.uint8)
    return cv2.LUT(image, lut)


def log_transformation(image: np.ndarray, gain: float = 1.0) -> np.ndarray:
    """
    Transformação logarítmica: s = c * log(1 + r), com r em [0, 255].

    A curva é escalada por 255 / log(256) para que, com c = 1, a saída
    ocupe exatamente [0, 255]. Com c > 1 os tons claros saturam em 255;
    com c < 1 a imagem fica mais escura.
    """
    r = np.arange(256, dtype=np.float64)
    s = gain * np.log1p(r) * (255.0 / np.log(256.0))
    return _apply_lut(image, s)


def power_law_transformation(image: np.ndarray, gain: float = 1.0, gamma: float = 1.0) -> np.ndarray:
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

def histogram(image: np.ndarray):
    """Histograma de intensidades (256 posições) de uma imagem em cinza."""
    return np.bincount(image.ravel(), minlength=256)


def channel_histograms(image: np.ndarray) -> np.ndarray:
    """Calcula histogramas por canal: (1, 256) em cinza ou (3, 256) em BGR."""
    channels = image[:, :, None] if image.ndim == 2 else image
    return np.stack([
        np.bincount(channels[:, :, channel].ravel(), minlength=256)
        for channel in range(channels.shape[2])
    ])


def histogram_equalization(image: np.ndarray):
    """
    Equalização de histograma (somente escala de cinza).

    Usa a distribuição acumulada (CDF) como função de transformação:
    s = round(255 * CDF(r)), em que CDF(r) é a fração de pixels com valor <= r.

    Retorna (imagem equalizada, histograma antes, histograma depois).
    """
    if image.ndim != 2:
        raise ValueError("equalização de histograma requer imagem em escala de cinza")

    hist_before = histogram(image)
    cdf = np.cumsum(hist_before) / image.size
    result = _apply_lut(image, 255.0 * cdf)

    return result, hist_before, histogram(result)


def intensity_slicing(image: np.ndarray, a: int, b: int, keep_background: bool = True, highlight: int = 255) -> np.ndarray:
    """
    Fatiamento por intensidade: destaca os pixels com valor em [a, b].

    Pixels dentro da faixa recebem `highlight`. Os de fora mantêm o valor
    original (keep_background=True) ou viram 0 (keep_background=False).
    Imagens coloridas são convertidas para cinza antes.
    """
    if a > b:
        a, b = b, a
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    r = np.arange(256, dtype=np.float64)
    background = r if keep_background else np.zeros(256)
    s = np.where((r >= a) & (r <= b), highlight, background)
    return _apply_lut(image, s)