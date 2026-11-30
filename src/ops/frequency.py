"""
Filtros no domínio da frequência: G(u, v) = H(u, v) · F(u, v).

D(u, v) é a distância até o centro do espectro e D0 é a frequência de corte, ambas em
pixels do espectro da imagem preenchida (2M x 2N), como no Gonzalez & Woods.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


def _padded_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    """Menor tamanho >= 2M x 2N que é rápido para a FFT (só fatores 2, 3 e 5)."""
    return cv2.getOptimalDFTSize(2 * shape[0]), cv2.getOptimalDFTSize(2 * shape[1])


def distance_grid(shape: tuple[int, ...]) -> np.ndarray:
    """
    D(u, v) = √(u² + v²), só para v >= 0: a FFT de uma imagem real é simétrica, então
    rfft2 calcula apenas essa metade. A origem fica em [0, 0] (espectro não centralizado).
    """
    m, n = shape[:2]
    p, q = _padded_shape(shape)
    # fftfreq/rfftfreq dão ciclos por pixel; multiplicar por 2M e 2N converte para a escala
    # do livro, de modo que D0 não depende do arredondamento feito em _padded_shape
    u = np.fft.fftfreq(p) * 2 * m
    v = np.fft.rfftfreq(q) * 2 * n
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


def gaussian_transfer(distance: np.ndarray, d0: float, highpass: bool = False) -> np.ndarray:
    """
    Passa-baixa gaussiano: H = exp(−D² / 2·D0²). Passa-alta: 1 − H.
    Em D = D0, o passa-baixa vale 0,607. A transição suave não gera ringing.
    """
    if d0 <= 0:
        raise ValueError("a frequência de corte deve ser maior que zero")
    h = np.exp(-distance ** 2 / (2 * d0 ** 2))
    return 1 - h if highpass else h


def butterworth_transfer(distance: np.ndarray, d0: float, order: int,
                         highpass: bool = False) -> np.ndarray:
    """
    Passa-baixa de Butterworth: H = 1 / (1 + (D / D0)^2n).
    Passa-alta: 1 − H, que é igual a 1 / (1 + (D0 / D)^2n), sem a divisão por zero em D = 0.

    Em D = D0, H = 0,5 para qualquer ordem. Quanto maior a ordem n, mais abrupta é a
    transição (mais próxima do filtro ideal) e maior o ringing.
    """
    if d0 <= 0:
        raise ValueError("a frequência de corte deve ser maior que zero")
    if order < 1:
        raise ValueError("a ordem do filtro deve ser pelo menos 1")
    h = 1 / (1 + (distance / d0) ** (2 * order))
    return 1 - h if highpass else h


def apply_transfer(image: np.ndarray, transfer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Aplica H à imagem (em cor, a cada canal separadamente):
      1. preenche com zeros até pelo menos 2M x 2N, para evitar o erro de wraparound;
      2. calcula a FFT e multiplica por H;
      3. calcula a FFT inversa e recorta a região M x N original.

    Por causa do preenchimento com zeros, as bordas da imagem escurecem no passa-baixa
    e são realçadas no passa-alta.

    Retorna (resultado em float, sem saturação; |F| média dos canais, só a metade v >= 0).
    """
    m, n = image.shape[:2]
    padded = _padded_shape(image.shape)
    transfer = transfer.astype(np.float32)
    channels = image[:, :, None] if image.ndim == 2 else image

    def filter_channel(c: int) -> tuple[np.ndarray, np.ndarray]:
        spectrum = np.fft.rfft2(channels[:, :, c].astype(np.float32), padded)
        filtered = np.fft.irfft2(spectrum * transfer, padded)[:m, :n]
        return filtered, np.abs(spectrum)

    with ThreadPoolExecutor() as pool:   # um canal por thread
        filtered, magnitudes = zip(*pool.map(filter_channel, range(channels.shape[2])))
    result = np.stack(filtered, axis=2).reshape(image.shape)
    return result, sum(magnitudes) / len(magnitudes)


def to_uint8(values: np.ndarray) -> np.ndarray:
    """Arredonda e satura em [0, 255]."""
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def signed_display(values: np.ndarray) -> np.ndarray:
    """Reescala valores com sinal para [0, 255]: zero vira cinza médio."""
    limit = np.abs(values).max() or 1
    return to_uint8(values / limit * 127.5 + 127.5)


def _centered(half: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """
    Reconstrói o espectro completo a partir da metade v >= 0, usando |F(−u, −v)| = |F(u, v)|,
    centraliza a origem e limita o tamanho ao da imagem.
    """
    q = _padded_shape(shape)[1]
    mirrored = np.roll(half[::-1], 1, axis=0)        # linha u -> linha −u
    left = mirrored[:, 1:(q - 1) // 2 + 1][:, ::-1]  # colunas v < 0
    full = np.fft.fftshift(np.concatenate([half, left], axis=1))
    return cv2.resize(full, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


def spectrum_display(magnitude: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Espectro centralizado em escala logarítmica, log(1 + |F|), reescalado para [0, 255]."""
    log = np.log1p(_centered(magnitude, shape))
    return to_uint8(log / (log.max() or 1) * 255)


def transfer_display(transfer: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Função de transferência centralizada (0 = preto, 1 = branco)."""
    return to_uint8(_centered(transfer.astype(np.float32), shape) * 255)
