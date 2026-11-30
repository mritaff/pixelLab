"""
Filtros no domínio da frequência: G(u, v) = H(u, v) · F(u, v).

D(u, v) é a distância até o centro do espectro e D0 é a frequência de corte, ambas em
pixels do espectro da imagem preenchida (2M x 2N), como no Gonzalez & Woods.

Fluxo para o app (a FFT da imagem só muda quando a imagem muda):
    spectrum = image_spectrum(image)                   # uma vez por imagem
    H = gaussian_transfer(image.shape, d0)             # a cada mudança de parâmetro
    result = filter_spectrum(spectrum, H, image.shape)
"""
from functools import lru_cache

import cv2
import numpy as np
import scipy.fft as sfft


def _padded_shape(shape: tuple[int, ...]) -> tuple[int, int]:
    """Menor tamanho >= 2M x 2N que é rápido para a FFT (só fatores 2, 3 e 5)."""
    return cv2.getOptimalDFTSize(2 * shape[0]), cv2.getOptimalDFTSize(2 * shape[1])


@lru_cache(maxsize=8)
def _axes(shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Eixos de frequência u (P) e v (Q/2 + 1, só v >= 0: a FFT de uma imagem real é
    simétrica, então rfft calcula apenas essa metade). A origem fica em [0, 0]
    (espectro não centralizado).

    fftfreq/rfftfreq dão ciclos por pixel; multiplicar por 2M e 2N converte para a escala
    do livro, de modo que D0 não depende do arredondamento feito em _padded_shape.
    """
    m, n = shape
    p, q = _padded_shape(shape)
    u = (np.fft.fftfreq(p) * 2 * m).astype(np.float32)
    v = (np.fft.rfftfreq(q) * 2 * n).astype(np.float32)
    return u, v


def _check_cutoff(d0: float) -> None:
    if d0 <= 0:
        raise ValueError("a frequência de corte deve ser maior que zero")


def gaussian_transfer(shape: tuple[int, ...], d0: float, highpass: bool = False) -> np.ndarray:
    """
    Passa-baixa gaussiano: H = exp(−D² / 2·D0²). Passa-alta: 1 − H.
    Em D = D0, o passa-baixa vale 0,607. A transição suave não gera ringing.

    É separável, exp(−(u² + v²)/2D0²) = exp(−u²/2D0²) · exp(−v²/2D0²), então calcula só
    P + Q/2 exponenciais e combina com um produto externo.

    `shape` é o formato da imagem (M, N, ...). Retorna float32 de formato (P, Q/2 + 1).
    """
    _check_cutoff(d0)
    u, v = _axes(tuple(shape[:2]))
    k = np.float32(-1 / (2 * d0 ** 2))
    h = np.exp(u ** 2 * k)[:, None] * np.exp(v ** 2 * k)[None, :]
    return 1 - h if highpass else h


def butterworth_transfer(shape: tuple[int, ...], d0: float, order: int,
                         highpass: bool = False) -> np.ndarray:
    """
    Passa-baixa de Butterworth: H = 1 / (1 + (D / D0)^2n).
    Passa-alta: 1 − H, que é igual a 1 / (1 + (D0 / D)^2n), sem a divisão por zero em D = 0.

    Em D = D0, H = 0,5 para qualquer ordem. Quanto maior a ordem n, mais abrupta é a
    transição (mais próxima do filtro ideal) e maior o ringing.

    Usa (D / D0)^2n = (D² / D0²)^n, então não precisa de raiz quadrada.
    `shape` é o formato da imagem (M, N, ...). Retorna float32 de formato (P, Q/2 + 1).
    """
    _check_cutoff(d0)
    if order < 1:
        raise ValueError("a ordem do filtro deve ser pelo menos 1")
    u, v = _axes(tuple(shape[:2]))
    d2 = (u ** 2)[:, None] + (v ** 2)[None, :]
    with np.errstate(over="ignore"):   # overflow -> inf -> H = 0, que é o valor correto
        h = 1 / (1 + (d2 * np.float32(1 / d0 ** 2)) ** order)
    return 1 - h if highpass else h


def image_spectrum(image: np.ndarray) -> np.ndarray:
    """
    FFT da imagem preenchida com zeros até pelo menos 2M x 2N (evita o erro de wraparound).
    Em cor, os canais vão juntos: retorna complex64 de formato (P, Q/2 + 1, C).

    Só as M linhas reais passam pela FFT de linhas (rfft no eixo 1); o preenchimento das
    outras P − M linhas é feito implicitamente por n=P na FFT de colunas.
    Depende só da imagem: calcule uma vez e guarde.
    """
    p, q = _padded_shape(image.shape)
    x = image.astype(np.float32)
    if x.ndim == 2:
        x = x[:, :, None]
    rows = sfft.rfft(x, n=q, axis=1, workers=-1)
    return sfft.fft(rows, n=p, axis=0, workers=-1)


def filter_spectrum(spectrum: np.ndarray, transfer: np.ndarray,
                    shape: tuple[int, ...]) -> np.ndarray:
    """
    Multiplica o espectro por H, calcula a FFT inversa e recorta a região M x N original.
    Só as M linhas recortadas passam pela FFT inversa de linhas.

    Por causa do preenchimento com zeros, as bordas da imagem escurecem no passa-baixa
    e são realçadas no passa-alta.

    Retorna o resultado em float32, sem saturação, no formato da imagem original.
    """
    m, n = shape[:2]
    q = _padded_shape(tuple(shape[:2]))[1]
    product = spectrum * transfer[:, :, None]
    cols = sfft.ifft(product, axis=0, workers=-1, overwrite_x=True)[:m]
    result = sfft.irfft(cols, n=q, axis=1, workers=-1)[:, :n]
    return result.reshape(shape)


def spectrum_magnitude(spectrum: np.ndarray) -> np.ndarray:
    """|F| média dos canais, só a metade v >= 0. Também depende só da imagem: pode ir no cache."""
    return np.abs(spectrum).mean(axis=2)


def apply_transfer(image: np.ndarray, transfer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Atalho que faz tudo de uma vez (sem cache): FFT, multiplicação por H e FFT inversa.

    Retorna (resultado em float, sem saturação; |F| média dos canais, só a metade v >= 0).
    """
    spectrum = image_spectrum(image)
    return filter_spectrum(spectrum, transfer, image.shape), spectrum_magnitude(spectrum)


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
