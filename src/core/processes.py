"""
Registro dos processos disponíveis no programa.

Cada função run_* adapta uma função de processamento ao formato
ProcessResult. Para adicionar um processo, escreva o run_* e
acrescente um Process na lista PROCESSES.
"""
import threading

import numpy as np

from ops import color
from ops import frequency
from ops import intensity
from ops import noise
from ops import restoration
from ops import spatial
from core.models import Param, Process, ProcessResult


# --- módulo "color" ----------------------------------------------------------

def run_rgb(image):
    r, g, b = color.split_rgb(image)
    return ProcessResult(None, images={"R": r, "G": g, "B": b})


def run_hsv(image):
    h, s, v = color.split_hsv(image)
    return ProcessResult(None, images={"H": h, "S": s, "V": v})


# --- módulo "intensity" ----------------------------------------------------------

def run_threshold(image, k):
    return ProcessResult(intensity.threshold(image, k))


def run_log(image, gain):
    return ProcessResult(intensity.log_transformation(image, gain))


def run_gamma(image, gain, gamma):
    return ProcessResult(intensity.power_law_transformation(image, gain, gamma))


def run_equalization(image):
    eq, before, after = intensity.histogram_equalization(image)
    return ProcessResult(
        eq,
        histograms={"Antes": before, "Depois": after},
        info={
            "Média antes": round(float(image.mean()), 2),
            "Média depois": round(float(eq.mean()), 2),
        },
    )


def run_slicing(image, a, b, keep_background):
    return ProcessResult(intensity.intensity_slicing(image, a, b, keep_background))

# --- módulo "noise" ----------------------------------------------------------

def run_gaussian_noise(image, sigma, mean):
    noisy = noise.gaussian_noise(image, sigma, mean)
    added = noisy.astype(np.float64) - image   # ruído efetivo, após a saturação
    return ProcessResult(noisy, info={
        "Média do ruído efetivo": round(float(added.mean()), 2),
        "Desvio padrão do ruído efetivo": round(float(added.std()), 2),
    })


def _impulse_result(image, density, salt_ratio):
    noisy, n_salt, n_pepper = noise.salt_and_pepper(image, density, salt_ratio)
    total = image.shape[0] * image.shape[1]
    info = {}
    if salt_ratio > 0:
        info["Pixels com sal"] = f"{n_salt} ({100 * n_salt / total:.2f}%)"
    if salt_ratio < 1:
        info["Pixels com pimenta"] = f"{n_pepper} ({100 * n_pepper / total:.2f}%)"
    return ProcessResult(noisy, info=info)


def run_salt(image, density):
    return _impulse_result(image, density, salt_ratio=1.0)


def run_pepper(image, density):
    return _impulse_result(image, density, salt_ratio=0.0)


def run_salt_and_pepper(image, density, salt_ratio):
    return _impulse_result(image, density, salt_ratio)

# --- módulo "spatial" --------------------------------------------------------

def run_gaussian(image, ksize, sigma):
    return ProcessResult(spatial.gaussian_filter(image, ksize, sigma))

def run_median(image, ksize):
    return ProcessResult(spatial.median_filter(image, ksize))

def run_min(image, ksize):
    return ProcessResult(spatial.min_filter(image, ksize))

def run_max(image, ksize):
    return ProcessResult(spatial.max_filter(image, ksize))

def run_unsharp(image, weight, ksize, sigma):
    return ProcessResult(spatial.unsharp_mask(image, weight, ksize, sigma))

def run_laplacian(image, ksize, weight):
    enhanced, lap = spatial.laplacian_enhance(image, ksize | 1, weight)
    return ProcessResult(enhanced, images={"Laplaciano ajustado": lap})

def run_sobel(image, ksize):
    magnitude, gx, gy, peak = spatial.sobel_gradient(image, ksize | 1)
    return ProcessResult(
        magnitude,
        images={"Gx (horizontal)": gx, "Gy (vertical)": gy},
        info={"Magnitude máxima (antes do ajuste)": round(peak, 2)},
    )

# --- módulo "restoration" ----------------------------------------------------

def run_adaptive_median(image, max_ksize):
    filtered, changed = restoration.adaptive_median(image, max_ksize | 1)
    return ProcessResult(filtered, info={
        "Valores alterados": f"{changed} ({100 * changed / image.size:.2f}%)",
    })

# --- módulo "frequency" ------------------------------------------------------

# (imagem, F, |F|) da última imagem processada. Ao mexer nos sliders só H muda,
# então a FFT direta da imagem é reaproveitada.
_spectrum_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
_spectrum_lock = threading.Lock()


def _image_spectrum(image):
    global _spectrum_cache
    with _spectrum_lock:  # prévias antigas e atuais podem acessar o cache simultaneamente
        cached = _spectrum_cache
        if cached is not None and cached[0].shape == image.shape and np.array_equal(cached[0], image):
            return cached[1], cached[2]
        spectrum = frequency.image_spectrum(image)
        magnitude = frequency.spectrum_magnitude(spectrum)
        _spectrum_cache = (image.copy(), spectrum, magnitude)
        return spectrum, magnitude


def _frequency_result(image, transfer, highpass):
    spectrum, magnitude = _image_spectrum(image)
    filtered = frequency.filter_spectrum(spectrum, transfer, image.shape)
    images = {
        "Espectro da entrada": frequency.spectrum_display(magnitude, image.shape),
        "Filtro H": frequency.transfer_display(transfer, image.shape),
        "Espectro filtrado": frequency.spectrum_display(magnitude * transfer, image.shape),
    }
    if highpass:   # a saída principal satura os valores negativos em 0
        images["Resultado ajustado"] = frequency.signed_display(filtered)
    return ProcessResult(frequency.to_uint8(filtered), images=images)


def _run_gaussian_frequency(image, d0, highpass):
    transfer = frequency.gaussian_transfer(image.shape, d0, highpass)
    return _frequency_result(image, transfer, highpass)


def _run_butterworth(image, d0, order, highpass):
    transfer = frequency.butterworth_transfer(image.shape, d0, order, highpass)
    return _frequency_result(image, transfer, highpass)


def run_gaussian_lowpass(image, d0):
    return _run_gaussian_frequency(image, d0, highpass=False)


def run_gaussian_highpass(image, d0):
    return _run_gaussian_frequency(image, d0, highpass=True)


def run_butterworth_lowpass(image, d0, order):
    return _run_butterworth(image, d0, order, highpass=False)


def run_butterworth_highpass(image, d0, order):
    return _run_butterworth(image, d0, order, highpass=True)

# --- Registro ----------------------------------------------------------

def _in(category: str, *processes: Process) -> tuple[Process, ...]:
    """Marca todos os processos com a categoria e os devolve (para usar com *)."""
    for p in processes:
        p.category = category
    return processes


PROCESSES = [
    # --- Espaço de Cor ---
    *_in("Decomposição",
    Process("Decomposição HSV", run_hsv, gray=False),
    Process("Decomposição RGB", run_rgb, gray=False),
    ),

    # --- Transformações de Intensidade e Histograma ---
    *_in("Transformação",
    Process("Equalização de histograma", run_equalization, color=False),
    Process("Fatiamento por intensidade", run_slicing, [
        Param("a", "Início A", "int", default=100, min=0, max=255),
        Param("b", "Fim B", "int", default=150, min=0, max=255),
        Param("keep_background", "Preservar fundo", "bool", default=True),
    ]),
    Process("Limiarização", run_threshold, [
        Param("k", "Limiar k", "int", default=128, min=0, max=255),
    ]),
    Process("Transformação de potência", run_gamma, [
        Param("gain", "Ganho c", "float", default=1.0, min=0.1, max=5, step=0.1),
        Param("gamma", "Gama γ", "float", default=1.0, min=0.1, max=5, step=0.1),
    ]),
    Process("Transformação logarítmica", run_log, [
        Param("gain", "Ganho c", "float", default=1.0, min=0.1, max=5, step=0.1),
    ]),

    ),

    # --- Filtros Espaciais ---
    *_in("Filtros",
    Process("Gradiente de Sobel", run_sobel, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=3, max=7, step=2),  # OpenCV só aceita 3, 5 e 7
    ]),
    Process("Máscara de aguçamento", run_unsharp, [
        Param("ksize", "Tamanho do kernel", "int", default=5, min=1, max=31, step=2),
        Param("weight", "Peso", "float", default=0.5, min=0.0, max=5.0, step=0.1), # Máximo 3 porque depois disso o contraste fica muito agressivo e gera halos visíveis e amplifica o ruído da imagem
        Param("sigma", "Sigma σ (0 = auto)", "float", default=0, min=0, max=10, step=0.1),
    ]),
    Process("Máximo", run_max, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=31, step=2)
    ]),
    Process("Média gaussiana", run_gaussian, [
        Param("ksize", "Tamanho do kernel", "int", default=5, min=1, max=31, step=2),
        Param("sigma", "Sigma σ (0 = auto)", "float", default=0, min=0, max=10, step=0.1)
    ]),
    Process("Mediana", run_median, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=31, step=2)
    ]),
    Process("Mediana adaptativa", run_adaptive_median, [
        Param("max_ksize", "Janela máxima", "int", default=7, min=3, max=31, step=2),
    ]),
    Process("Mínimo", run_min, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=31, step=2)
    ]),
    Process("Realce por Laplaciano", run_laplacian, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=3, max=31, step=2),
        Param("weight", "Peso c", "float", default=1.0, min=0.0, max=3.0, step=0.1),
    ]),
    ),

    # --- Filtros no Domínio da Frequência ---
    *_in("Frequência",
    Process("Passa-alta Butterworth", run_butterworth_highpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
        Param("order", "Ordem n", "int", default=2, min=1, max=10, step=1),
    ]),
    Process("Passa-alta gaussiano", run_gaussian_highpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
    ]),
    Process("Passa-baixa Butterworth", run_butterworth_lowpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
        Param("order", "Ordem n", "int", default=2, min=1, max=10, step=1),
    ]),
    Process("Passa-baixa gaussiano", run_gaussian_lowpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
    ]),
    ),

    # --- Ruídos ---
    *_in("Ruído",
    Process("Ruído gaussiano", run_gaussian_noise, [
        Param("sigma", "Intensidade (desvio padrão σ)", "float", default=20, min=0, max=100, step=1),
        Param("mean", "Média μ", "float", default=0, min=-100, max=100, step=1),
    ]),
    Process("Ruído sal", run_salt, [
        Param("density", "Densidade", "float", default=0.05, min=0, max=0.5, step=0.01),
    ]),
    Process("Ruído pimenta", run_pepper, [
        Param("density", "Densidade", "float", default=0.05, min=0, max=0.5, step=0.01),
    ]),
    Process("Ruído sal e pimenta", run_salt_and_pepper, [
        Param("density", "Densidade", "float", default=0.05, min=0, max=0.5, step=0.01),
        Param("salt_ratio", "Proporção de sal", "float", default=0.5, min=0, max=1, step=0.05),
    ]),
    ),
]


def available_processes(is_gray: bool) -> list[Process]:
    return [p for p in PROCESSES if p.available_for(is_gray)]