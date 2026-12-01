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
        Param("gain", "Ganho c", "float", default=1.0, min=0.01, max=10, step=0.01),
        Param("gamma", "Gama γ", "float", default=1.0, min=0.01, max=10, step=0.01),
    ]),
    Process("Transformação logarítmica", run_log, [
        Param("gain", "Ganho c", "float", default=1.0, min=0.01, max=10, step=0.01),
    ]),

    ),

    # --- Filtros Espaciais ---
    *_in("Filtros",
    Process("Gradiente de Sobel", run_sobel, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=3, max=7, step=2),  # OpenCV só aceita 3, 5 e 7
    ]),
    Process("Máscara de aguçamento", run_unsharp, [
        Param("ksize", "Tamanho do kernel", "int", default=5, min=1, max=51, step=2),
        Param("weight", "Peso", "float", default=0.5, min=0.0, max=10.0, step=0.01), # Pesos altos podem gerar halos e amplificar o ruído.
        Param("sigma", "Sigma σ (0 = auto)", "float", default=0, min=0, max=10, step=0.01),
    ]),
    Process("Máximo", run_max, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=51, step=2)
    ]),
    Process("Média gaussiana", run_gaussian, [
        Param("ksize", "Tamanho do kernel", "int", default=5, min=1, max=51, step=2),
        Param("sigma", "Sigma σ (0 = auto)", "float", default=0, min=0, max=10, step=0.01)
    ]),
    Process("Mediana", run_median, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=51, step=2)
    ]),
    Process("Mediana adaptativa", run_adaptive_median, [
        Param("max_ksize", "Janela máxima", "int", default=7, min=3, max=51, step=2),
    ]),
    Process("Mínimo", run_min, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=51, step=2)
    ]),
    Process("Realce por Laplaciano", run_laplacian, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=3, max=51, step=2),
        Param("weight", "Peso c", "float", default=1.0, min=0.0, max=5.0, step=0.01),
    ]),
    ),

    # --- Filtros no Domínio da Frequência ---
    *_in("Frequência",
    Process("Passa-alta Butterworth", run_butterworth_highpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
        Param("order", "Ordem n", "int", default=2, min=1, max=20, step=1),
    ]),
    Process("Passa-alta gaussiano", run_gaussian_highpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
    ]),
    Process("Passa-baixa Butterworth", run_butterworth_lowpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
        Param("order", "Ordem n", "int", default=2, min=1, max=20, step=1),
    ]),
    Process("Passa-baixa gaussiano", run_gaussian_lowpass, [
        Param("d0", "Freq. de corte D0", "int", default=60, min=1, max=1000, step=1),
    ]),
    ),

    # --- Ruídos ---
    *_in("Ruído",
    Process("Ruído gaussiano", run_gaussian_noise, [
        Param("sigma", "Intensidade (desvio padrão σ)", "float", default=20, min=0, max=255, step=0.1),
        Param("mean", "Média μ", "float", default=0, min=-255, max=255, step=0.1),
    ]),
    Process("Ruído sal", run_salt, [
        Param("density", "Densidade", "float", default=0.05, min=0, max=1, step=0.001),
    ]),
    Process("Ruído pimenta", run_pepper, [
        Param("density", "Densidade", "float", default=0.05, min=0, max=1, step=0.001),
    ]),
    Process("Ruído sal e pimenta", run_salt_and_pepper, [
        Param("density", "Densidade", "float", default=0.05, min=0, max=1, step=0.001),
        Param("salt_ratio", "Proporção de sal", "float", default=0.5, min=0, max=1, step=0.01),
    ]),
    ),
]

_DESCRIPTIONS = {
    "Decomposição HSV": "Converte a imagem para HSV e exibe matiz, saturação e valor como imagens em cinza.",
    "Decomposição RGB": "Separa a imagem BGR em três imagens em cinza, uma para cada canal R, G e B.",
    "Equalização de histograma": "Redistribui as intensidades pela CDF: s = round(255·CDF(r)); exibe histogramas e médias antes e depois.",
    "Fatiamento por intensidade": "Destaca intensidades no intervalo [A, B]; preserva ou zera o fundo conforme a opção.",
    "Limiarização": "Binariza a imagem: valores acima de k viram 255 e os demais viram 0.",
    "Transformação de potência": "Aplica s = c·r^γ, com r normalizado; γ < 1 clareia e γ > 1 escurece.",
    "Transformação logarítmica": "Aplica s = c·log(1 + r), expandindo tons escuros e comprimindo os claros.",
    "Gradiente de Sobel": "Calcula Gx e Gy e exibe a magnitude M = √(Gx² + Gy²), que destaca bordas.",
    "Máscara de aguçamento": "Realça detalhes com g = f + w·(f − suavizada); pesos altos podem gerar halos e amplificar ruído.",
    "Máximo": "Substitui cada pixel pelo maior valor da vizinhança, expandindo regiões claras.",
    "Média gaussiana": "Suaviza a imagem com média ponderada por uma gaussiana; sigma = 0 escolhe o valor automaticamente.",
    "Mediana": "Substitui cada pixel pela mediana da vizinhança, reduzindo ruído impulsivo e preservando bordas.",
    "Mediana adaptativa": "Aumenta a janela até a mediana deixar de ser um impulso; janelas maiores tratam mais ruído sal e pimenta.",
    "Mínimo": "Substitui cada pixel pelo menor valor da vizinhança, escurecendo e reduzindo regiões claras.",
    "Realce por Laplaciano": "Realça detalhes com g = f − c·∇²f; também exibe o Laplaciano ajustado por min-máx.",
    "Passa-alta Butterworth": "Aplica H = 1 − 1/(1 + (D/D0)^(2n)); preserva bordas e detalhes, com transição controlada por n.",
    "Passa-alta gaussiano": "Aplica H = 1 − exp(−D²/(2D0²)); realça bordas e detalhes com transição suave.",
    "Passa-baixa Butterworth": "Aplica H = 1/(1 + (D/D0)^(2n)); suaviza a imagem e a ordem n controla a nitidez do corte.",
    "Passa-baixa gaussiano": "Aplica H = exp(−D²/(2D0²)); suaviza sem ringing, com D0 controlando a frequência de corte.",
    "Ruído gaussiano": "Soma ruído N(μ, σ²) aos pixels e satura o resultado entre 0 e 255.",
    "Ruído sal": "Substitui aleatoriamente uma fração definida pela densidade por pixels brancos (255).",
    "Ruído pimenta": "Substitui aleatoriamente uma fração definida pela densidade por pixels pretos (0).",
    "Ruído sal e pimenta": "Substitui pixels por branco ou preto; densidade controla quantos e proporção de sal divide os dois tipos.",
}

for _process in PROCESSES:
    if not _process.description:
        _process.description = _DESCRIPTIONS.get(_process.name, "")


def available_processes(is_gray: bool) -> list[Process]:
    return [p for p in PROCESSES if p.available_for(is_gray)]