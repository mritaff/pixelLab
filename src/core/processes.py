"""
Registro dos processos disponíveis no programa.

Cada função run_* adapta uma função de processamento ao formato
ProcessResult. Para adicionar um processo, escreva o run_* e
acrescente um Process na lista PROCESSES.
"""
from ops import color
from ops import intensity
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

# --- Registro ----------------------------------------------------------

PROCESSES = [
    # --- Espaço de Cor ---
    Process("Decomposição HSV", run_hsv, gray=False),
    Process("Decomposição RGB", run_rgb, gray=False),

    # --- Transformações de Intensidade e Histograma ---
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

    # --- Filtros Espaciais ---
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
    Process("Mínimo", run_min, [
        Param("ksize", "Tamanho do kernel", "int", default=3, min=1, max=31, step=2)
    ]),
]


def available_processes(is_gray: bool) -> list[Process]:
    return [p for p in PROCESSES if p.available_for(is_gray)]