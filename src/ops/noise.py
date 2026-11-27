import numpy as np


def gaussian_noise(image: np.ndarray, sigma: float, mean: float = 0.0, seed: int | None = None) -> np.ndarray:
    """
    Ruído aditivo gaussiano: g(x, y) = f(x, y) + η(x, y), com η ~ N(mean, sigma²).

    sigma controla a intensidade (espalhamento) do ruído e mean desloca a
    distribuição (mean > 0 clareia, mean < 0 escurece). O resultado é saturado
    em [0, 255]. Em imagens coloridas, cada canal recebe ruído independente.
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(mean, sigma, image.shape)
    noisy = image.astype(np.float64) + noise
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def salt_and_pepper(image: np.ndarray, density: float, salt_ratio: float = 0.5, seed: int | None = None) -> tuple[np.ndarray, int, int]:
    """
    Ruído impulsivo: uma fração `density` dos pixels é substituída por 255 (sal)
    ou 0 (pimenta).

    salt_ratio é a proporção de sal entre os pixels afetados:
    1 = só sal, 0 = só pimenta, 0.5 = metade de cada.
    Em imagens coloridas, o pixel inteiro (todos os canais) vira branco ou preto.

    Retorna (imagem com ruído, quantidade de pixels de sal, quantidade de pixels de pimenta).
    """
    if not 0 <= density <= 1:
        raise ValueError("a densidade deve estar entre 0 e 1")
    if not 0 <= salt_ratio <= 1:
        raise ValueError("a proporção de sal deve estar entre 0 e 1")

    rng = np.random.default_rng(seed)
    h, w = image.shape[:2]

    affected = rng.random((h, w)) < density
    is_salt = rng.random((h, w)) < salt_ratio
    salt = affected & is_salt
    pepper = affected & ~is_salt

    result = image.copy()
    result[salt] = 255      # em imagem colorida, a máscara 2D atinge os 3 canais
    result[pepper] = 0
    return result, int(salt.sum()), int(pepper.sum())