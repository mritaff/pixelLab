from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


TILE = 256   # lado dos blocos processados em paralelo


def _adaptive_median_block(image: np.ndarray, max_ksize: int) -> np.ndarray:
    """Algoritmo da mediana adaptativa sobre um bloco da imagem (veja adaptive_median)."""
    result = image.copy()
    pending = np.ones(image.shape, dtype=bool)   # pixels que ainda não passaram no estágio A

    for ksize in range(3, max_ksize + 1, 2):
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        zmin = cv2.erode(image, kernel)          # mínimo da vizinhança
        zmax = cv2.dilate(image, kernel)         # máximo da vizinhança
        zmed = cv2.medianBlur(image, ksize)

        passed_a = pending & (zmin < zmed) & (zmed < zmax)
        is_impulse = (image <= zmin) | (image >= zmax)
        np.copyto(result, zmed, where=passed_a & is_impulse)   # estágio B

        pending &= ~passed_a
        if not pending.any():
            break

    # Janela máxima atingida: a saída é a mediana da última janela calculada
    np.copyto(result, zmed, where=pending)
    return result


def adaptive_median(image: np.ndarray, max_ksize: int = 7) -> tuple[np.ndarray, int]:
    """
    Filtro adaptativo de mediana (Gonzalez & Woods). Para cada pixel, com janela inicial 3x3:

      Estágio A: se zmin < zmed < zmax, a mediana não é impulso -> vai para o estágio B.
                 Senão, aumenta a janela; se ela passar de max_ksize, a saída é zmed.
      Estágio B: se zmin < zxy < zmax, o pixel não é impulso -> a saída é zxy (preservado).
                 Senão, a saída é zmed.

    Remove ruído sal e pimenta preservando mais detalhes que a mediana comum. Janelas
    máximas maiores suportam densidades de ruído maiores.

    Em vez de percorrer pixel a pixel, cada tamanho de janela é calculado para a imagem toda
    e usado só nos pixels ainda pendentes. A imagem é dividida em blocos, com uma margem que
    contém toda a vizinhança, para usar vários núcleos e parar cedo nos blocos já resolvidos.
    Em cor, cada canal é filtrado separadamente.

    Retorna (imagem filtrada, quantidade de valores que foram alterados).
    """
    if max_ksize < 3 or max_ksize % 2 == 0:
        raise ValueError("o tamanho máximo da janela deve ser ímpar e pelo menos 3")

    h, w = image.shape[:2]
    margin = max_ksize // 2
    result = np.empty_like(image)

    def process_tile(corner: tuple[int, int]) -> None:
        y, x = corner
        top, left = max(y - margin, 0), max(x - margin, 0)
        block = image[top:y + TILE + margin, left:x + TILE + margin].copy()
        filtered = _adaptive_median_block(block, max_ksize)
        target = result[y:y + TILE, x:x + TILE]
        target[...] = filtered[y - top:y - top + target.shape[0], x - left:x - left + target.shape[1]]

    with ThreadPoolExecutor() as pool:
        list(pool.map(process_tile, [(y, x) for y in range(0, h, TILE) for x in range(0, w, TILE)]))
    return result, int(np.count_nonzero(result != image))
