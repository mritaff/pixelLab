import numpy as np
import pytest
from scipy import fft, ndimage

from core.models import ProcessResult
from core.processes import PROCESSES
from ops import frequency, noise


BY_NAME = {process.name: process for process in PROCESSES}


@pytest.fixture(scope="module")
def synthetic_images():
    y, x = np.indices((64, 64))
    gray = ((7 * x + 11 * y + (x * y) % 31) % 256).astype(np.uint8)
    color = np.stack((gray, np.roll(gray, 1, axis=0), 255 - gray), axis=2)
    return gray, color


def assert_close_uint8(actual, expected, tolerance=1):
    difference = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
    assert difference.max() <= tolerance


@pytest.mark.parametrize("threshold", [127, 0, 255])
def test_threshold_matches_direct_reference(synthetic_images, threshold):
    gray, _ = synthetic_images
    result = BY_NAME["Limiarização"].apply(gray, k=threshold)
    expected = np.where(gray > threshold, 255, 0).astype(np.uint8)
    np.testing.assert_array_equal(result.image, expected)


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("Transformação logarítmica", {"gain": 1}),
        ("Transformação logarítmica", {"gain": 2}),
        ("Transformação de potência", {"gain": 1, "gamma": 0.5}),
        ("Transformação de potência", {"gain": 1, "gamma": 2}),
    ],
)
@pytest.mark.parametrize("image_index", [0, 1], ids=["cinza", "cor"])
def test_intensity_transforms_match_direct_formula(synthetic_images, name, values, image_index):
    image = synthetic_images[image_index]
    source = image.astype(np.float64)
    if name == "Transformação logarítmica":
        expected = values["gain"] * np.log1p(source) * (255 / np.log(256))
    else:
        normalized = source / 255
        expected = values["gain"] * normalized ** values["gamma"] * 255
    expected = np.clip(np.rint(expected), 0, 255).astype(np.uint8)
    result = BY_NAME[name].apply(image, **values)
    np.testing.assert_array_equal(result.image, expected)


@pytest.mark.parametrize("keep_background", [True, False])
def test_intensity_slicing_respects_background_option(synthetic_images, keep_background):
    gray, _ = synthetic_images
    result = BY_NAME["Fatiamento por intensidade"].apply(
        gray, a=100, b=150, keep_background=keep_background)
    expected = np.where(
        (gray >= 100) & (gray <= 150),
        255,
        gray if keep_background else 0,
    ).astype(np.uint8)
    np.testing.assert_array_equal(result.image, expected)


def test_equalization_histograms_and_constant_input(synthetic_images):
    gray, _ = synthetic_images
    result = BY_NAME["Equalização de histograma"].apply(gray)
    assert isinstance(result, ProcessResult)
    assert result.histograms["Antes"].sum() == gray.size
    assert result.histograms["Depois"].sum() == gray.size
    cumulative = np.cumsum(result.histograms["Depois"]) / gray.size
    ideal = np.arange(1, 257) / 256
    assert np.max(np.abs(cumulative - ideal)) <= 2 / 256

    constant = np.full((32, 32), 73, dtype=np.uint8)
    constant_result = BY_NAME["Equalização de histograma"].apply(constant)
    assert np.all(constant_result.image == 255)
    assert constant_result.histograms["Antes"].sum() == constant.size


def test_gaussian_median_minimum_and_maximum_match_scipy(synthetic_images):
    gray, _ = synthetic_images
    gaussian = BY_NAME["Média gaussiana"].apply(gray, ksize=5, sigma=1.2).image
    gaussian_reference = ndimage.gaussian_filter(
        gray.astype(np.float64), sigma=1.2, radius=2, mode="mirror")
    assert_close_uint8(gaussian, np.clip(np.rint(gaussian_reference), 0, 255).astype(np.uint8))

    interior = np.s_[2:-2, 2:-2]
    filters = (
        ("Mediana", ndimage.median_filter),
        ("Mínimo", ndimage.minimum_filter),
        ("Máximo", ndimage.maximum_filter),
    )
    for name, reference_filter in filters:
        actual = BY_NAME[name].apply(gray, ksize=5).image
        expected = reference_filter(gray, size=5, mode="nearest")
        np.testing.assert_array_equal(actual[interior], expected[interior])


def test_unsharp_mask_matches_sharpening_formula(synthetic_images):
    gray, _ = synthetic_images
    weight, ksize, sigma = 0.7, 5, 1.2
    blurred = ndimage.gaussian_filter(
        gray.astype(np.float64), sigma=sigma, radius=ksize // 2, mode="mirror")
    expected = np.clip(np.rint(gray + weight * (gray - blurred)), 0, 255).astype(np.uint8)
    actual = BY_NAME["Máscara de aguçamento"].apply(
        gray, weight=weight, ksize=ksize, sigma=sigma).image
    assert_close_uint8(actual, expected)


def test_laplacian_matches_book_kernel_and_adjusted_display(synthetic_images):
    gray, _ = synthetic_images
    kernel = np.ones((3, 3), dtype=np.float64)
    kernel[1, 1] = -8
    laplacian = ndimage.convolve(gray.astype(np.float64), kernel, mode="mirror")
    expected = np.clip(np.rint(gray.astype(np.float64) - laplacian), 0, 255).astype(np.uint8)
    result = BY_NAME["Realce por Laplaciano"].apply(gray, ksize=3, weight=1)
    assert_close_uint8(result.image, expected)

    adjusted = result.images["Laplaciano ajustado"]
    assert adjusted.min() == 0
    assert adjusted.max() == 255
    normalized = (laplacian - laplacian.min()) * 255 / np.ptp(laplacian)
    assert_close_uint8(adjusted, normalized.astype(np.uint8))


def test_sobel_matches_scipy_and_vertical_step_direction():
    y, x = np.indices((64, 64))
    image = ((5 * x + 3 * y + (x * y) % 19) % 256).astype(np.uint8)
    gx = ndimage.sobel(image.astype(np.float64), axis=1, mode="mirror")
    gy = ndimage.sobel(image.astype(np.float64), axis=0, mode="mirror")
    magnitude = np.hypot(gx, gy)
    expected = np.rint(magnitude * 255 / magnitude.max()).astype(np.uint8)
    result = BY_NAME["Gradiente de Sobel"].apply(image, ksize=3)
    assert_close_uint8(result.image[1:-1, 1:-1], expected[1:-1, 1:-1])

    step = np.zeros((64, 64), dtype=np.uint8)
    step[:, 32:] = 255
    step_gx = ndimage.sobel(step.astype(np.float64), axis=1, mode="mirror")
    step_gy = ndimage.sobel(step.astype(np.float64), axis=0, mode="mirror")
    assert np.abs(step_gx).max() > 0
    assert np.abs(step_gy).max() == 0


def _frequency_reference(image, d0, model, order=1, highpass=False):
    height, width = image.shape
    padded_shape = (2 * height, 2 * width)
    u = np.fft.fftfreq(padded_shape[0]) * (2 * height)
    v = np.fft.rfftfreq(padded_shape[1]) * (2 * width)
    distance_squared = u[:, None] ** 2 + v[None, :] ** 2
    if model == "gaussian":
        transfer = np.exp(-distance_squared / (2 * d0**2))
    else:
        transfer = 1 / (1 + (distance_squared / d0**2) ** order)
    if highpass:
        transfer = 1 - transfer
    spectrum = fft.rfft2(image.astype(np.float64), s=padded_shape)
    filtered = fft.irfft2(spectrum * transfer, s=padded_shape)[:height, :width]
    return np.clip(np.rint(filtered), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("name", "values", "model", "highpass"),
    [
        ("Passa-baixa gaussiano", {"d0": 12}, "gaussian", False),
        ("Passa-alta gaussiano", {"d0": 12}, "gaussian", True),
        ("Passa-baixa Butterworth", {"d0": 12, "order": 2}, "butterworth", False),
        ("Passa-alta Butterworth", {"d0": 12, "order": 2}, "butterworth", True),
    ],
)
def test_frequency_processes_match_independent_fft_reference(
    synthetic_images, name, values, model, highpass
):
    gray, _ = synthetic_images
    expected = _frequency_reference(gray, values["d0"], model, values.get("order", 1), highpass)
    actual = BY_NAME[name].apply(gray, **values).image
    assert_close_uint8(actual, expected)


def test_frequency_cutoff_values_and_low_cutoff_effect(synthetic_images):
    gray, _ = synthetic_images
    gaussian = frequency.gaussian_transfer(gray.shape, d0=8)
    butterworth = frequency.butterworth_transfer(gray.shape, d0=8, order=3)
    assert gaussian[8, 0] == pytest.approx(np.exp(-0.5), abs=1e-6)
    assert butterworth[8, 0] == pytest.approx(0.5, abs=1e-6)

    low = BY_NAME["Passa-baixa gaussiano"].apply(gray, d0=1).image
    assert low.var() < gray.var()
    edge = np.zeros((64, 64), dtype=np.uint8)
    edge[:, 32:] = 255
    high = BY_NAME["Passa-alta gaussiano"].apply(edge, d0=1).image
    assert high[:, :20].max() == 0
    assert high[:, 30:35].max() > 0


def test_noise_statistics_and_untouched_pixels():
    image = np.full((512, 512), 128, dtype=np.uint8)
    gaussian = BY_NAME["Ruído gaussiano"].apply(image, sigma=18, mean=7).image
    difference = gaussian.astype(np.float64) - image
    assert difference.mean() == pytest.approx(7, abs=0.25)
    assert difference.std() == pytest.approx(18, abs=0.3)

    salt = BY_NAME["Ruído sal"].apply(image, density=0.12).image
    pepper = BY_NAME["Ruído pimenta"].apply(image, density=0.08).image
    assert np.mean(salt == 255) == pytest.approx(0.12, abs=0.003)
    assert np.mean(pepper == 0) == pytest.approx(0.08, abs=0.003)
    assert np.all(salt[(salt != 255)] == 128)
    assert np.all(pepper[(pepper != 0)] == 128)

    salt_pepper = BY_NAME["Ruído sal e pimenta"].apply(
        image, density=0.2, salt_ratio=0.35).image
    salt_count = np.count_nonzero(salt_pepper == 255)
    pepper_count = np.count_nonzero(salt_pepper == 0)
    affected = salt_count + pepper_count
    assert affected / image.size == pytest.approx(0.2, abs=0.003)
    assert salt_count / affected == pytest.approx(0.35, abs=0.01)
    assert np.all(salt_pepper[(salt_pepper != 255) & (salt_pepper != 0)] == 128)


def test_adaptive_median_reduces_noise_and_handles_maximum_window_three():
    y, x = np.indices((64, 64))
    clean = ((3 * x + 2 * y) % 256).astype(np.uint8)
    noisy, _, _ = noise.salt_and_pepper(clean, density=0.05, seed=7)
    filtered = BY_NAME["Mediana adaptativa"].apply(noisy, max_ksize=7).image
    assert np.mean((filtered.astype(float) - clean) ** 2) < np.mean(
        (noisy.astype(float) - clean) ** 2)

    constant = np.full((32, 32), 128, dtype=np.uint8)
    impulses = constant.copy()
    impulses[10, 10] = 0
    impulses[20, 20] = 255
    window_three = BY_NAME["Mediana adaptativa"].apply(impulses, max_ksize=3).image
    np.testing.assert_array_equal(window_three, constant)
