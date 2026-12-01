import inspect

import numpy as np
import pytest

from core.models import CATEGORIES, ProcessResult
from core.processes import PROCESSES
from ops import frequency, intensity, noise, restoration, spatial


@pytest.fixture(scope="module")
def synthetic_images():
    rng = np.random.default_rng(2026)
    y, x = np.indices((48, 64))
    gray = np.clip(3 * x + 2 * y + rng.normal(0, 5, (48, 64)), 0, 255).astype(np.uint8)
    color = np.stack((
        gray,
        np.clip(gray.astype(np.int16) // 2 + 40, 0, 255).astype(np.uint8),
        np.clip(255 - gray.astype(np.int16), 0, 255).astype(np.uint8),
    ), axis=2)
    return ((gray, True), (color, False))


def assert_result_shape(result, image):
    assert isinstance(result, ProcessResult)
    for output in ([result.image] if result.image is not None else []) + list(result.images.values()):
        assert isinstance(output, np.ndarray)
        assert output.dtype == np.uint8
        assert output.shape[:2] == image.shape[:2]
        assert output.ndim in (2, 3)
    for histogram in result.histograms.values():
        assert isinstance(histogram, np.ndarray)
        assert histogram.shape == (256,)


@pytest.mark.parametrize("process", PROCESSES, ids=lambda process: process.name)
def test_registered_processes_accept_defaults_and_parameter_bounds(process, synthetic_images):
    for image, is_gray in synthetic_images:
        if not process.available_for(is_gray):
            continue
        assert_result_shape(process.apply(image), image)
        for param in process.params:
            bounds = (False, True) if param.kind == "bool" else (param.min, param.max)
            for value in bounds:
                values = {param.name: value}
                assert_result_shape(process.apply(image, **values), image)


def test_small_images_support_largest_spatial_windows():
    images = (
        np.arange(64, dtype=np.uint8).reshape(8, 8),
        np.stack([np.arange(64, dtype=np.uint8).reshape(8, 8)] * 3, axis=2),
    )
    for process in PROCESSES:
        param = next((p for p in process.params if p.name in ("ksize", "max_ksize")), None)
        if param is None:
            continue
        for image in images:
            if process.available_for(image.ndim == 2):
                result = process.apply(image, **{param.name: param.max})
                assert_result_shape(result, image)


def test_requested_parameter_ranges_and_steps():
    expected = {
        "Transformação logarítmica": {"gain": (0.01, 10, 0.01)},
        "Transformação de potência": {
            "gain": (0.01, 10, 0.01), "gamma": (0.01, 10, 0.01),
        },
        "Máscara de aguçamento": {
            "ksize": (1, 51, 2), "weight": (0.0, 10.0, 0.01), "sigma": (0, 10, 0.01),
        },
        "Média gaussiana": {"ksize": (1, 51, 2), "sigma": (0, 10, 0.01)},
        "Mediana": {"ksize": (1, 51, 2)},
        "Mínimo": {"ksize": (1, 51, 2)},
        "Máximo": {"ksize": (1, 51, 2)},
        "Mediana adaptativa": {"max_ksize": (3, 51, 2)},
        "Realce por Laplaciano": {
            "ksize": (3, 51, 2), "weight": (0.0, 5.0, 0.01),
        },
        "Passa-alta Butterworth": {"order": (1, 20, 1)},
        "Passa-baixa Butterworth": {"order": (1, 20, 1)},
        "Ruído gaussiano": {
            "sigma": (0, 255, 0.1), "mean": (-255, 255, 0.1),
        },
        "Ruído sal": {"density": (0, 1, 0.001)},
        "Ruído pimenta": {"density": (0, 1, 0.001)},
        "Ruído sal e pimenta": {
            "density": (0, 1, 0.001), "salt_ratio": (0, 1, 0.01),
        },
    }
    by_name = {process.name: process for process in PROCESSES}
    for process_name, parameters in expected.items():
        process = by_name[process_name]
        actual = {
            param.name: (param.min, param.max, param.step)
            for param in process.params
        }
        for param_name, bounds in parameters.items():
            assert actual[param_name] == bounds


def test_registration_categories_names_and_run_parameters():
    names = [process.name for process in PROCESSES]
    assert len(names) == len(set(names))
    for process in PROCESSES:
        assert process.category
        assert process.category in CATEGORIES
        parameters = list(inspect.signature(process.run).parameters)
        assert parameters[0] == "image"
        assert set(parameters[1:]) == {param.name for param in process.params}
        assert process.description


def test_threshold_and_equalization_properties():
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    thresholded = intensity.threshold(image, 127)
    assert set(np.unique(thresholded)) <= {0, 255}

    equalized, before, after = intensity.histogram_equalization(image)
    assert before.sum() == image.size
    assert after.sum() == image.size
    assert equalized.dtype == np.uint8


def test_channel_histograms_cover_gray_and_bgr_pixels():
    gray = np.array([[0, 0, 255], [128, 128, 255]], dtype=np.uint8)
    gray_hist = intensity.channel_histograms(gray)
    assert gray_hist.shape == (1, 256)
    assert gray_hist.sum() == gray.size
    assert gray_hist[0, 0] == 2 and gray_hist[0, 255] == 2

    color = np.stack((gray, np.full_like(gray, 10), np.full_like(gray, 20)), axis=2)
    color_hist = intensity.channel_histograms(color)
    assert color_hist.shape == (3, 256)
    np.testing.assert_array_equal(color_hist.sum(axis=1), np.full(3, gray.size))
    assert color_hist[1, 10] == gray.size and color_hist[2, 20] == gray.size


def test_zero_weight_filters_are_identity():
    image = np.random.default_rng(42).integers(0, 256, (48, 64), dtype=np.uint8)
    enhanced, _ = spatial.laplacian_enhance(image, ksize=3, weight=0)
    sharpened = spatial.unsharp_mask(image, weight=0, ksize=5, sigma=0)
    np.testing.assert_array_equal(enhanced, image)
    np.testing.assert_array_equal(sharpened, image)


def test_gaussian_lowpass_large_cutoff_is_identity():
    image = np.random.default_rng(44).integers(0, 256, (48, 64), dtype=np.uint8)
    transfer = frequency.gaussian_transfer(image.shape, d0=1_000_000)
    result = frequency.filter_spectrum(frequency.image_spectrum(image), transfer, image.shape)
    assert np.max(np.abs(result - image)) <= 1


def test_gaussian_lowpass_and_highpass_reconstruct_image():
    image = np.random.default_rng(45).integers(0, 256, (48, 64), dtype=np.uint8)
    spectrum = frequency.image_spectrum(image)
    low = frequency.gaussian_transfer(image.shape, d0=24)
    high = frequency.gaussian_transfer(image.shape, d0=24, highpass=True)
    low_result = frequency.filter_spectrum(spectrum, low, image.shape)
    high_result = frequency.filter_spectrum(spectrum, high, image.shape)
    np.testing.assert_allclose(low_result + high_result, image, atol=1e-4)


def test_salt_and_pepper_density_and_adaptive_median_reduces_error():
    y, x = np.indices((64, 64))
    clean = ((x * 3 + y * 2) % 256).astype(np.uint8)
    noisy, salt, pepper = noise.salt_and_pepper(clean, density=0.05, seed=7)
    affected = salt + pepper
    assert abs(affected / clean.size - 0.05) < 0.015
    filtered, _ = restoration.adaptive_median(noisy, max_ksize=7)
    assert np.mean((filtered.astype(float) - clean) ** 2) < np.mean(
        (noisy.astype(float) - clean) ** 2)
