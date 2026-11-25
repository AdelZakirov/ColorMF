import numpy as np
import pytest
import torch

kornia = pytest.importorskip("kornia")

from colormf.lab import lab_to_rgb, rgb_to_lab
import torch.nn.functional as F

from colormf.perceptual import (
    PerceptualLosses,
    crop_and_resize,
    normalized_lab_to_rgb,
    paired_random_resized_crop,
    sample_crop_boxes,
)


class IdentityFeatures(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.last_input = None

    def forward(self, pixel_values):
        self.last_input = pixel_values.detach().clone()
        return self.scale * pixel_values.mean((2, 3))


def test_rgb_path_is_differentiable_preserves_l_and_does_not_clamp_ab():
    L = torch.zeros(1, 1, 8, 8)
    ab = torch.full((1, 2, 8, 8), 2.0, requires_grad=True)
    original_L = L.clone()
    rgb = normalized_lab_to_rgb(L, ab)
    rgb.sum().backward()
    assert ab.grad is not None and torch.count_nonzero(ab.grad) > 0
    assert torch.equal(L, original_L)
    assert torch.equal(ab.detach(), torch.full_like(ab, 2.0))
    assert bool(((rgb < 0) | (rgb > 1)).any())  # proves clip=False at the RGB boundary


def test_kornia_agrees_with_opencv_on_valid_colors():
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[..., 0], image[..., 1], image[..., 2] = 180, 120, 80
    L, ab = rgb_to_lab(image)
    kornia_rgb = normalized_lab_to_rgb(L[None], ab[None])[0].permute(1, 2, 0)
    opencv_rgb = torch.from_numpy(lab_to_rgb(L[None], ab[None])[0].copy()).float() / 255
    torch.testing.assert_close(kornia_rgb, opencv_rgb, atol=0.025, rtol=0)


def test_loss_networks_are_frozen():
    lpips, convnext = IdentityFeatures(), IdentityFeatures()
    PerceptualLosses(use_lpips=True, use_convnext=True,
                     lpips_network=lpips, convnext_network=convnext)
    assert all(not parameter.requires_grad
               for network in (lpips, convnext) for parameter in network.parameters())


def test_convnext_receives_official_minus_one_to_one_range_without_mean_std():
    convnext = IdentityFeatures()
    losses = PerceptualLosses(use_lpips=False, use_convnext=True,
                              convnext_network=convnext)
    L = torch.zeros(1, 1, 32, 32)
    ab = torch.zeros(1, 2, 32, 32)
    expected = normalized_lab_to_rgb(L, ab) * 2 - 1
    losses(ab, ab, L)
    assert convnext.last_input is not None
    # Constant images are invariant under the paired random resized crop.
    expected_pixel = expected[:, :, :1, :1].expand_as(convnext.last_input)
    torch.testing.assert_close(convnext.last_input, expected_pixel,
                               atol=2e-5, rtol=1e-5)


def test_paired_crop_uses_supplied_generator_deterministically():
    image = torch.arange(2 * 3 * 32 * 32, dtype=torch.float32).reshape(2, 3, 32, 32)
    first_a, second_a = paired_random_resized_crop(
        image, image + 1, out_size=16,
        generator=torch.Generator().manual_seed(77))
    first_b, second_b = paired_random_resized_crop(
        image, image + 1, out_size=16,
        generator=torch.Generator().manual_seed(77))
    torch.testing.assert_close(first_a, first_b)
    torch.testing.assert_close(second_a, second_b)


def test_crop_boxes_stay_inside_the_image():
    boxes = sample_crop_boxes(4096, 256, 192, device=torch.device("cpu"),
                              generator=torch.Generator().manual_seed(0))
    top, left, height, width = boxes.unbind(1)
    assert bool((top >= 0).all() and (left >= 0).all())
    assert bool((height >= 1).all() and (width >= 1).all())
    assert bool((top + height <= 256).all() and (left + width <= 192).all())
    assert torch.equal(boxes, boxes.round())
    area = (height * width / (256 * 192))
    assert 0.05 < float(area.min()) and float(area.max()) <= 1.0
    assert abs(float(area.mean()) - 0.54) < 0.03


def test_full_box_at_same_size_is_identity():
    image = torch.rand(2, 3, 16, 16)
    boxes = torch.tensor([[0.0, 0.0, 16.0, 16.0]] * 2)
    torch.testing.assert_close(crop_and_resize(image, boxes, 16), image)


def _jax_scale_and_translate_reference(image, box, out_size):
    """Literal NumPy port of jax.image.scale_and_translate(cubic, antialias=True)
    with pMF's crop parameters: scale = out / crop, translation = -top * scale."""
    top, left, crop_h, crop_w = box

    def weight_matrix(input_size, crop_start, crop_size):
        scale = out_size / crop_size
        inv_scale = 1.0 / scale
        translation = -crop_start * scale
        kernel_scale = max(inv_scale, 1.0)
        sample_f = (np.arange(out_size) + 0.5) * inv_scale - translation * inv_scale - 0.5
        x = np.abs(sample_f[None, :] - np.arange(input_size)[:, None]) / kernel_scale
        a = -0.5
        weights = np.where(x < 1, ((a + 2) * x - (a + 3)) * x * x + 1,
                           np.where(x < 2, ((a * x - 5 * a) * x + 8 * a) * x - 4 * a, 0.0))
        weights = weights / weights.sum(axis=0, keepdims=True)
        inside = (sample_f >= -0.5) & (sample_f <= input_size - 0.5)
        return np.where(inside[None, :], weights, 0.0)  # [input, output]

    rows = weight_matrix(image.shape[-2], top, crop_h)
    cols = weight_matrix(image.shape[-1], left, crop_w)
    return np.einsum("hi,chw,wj->cij", rows, image, cols)


@pytest.mark.parametrize("box", [(8, 4, 10, 12), (3, 17, 14, 14), (0, 0, 32, 32),
                                 (1, 2, 31, 27), (0, 5, 30, 20)])
def test_crop_matches_official_pmf_resampling(box):
    image = torch.rand(1, 3, 32, 32, dtype=torch.float64)
    ours = crop_and_resize(image, torch.tensor([box], dtype=torch.float64), 28)
    reference = _jax_scale_and_translate_reference(image[0].numpy(), box, 28)
    torch.testing.assert_close(ours[0], torch.from_numpy(reference).float(), atol=1e-5, rtol=0)


def test_full_image_box_matches_torch_antialiased_bicubic():
    image = torch.rand(1, 3, 32, 32, dtype=torch.float64)
    ours = crop_and_resize(image, torch.tensor([[0.0, 0.0, 32.0, 32.0]]), 28)
    reference = F.interpolate(image, size=(28, 28), mode="bicubic", align_corners=False,
                              antialias=True)
    torch.testing.assert_close(ours, reference.float(), atol=1e-5, rtol=0)


def test_crop_is_differentiable():
    image = torch.rand(1, 3, 16, 16, requires_grad=True)
    crop_and_resize(image, torch.tensor([[2.0, 3.0, 8.0, 9.0]]), 12).sum().backward()
    assert image.grad is not None and torch.count_nonzero(image.grad) > 0
