import torch

from vcon.sketch import CountSketch, pearson


def test_count_sketch_unbiased_inner_product():
    torch.manual_seed(0)
    p = torch.nn.Parameter(torch.zeros(5000))
    a, b = torch.randn(5000), torch.randn(5000)
    b = 0.6 * a + 0.8 * b            # true inner product ~ 0.6 * 5000
    true = float(a @ b)
    ests = [float(CountSketch([p], 512, seed=s)(a) @ CountSketch([p], 512, seed=s)(b)) for s in range(40)]
    mean = sum(ests) / len(ests)
    assert abs(mean - true) / abs(true) < 0.05


def test_sketch_is_linear():
    p = torch.nn.Parameter(torch.zeros(100))
    s = CountSketch([p], 16, seed=1)
    x, y = torch.randn(100), torch.randn(100)
    assert torch.allclose(s(x + 2 * y), s(x) + 2 * s(y), atol=1e-5)


def test_pearson():
    assert abs(pearson([1, 2, 3, 4], [2, 4, 6, 8]) - 1) < 1e-9
    assert pearson([1, 1, 1], [1, 2, 3]) != pearson([1, 1, 1], [1, 2, 3])  # nan
