import torch

from kernelsmith.checks import compare
from kernelsmith.tasks import matmul_task

EXPECTED = torch.tensor([[1.0, -2.0], [3.0, 4.0]])


def test_identical_output_passes():
    assert compare(EXPECTED, EXPECTED.clone()) is None


def test_rounding_noise_passes():
    assert compare(EXPECTED, EXPECTED + 1e-6) is None


def test_one_wrong_element_fails():
    wrong = EXPECTED.clone()
    wrong[1, 1] += 0.01
    assert "wrong" in compare(EXPECTED, wrong)


def test_zeros_fail_even_when_the_answer_is_tiny():
    assert "wrong" in compare(EXPECTED * 1e-6, torch.zeros(2, 2))


def test_nan_fails():
    bad = EXPECTED.clone()
    bad[0, 0] = float("nan")
    assert "NaN" in compare(EXPECTED, bad)


def test_shape_and_dtype_must_match():
    assert "shape" in compare(EXPECTED, torch.zeros(4))
    assert "dtype" in compare(EXPECTED, EXPECTED.double())


def test_non_tensor_fails():
    assert "tensor" in compare(EXPECTED, [1.0, 2.0])


def test_matmul_inputs_depend_only_on_seed_and_shape():
    task = matmul_task()
    a, b = task.make_inputs(7, (3, 4, 5))
    a2, _ = task.make_inputs(7, (3, 4, 5))
    a3, _ = task.make_inputs(8, (3, 4, 5))
    assert a.shape == (3, 4) and b.shape == (4, 5)
    assert torch.equal(a, a2) and not torch.equal(a, a3)


def test_matmul_checks_include_shapes_that_do_not_divide_by_the_tile():
    assert any(any(d % 32 for d in shape) for shape in matmul_task().check_shapes)
