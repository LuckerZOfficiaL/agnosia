"""CPU check of the projection ablation of step 2 (src/agnosia/scripts/step2.py mode=project, project_write).

    PYTHONPATH=src:<dir with pytest> .venvs/edit_a/bin/python -m pytest tests/test_step2_project.py -q

After the edit the block's write S (W a + b) has no component along the gap directions for any input a, its component
orthogonal to them is unchanged; with and without a layer scale S (InternViT lambda_2); rank-deficient gaps are handled.
"""

import torch

from agnosia.scripts.step2 import project_write


def check(scale):
    g = torch.Generator().manual_seed(0)
    d_out, d_in, k = 12, 20, 4
    W, b = torch.randn(d_out, d_in, generator=g, dtype=torch.float64), torch.randn(d_out, generator=g, dtype=torch.float64)
    gaps = torch.randn(d_out, k, generator=g, dtype=torch.float64)
    gaps = torch.cat([gaps, gaps[:, :1] * 2], 1)  # a dependent column: rank stays 4
    dW, db, rank = project_write(W, b, gaps, scale)
    assert rank == k
    S = torch.ones(d_out, dtype=torch.float64) if scale is None else scale.double()
    U, _ = torch.linalg.qr(gaps[:, :k])
    a = torch.randn(d_in, 7, generator=g, dtype=torch.float64)
    before = S[:, None] * (W @ a + b[:, None])
    after = S[:, None] * ((W + dW) @ a + (b + db)[:, None])
    assert (U.T @ after).abs().max() < 1e-10
    P = torch.eye(d_out, dtype=torch.float64) - U @ U.T
    torch.testing.assert_close(P @ after, P @ before)


def test_project_write_plain():
    check(None)


def test_project_write_layer_scale():
    check(torch.rand(12, generator=torch.Generator().manual_seed(1), dtype=torch.float64) + 0.1)
