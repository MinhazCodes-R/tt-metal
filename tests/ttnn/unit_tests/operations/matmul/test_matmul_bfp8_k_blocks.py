# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn

from tests.ttnn.utils_for_testing import assert_with_pcc


# A bfloat8_b matmul that the 2D multicast program splits over K into several blocks (in0_block_w 2, 1x1 output subblocks, the partials of
# the earlier blocks reloaded with a copy through the unpacker before the last block). The bmm compute kernel runs matmul_block calls
# (the matmul unpack takes the Auto TTSync rows for this cell), a reconfig_data_format and a reload unpack between them. A hang here
# (the host waits for the output for ever) means the unpack thread's context semaphore is out of step after the matmul rows; a run that
# ends is the check, the PCC the golden. Same case as tests/ttnn/nightly/unit_tests/operations/matmul/test_matmul.py::test_sd_matmul
# [batch_size=1-channel_a=2-channel_b=1-m_size=4096-k_size=320-n_size=1280].
@pytest.mark.parametrize(
    "batch_size, channel_a, channel_b, m_size, k_size, n_size",
    [
        (1, 2, 1, 4096, 320, 1280),
    ],
)
@pytest.mark.timeout(300)
def test_matmul_bfp8_k_blocks_reload(device, batch_size, channel_a, channel_b, m_size, k_size, n_size):
    torch.manual_seed(0)
    if device.core_grid.y < 8 or device.core_grid.x < 8:
        pytest.skip("needs an 8x8 compute grid")

    torch_a = torch.randn((batch_size, channel_a, m_size, k_size), dtype=torch.bfloat16)
    torch_b = torch.randn((batch_size, channel_b, k_size, n_size), dtype=torch.bfloat16)
    torch_out = torch_a @ torch_b

    a = ttnn.from_torch(torch_a, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.bfloat8_b)
    b = ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, device=device, dtype=ttnn.bfloat8_b)

    out = ttnn.matmul(a, b, core_grid=ttnn.CoreGrid(y=8, x=8))
    out = ttnn.to_torch(out)
    assert_with_pcc(torch_out, out, 0.94)
