import numpy as np
import pytest
import warp as wp

from robokit.utils.warp_utils import gather, group_all, group_sum, group_sync, repeat, row_sum32, stack, tile, wp_vec7f


wp.init()
DEVICE = "cpu"


class TestRepeat:
    def test_repeat_4d(self):
        data = np.arange(120, dtype=np.float32).reshape(2, 3, 4, 5)
        source = wp.array(data, dtype=wp.float32, device=DEVICE)
        repeated = repeat(source, 2)
        assert repeated.shape == (4, 3, 4, 5)
        assert np.allclose(repeated.numpy(), np.repeat(data, 2, axis=0))


class TestTile:
    def test_tile_1d(self):
        data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        source = wp.array(data, dtype=wp.float32, device=DEVICE)
        tiled = tile(source, 3)
        assert tiled.shape == (9,)
        assert np.allclose(tiled.numpy(), np.tile(data, 3))

    def test_tile_2d(self):
        data = np.arange(6, dtype=np.float32).reshape(3, 2)
        source = wp.array(data, dtype=wp.float32, device=DEVICE)
        tiled = tile(source, 4)
        assert tiled.shape == (12, 2)
        assert np.allclose(tiled.numpy(), np.tile(data, (4, 1)))

    def test_tile_3d(self):
        data = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        source = wp.array(data, dtype=wp.float32, device=DEVICE)
        tiled = tile(source, 3)
        assert tiled.shape == (6, 3, 4)
        assert np.allclose(tiled.numpy(), np.tile(data, (3, 1, 1)))

    def test_tile_4d(self):
        data = np.arange(120, dtype=np.float32).reshape(2, 3, 4, 5)
        source = wp.array(data, dtype=wp.float32, device=DEVICE)
        tiled = tile(source, 2)
        assert tiled.shape == (4, 3, 4, 5)
        assert np.allclose(tiled.numpy(), np.tile(data, (2, 1, 1, 1)))


class TestGather:
    def test_gather_4d(self):
        data = np.arange(120, dtype=np.float32).reshape(3, 2, 4, 5)
        source = wp.array(data, dtype=wp.float32, device=DEVICE)
        indices = wp.array([2, 0, 1], dtype=wp.int32, device=DEVICE)
        gathered = gather(source, indices)
        assert gathered.shape == (3, 2, 4, 5)
        assert np.allclose(gathered.numpy(), data[[2, 0, 1]])

    def test_gather_dest_preallocated(self):
        data = np.array([[10.0, 11.0], [12.0, 13.0], [14.0, 15.0]], dtype=np.float32)
        source = wp.array(data, dtype=wp.float32, device=DEVICE)
        indices = wp.array([0, 2], dtype=wp.int32, device=DEVICE)
        out = wp.empty((2, 2), dtype=wp.float32, device=DEVICE)  # pyright: ignore[reportArgumentType]
        gathered = gather(source, indices, out=out)
        assert gathered is out
        assert np.allclose(gathered.numpy(), data[[0, 2]])

    def test_gather_dtypes_in_one_cpu_capture(self):
        # a trajectory's float poses and vec7 frames gathered in one capture: Warp's CPU replay finds kernels by name
        if tuple(int(x) for x in wp.__version__.split(".")[:2]) < (1, 15):
            pytest.skip("CPU capture needs Warp 1.15+")
        poses = np.arange(12, dtype=np.float32).reshape(6, 2)
        frames = np.arange(84, dtype=np.float32).reshape(6, 2, 7)
        indices = wp.array([5, 0, 3], dtype=wp.int32, device=DEVICE)
        sources = [wp.array(poses, device=DEVICE), wp.array(frames, dtype=wp_vec7f, device=DEVICE)]
        outs = [gather(source, indices) for source in sources]  # (warm: the kernels load before the capture)
        for out in outs:
            out.zero_()
        with wp.ScopedCapture(device=DEVICE) as capture:
            for source, out in zip(sources, outs):
                gather(source, indices, out=out)
        wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(outs[0].numpy(), poses[[5, 0, 3]])
        np.testing.assert_array_equal(outs[1].numpy(), frames[[5, 0, 3]])


class TestStack:
    def test_stack_2d_axis0(self):
        arrays_np = [np.arange(6, dtype=np.float32).reshape(2, 3), np.arange(6, 12, dtype=np.float32).reshape(2, 3)]
        arrays_wp = [wp.array(a, dtype=wp.float32, device=DEVICE) for a in arrays_np]
        result = stack(arrays_wp, axis=0)
        assert result.shape == (2, 2, 3)
        assert np.allclose(result.numpy(), np.stack(arrays_np, axis=0))

    def test_stack_2d_axis1(self):
        arrays_np = [np.arange(6, dtype=np.float32).reshape(2, 3), np.arange(6, 12, dtype=np.float32).reshape(2, 3)]
        arrays_wp = [wp.array(a, dtype=wp.float32, device=DEVICE) for a in arrays_np]
        result = stack(arrays_wp, axis=1)
        assert result.shape == (2, 2, 3)
        assert np.allclose(result.numpy(), np.stack(arrays_np, axis=1))

    def test_stack_2d_axis2(self):
        arrays_np = [np.arange(6, dtype=np.float32).reshape(2, 3), np.arange(6, 12, dtype=np.float32).reshape(2, 3)]
        arrays_wp = [wp.array(a, dtype=wp.float32, device=DEVICE) for a in arrays_np]
        result = stack(arrays_wp, axis=2)
        assert result.shape == (2, 3, 2)
        assert np.allclose(result.numpy(), np.stack(arrays_np, axis=2))

    def test_stack_3d_axis0(self):
        arrays_np = [
            np.arange(24, dtype=np.float32).reshape(2, 3, 4),
            np.arange(24, 48, dtype=np.float32).reshape(2, 3, 4),
        ]
        arrays_wp = [wp.array(a, dtype=wp.float32, device=DEVICE) for a in arrays_np]
        result = stack(arrays_wp, axis=0)
        assert result.shape == (2, 2, 3, 4)
        assert np.allclose(result.numpy(), np.stack(arrays_np, axis=0))

    def test_stack_3d_axis_last(self):
        arrays_np = [
            np.arange(24, dtype=np.float32).reshape(2, 3, 4),
            np.arange(24, 48, dtype=np.float32).reshape(2, 3, 4),
        ]
        arrays_wp = [wp.array(a, dtype=wp.float32, device=DEVICE) for a in arrays_np]
        result = stack(arrays_wp, axis=3)
        assert result.shape == (2, 3, 4, 2)
        assert np.allclose(result.numpy(), np.stack(arrays_np, axis=3))

    def test_stack_dest_preallocated(self):
        arrays_np = [np.array([1.0, 2.0], dtype=np.float32), np.array([3.0, 4.0], dtype=np.float32)]
        arrays_wp = [wp.array(a, dtype=wp.float32, device=DEVICE) for a in arrays_np]
        out = wp.empty((2, 2), dtype=wp.float32, device=DEVICE)
        result = stack(arrays_wp, axis=1, out=out)
        assert result is out
        assert np.allclose(result.numpy(), np.stack(arrays_np, axis=1))


class TestGroupOps:
    @pytest.mark.skipif(not wp.is_cuda_available(), reason="a group spanning warps is CUDA's")
    @pytest.mark.parametrize(("G", "block"), [(256, 256), (128, 128)])
    def test_a_block(self, G: int, block: int):
        # each problem's G threads on one block (groups never pass one): sums, votes, row sums and a sync across warps
        V32 = wp.types.vector(length=32, dtype=wp.float32)

        def ops(x: wp.array2d(dtype=wp.float32), out: wp.array3d(dtype=wp.float32)):
            b, t = wp.tid()
            v = V32()
            for j in range(32):
                v[j] = x[b, t] * float(j + 1)
            out[b, t, 0] = group_sum(x[b, t], G)
            out[b, t, 1] = float(group_all(wp.where(x[b, t] > 0.0, 1, 0), G))
            out[b, t, 2] = row_sum32(v, G)
            x[b, t] = float(t)
            group_sync(G)
            out[b, t, 3] = x[b, G - 1 - t]  # another warp's, written before the sync

        ops.__name__ = ops.__qualname__ = f"_test_group_ops_{G}_{block}"
        kernel = wp.kernel(enable_backward=False, module="unique")(ops)
        x = np.random.default_rng(0).uniform(0.1, 1.0, (2, G)).astype(np.float32)
        x[1, -1] = -1.0  # the second problem's vote fails
        out = wp.zeros((2, G, 4), dtype=wp.float32, device="cuda:0")
        wp.launch(kernel, dim=[2, G], inputs=[wp.array(x, device="cuda:0"), out], block_dim=block, device="cuda:0")
        out = out.numpy()
        np.testing.assert_allclose(out[..., 0], np.repeat(x.sum(1, keepdims=True), G, 1), rtol=1e-5)
        np.testing.assert_array_equal(out[..., 1], [[1.0] * G, [0.0] * G])
        np.testing.assert_allclose(out[..., 2], x.sum(1, keepdims=True) * (np.arange(G) % 32 + 1), rtol=1e-5)
        np.testing.assert_array_equal(out[..., 3], np.tile(np.arange(G)[::-1], (2, 1)))
