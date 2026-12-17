"""Encoder codec vs the fork's decoder (needs build-cpu/bin/libggml-base.so; the Viterbi tests need CUDA)."""
import unittest

import numpy as np
import torch

from nariq.encode import codec, ggml_ref

CUDA = torch.cuda.is_available()


class TestCodec(unittest.TestCase):
    def test_pack_roundtrip_and_decoder(self):
        rng = np.random.default_rng(0)
        cb = codec.codebook_values().astype(np.float32)
        for k in range(1, 7):
            kt, nt = 3, 2
            words = torch.as_tensor(rng.integers(-2 ** 31, 2 ** 31, size=(kt * nt, 8 * k), dtype=np.int64)).to(torch.int32)
            states = codec.unpack_states(words, k)
            self.assertTrue(codec.states_consistent(states, k))
            self.assertTrue(torch.equal(codec.pack_states(states, k), words))
            grid = torch.as_tensor(cb[states.numpy()]).reshape(kt, nt, 256)
            ours = codec.matrix_from_tiles(grid).numpy()
            ref = ggml_ref.decode_grid(words.reshape(kt, nt, 8 * k).numpy(), k)
            np.testing.assert_array_equal(ours, ref)

    def test_tile_layout_roundtrip(self):
        w = torch.randn(64, 48)
        self.assertTrue(torch.equal(codec.matrix_from_tiles(codec.tiles_from_matrix(w)), w))


@unittest.skipUnless(CUDA, "needs CUDA")
class TestViterbi(unittest.TestCase):
    def test_gaussian_mse_and_streams(self):
        from nariq.encode import trellis
        torch.manual_seed(0)
        sigma = float(np.std(codec.codebook_values().astype(np.float64)))
        for k in (1, 2, 3, 4, 5, 6):
            x = torch.randn(512, 256, device="cuda")
            best = None
            for f in np.linspace(0.6, 1.4, 9):  # scale search: grid units per unit of x
                scale = f * sigma / {1: 1.6, 2: 1.25, 3: 1.1, 4: 1.05, 5: 1.02, 6: 1.0}[k]
                states, recon = trellis.quantize_tiles(x * scale, k)
                mse = ((recon / scale - x) ** 2).mean().item()
                if best is None or mse < best[0]:
                    best = (mse, states)
            mse, states = best
            print(f"k={k} mse={mse:.4f}")
            self.assertTrue(codec.states_consistent(states, k))
            self.assertLess(mse, {1: 0.40, 2: 0.08, 3: 0.022, 4: 0.007, 5: 0.0025, 6: 0.0012}[k])

    def test_matches_decoder(self):
        from nariq.encode import trellis
        torch.manual_seed(1)
        for k in (2, 3, 5):
            kt, nt = 4, 3
            x = torch.randn(kt * nt, 256, device="cuda") * 40
            states, recon = trellis.quantize_tiles(x, k)
            words = codec.pack_states(states.cpu(), k).reshape(kt, nt, 8 * k).numpy()
            ref = ggml_ref.decode_grid(words, k)
            ours = codec.matrix_from_tiles(recon.cpu().reshape(kt, nt, 256)).numpy()
            np.testing.assert_array_equal(ours, ref)

    def test_decode_kernel(self):
        from nariq.encode import trellis
        rng = np.random.default_rng(2)
        for k in (1, 2, 3, 4, 5, 6):
            kt, nt = 5, 3
            words = rng.integers(-2 ** 31, 2 ** 31, size=(kt, nt, 8 * k), dtype=np.int64).astype(np.int32)
            s16 = (rng.random(kt) + 0.5).astype(np.float16)
            ref = ggml_ref.decode_grid(words, k, s16)
            ours = trellis.decode(torch.as_tensor(words).cuda(), torch.as_tensor(s16).cuda(), k).float().cpu().numpy()
            np.testing.assert_allclose(ours, ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    unittest.main()
