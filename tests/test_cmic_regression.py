"""Run with python -m unittest discover -s tests. Set CMIC_CHECKPOINT for the released model."""

import os
import unittest
from unittest.mock import patch

import torch
from compressai.latent_codecs import GaussianConditionalLatentCodec

from cmic_model.cmic_utils import CAM, TokenPermutation, apply_permute
from cmic_model.cmic_vAuxT import CMIC_AuxT
from cmic_model.entropy import CMICGaussianCodec
from cmic_model.layers import FixedCheckerboardLatentCodec, Param_Agg_Block_double
from test_cmic import crop_image, load_state_dict_from_checkpoint, pad_image


class CMICRegressionTests(unittest.TestCase):
    def test_batched_inverse_permutation(self):
        clusters = torch.tensor([[1, 0, 1, 2], [2, 1, 0, 0]])
        x = torch.randn(2, 4, 3)
        order, inverse = TokenPermutation().sort_indices(clusters)
        self.assertEqual(order.tolist(), [[1, 0, 2, 3], [2, 3, 1, 0]])
        self.assertTrue(torch.equal(apply_permute(apply_permute(x, order), inverse), x))

    def test_centroids_and_prompt(self):
        block = CAM(dim=8, d_state=4, cluster_num=4).eval()
        block.initted.fill_(True)
        x = torch.randn(2, 16, 8)
        ids = block.prompting.hard_assign(x, block.means)
        policy = torch.nn.functional.one_hot(ids, 4).float()
        reference = policy @ block.cal_embedding(block.means)
        with patch.object(block.selectiveScan, "forward", side_effect=lambda v, p: v) as scan:
            block(x, (4, 4))
            self.assertTrue(torch.equal(scan.call_args.args[1], reference))
            self.assertTrue(block._centroids_ready)
            state = block.state_dict()
            state["initted"] = torch.tensor(False)
            block.load_state_dict(state, strict=True)
            block(x, (4, 4))
            self.assertFalse(block._centroids_ready)

    def test_zero_context(self):
        module = Param_Agg_Block_double(4, 8)
        codec = FixedCheckerboardLatentCodec(
            latent_codec={"y": CMICGaussianCodec()},
            context_prediction=module,
            entropy_parameters=torch.nn.Identity(),
        )
        x = torch.randn(2, 4, 8, 12)
        expected = torch.zeros_like(module(x))
        with patch.object(module, "forward", side_effect=AssertionError("unneeded convolution")):
            self.assertTrue(torch.equal(codec._y_ctx_zero(x), expected))

    def test_padding(self):
        for h, w in [(64, 128), (127, 91), (91, 128)]:
            x = torch.rand(1, 3, h, w)
            padded, pad = pad_image(x, 64)
            self.assertTrue(torch.equal(x, crop_image(padded, pad)))

    def test_entropy_compatibility(self):
        for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
            with self.subTest(device=device):
                ref = GaussianConditionalLatentCodec(quantizer="ste").eval()
                fast = CMICGaussianCodec().eval()
                for codec in (ref, fast):
                    codec.gaussian_conditional.update_scale_table([0.11, 0.5, 1., 2.])
                    codec.to(device)
                gc = fast.gaussian_conditional
                ref_gc = ref.gaussian_conditional
                scales = torch.tensor([-1., 0.11, 0.49, 0.5, 0.51, 1., 2., 10.], device=device)
                self.assertTrue(torch.equal(gc.build_indexes(scales), ref_gc.build_indexes(scales)))
                y = torch.randn(2, 4, 4, 6, device=device)
                ctx = torch.randn(2, 8, 4, 6, device=device)
                a = ref.compress(y, ctx)
                b = fast.compress(y, ctx)
                self.assertEqual(a["strings"], b["strings"])
                self.assertTrue(torch.equal(a["y_hat"], b["y_hat"]))
                for codec, data in ((fast, a), (ref, b)):
                    dec = codec.decompress(data["strings"], data["shape"], ctx)
                    self.assertTrue(torch.equal(a["y_hat"], dec["y_hat"]))
                tables = gc.coding_tables()
                fast.load_state_dict(ref.state_dict(), strict=True)
                self.assertIsNot(gc.coding_tables(), tables)
                tables = gc.coding_tables()
                gc.update_scale_table([0.11, 0.4, 1., 2.], force=True)
                self.assertIsNot(gc.coding_tables(), tables)

    @unittest.skipUnless(os.getenv("CMIC_CHECKPOINT"), "Set CMIC_CHECKPOINT for strict loading")
    @torch.no_grad()
    def test_released_checkpoint(self):
        model = CMIC_AuxT().eval()
        state = load_state_dict_from_checkpoint(os.environ["CMIC_CHECKPOINT"], "cpu")
        model.load_state_dict(state, strict=True)
        loaded = model.state_dict()
        self.assertEqual(set(state), set(loaded))
        for name, tensor in state.items():
            self.assertTrue(torch.equal(tensor, loaded[name]), name)
        if torch.cuda.is_available():
            model = model.cuda()
            model.update()
            x = torch.rand(1, 3, 128, 128, device="cuda")
            encoded = model.compress(x)
            decoded = model.decompress(encoded["strings"], encoded["shape"])["x_hat"]
            self.assertEqual(decoded.shape, x.shape)
            self.assertTrue(torch.isfinite(decoded).all())
