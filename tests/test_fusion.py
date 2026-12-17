import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

if torch is not None:
    from motion_evidence.fusion import MotionEncoder, encode_tracks, intervene, motion_slots


@unittest.skipIf(torch is None, "Optional PyTorch checks")
class FusionTests(unittest.TestCase):
    def setUp(self):
        self.xy = torch.zeros(4, 12, 2)
        self.xy[:, :, 0] = torch.tensor([0., 20., 40., 100.])[:, None]
        self.times = torch.tensor([0., 0.2, 0.6, 1.])
        self.valid = torch.ones(4, 12, dtype=torch.bool)
        self.conf = torch.ones(4, 12)
        self.feat = encode_tracks(self.xy, self.conf, self.valid, self.times, 100)

    def test_mask_blocks_velocity_on_both_sides(self):
        self.valid[1, 0] = False
        self.xy[1, 0] = float("nan")
        f = encode_tracks(self.xy, self.conf, self.valid, self.times, 100)
        self.assertEqual(f.shape, (4, 74))
        self.assertFalse(f[1, :6].any())
        self.assertEqual(f[2, 2], 0)
        self.assertAlmostEqual(f[2, 8].item(), 0.5, places=6)

    def test_interventions(self):
        rev = intervene(self.feat, "reversed")
        static = intervene(self.feat, "static")
        swap = intervene(self.feat, "swapped", self.feat[:2])
        for x in (rev, static, swap):
            torch.testing.assert_close(x[:, 72:], self.feat[:, 72:])
        torch.testing.assert_close(rev[:, 2], torch.tensor([0., -3., -.5, -.5]))
        self.assertFalse(static[:, 2].any())
        torch.testing.assert_close(static[:, 0], torch.full((4,), .4))
        torch.testing.assert_close(swap[:, 0], torch.tensor([0., 0., .2, .2]))
        self.assertEqual(self.feat[-1, 0], 1)

    def test_invalid_clock(self):
        with self.assertRaises(ValueError):
            encode_tracks(self.xy, self.conf, self.valid, self.times.flip(0))

    def test_encoder_and_slots(self):
        with torch.no_grad():
            encoder = MotionEncoder(hidden_size=16).eval()
            projected = encoder(self.feat[None])[0]
            self.assertEqual(projected.shape, (8, 16))
            self.assertFalse(projected.any())
            token = 9
            lookup = torch.nn.Embedding(12, 16)
            ids = torch.tensor([[1] + [token] * 8 + [2]])
            before = lookup(ids)
            vectors = torch.arange(128).view(8, 16).float()
            with motion_slots(lookup, token, vectors):
                result = lookup(ids)
                torch.testing.assert_close(result[0, 1:-1], vectors)
                torch.testing.assert_close(result[:, [0, -1]], before[:, [0, -1]])
                torch.testing.assert_close(lookup(ids[:, 1:2]), before[:, 1:2])
            torch.testing.assert_close(lookup(ids), before)

    def test_hook_cleanup_on_failure(self):
        lookup = torch.nn.Embedding(12, 16)
        with self.assertRaises(ValueError):
            with motion_slots(lookup, 9, torch.ones(8, 16)):
                lookup(torch.tensor([[9, 9]]))
        with self.assertRaises(RuntimeError):
            with motion_slots(lookup, 9, torch.ones(8, 16)):
                lookup(torch.tensor([[2, 3]]))
        self.assertFalse(lookup._forward_hooks)
