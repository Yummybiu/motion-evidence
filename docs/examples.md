# Working with your own predictions

Run these snippets from the repository root with Python 3.10 or later. All inputs below are synthetic.

## Rebase a wrist forecast

The last observation places the wrist at x = 100. The frozen model reads x = 124 at that same timestamp and x = 127 one step later. The measured origin keeps the model's three-pixel displacement.

```python
from motion_evidence.forecast import anchor

future = [[[[127, 60]], [[133, 58]]]]
model_now = [[[124, 60]]]
observed_now = [[[100, 60]]]
out = anchor(future, model_now, observed_now, [[True]])
assert out[0, :, 0].tolist() == [[103, 60], [109, 58]]
```

Query the model at the last history timestamp to obtain `model_now`. Using the first future prediction would incorrectly remove the first predicted movement.

## Compare two QA outputs

Pair by key before scoring. This example changes both answers while leaving the score unchanged.

```python
from motion_evidence.qa import compare_options

def prediction(key, p):
    return {"key": key, "options": ["A", "B"], "option_probabilities": [p, 1-p]}

observed = [prediction("a", .8), prediction("b", .2)]
reversed_pose = [prediction("b", .6), prediction("a", .4)]
result = compare_options(observed, reversed_pose, {"a": "A", "b": "A"})
assert result["flips"] == 2
assert result["improved"] == result["harmed"] == 1
assert result["net_correct"] == 0
```

Before inference, call `require_same_frames(rgb, fusion)` from the same module. Each input is a mapping with `source_indices`, `timestamps` and `pixels` arrays after preprocessing. Preserve the question and option order.

## Inspect the eight motion slots on CPU

Install PyTorch for this example. The small embedding table stands in for a language model and only checks the interface.

```python
import torch
from motion_evidence.fusion import MotionEncoder, encode_tracks, intervene, motion_slots

xy = torch.zeros(4, 12, 2)
xy[:, :, 0] = torch.tensor([100., 108., 115., 124.])[:, None]
features = encode_tracks(
    xy, torch.ones(4, 12), torch.ones(4, 12, dtype=torch.bool),
    torch.tensor([0., .25, .55, .9]),
)
backward = intervene(features, "reversed")
assert backward[1, 2] < 0 < features[1, 2]
assert torch.equal(backward[:, 72:], features[:, 72:])

encoder = MotionEncoder(hidden_size=16).eval()
lookup = torch.nn.Embedding(20, 16)
ids = torch.tensor([[1] + [9] * 8 + [2]])
with torch.no_grad():
    vectors = encoder(features[None])[0]
    before = lookup(ids)
    with motion_slots(lookup, token_id=9, vectors=vectors):
        after = lookup(ids)
    torch.testing.assert_close(after[0, 1:-1], vectors)
    torch.testing.assert_close(after[:, [0, -1]], before[:, [0, -1]])
```

The projection is zero-initialized. A fresh encoder checks shape and wiring only. For a trained adapter, match the embedding width and use the actual placeholder ID registered in your tokenizer. The context manager expects a single prompt and removes its hook on exit. No pretrained checkpoint is bundled.
