import torch
from torch import nn


class BrightBox(nn.Module):
    """Stand-in detector: the bounding box of the bright pixels of each image."""

    def forward(self, images):
        assert not self.training
        found = []
        for image in images:
            assert image.shape[0] == 3
            ys, xs = torch.nonzero(image[0] > 0.5, as_tuple=True)
            if len(ys) == 0:
                found.append(pred([], []))
                continue
            corners = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
            found.append(
                {
                    "boxes": torch.stack(corners).float()[None],
                    "scores": torch.tensor([0.9]),
                    "labels": torch.tensor([1]),
                }
            )
        return found


def pred(boxes, scores):
    """Detector output for one image with the given (m, 4) boxes and m scores."""
    return {
        "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
        "scores": torch.tensor(scores, dtype=torch.float32),
        "labels": torch.ones(len(scores), dtype=torch.int64),
    }
