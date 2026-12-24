"""Video Swin with a classification head for isolated signs."""

from functools import partial

from torch import nn
from torch.utils.checkpoint import checkpoint
from torchvision.models.swin_transformer import SwinTransformerBlock
from torchvision.models.video import swin3d_t


class SignClassifier(nn.Module):

    def __init__(self, num_signs, weights=None):
        super().__init__()
        self.net = swin3d_t(weights=weights)
        self.net.head = nn.Linear(self.net.head.in_features, num_signs)

        # Gradient checkpointing: recompute each block's activations during
        # the backward pass instead of storing them. Saves a lot of memory.
        for block in self.net.modules():
            if isinstance(block, SwinTransformerBlock):
                block.forward = partial(checkpoint, block.forward,
                                        use_reentrant=False)

    def forward(self, x):  # (B, C, T, H, W) -> (B, num_signs)
        return self.net(x)

    def backbone_parameters(self):
        return [p for n, p in self.net.named_parameters()
                if not n.startswith("head.")]

    def set_frozen(self, frozen):
        """Sets training mode. When frozen, only the head learns."""
        for p in self.backbone_parameters():
            p.requires_grad = not frozen
        self.train(not frozen)  # Frozen backbone also turns off its dropout.
