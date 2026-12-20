import torch
from torch.nn.modules.module import Module

from src.utils import write_log_message


class ClsCrossEntropyLoss(Module):
    def __init__(self, label_smoothing: float = 0.0) -> None:
        super(ClsCrossEntropyLoss, self).__init__()

        # Validate the parameter
        if label_smoothing < 0.0 or label_smoothing >= 1.0:
            raise ValueError(f"'label_smoothing' must be greater or equal to 0 and smaller than 1.")

        self.loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, input_tensor: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        # Compute the loss
        loss = self.loss_fn(input_tensor, label)

        # Log non-finite values.
        if not torch.isfinite(loss):
            write_log_message(f"Non-finite loss detected! (Prediction: {input_tensor.shape}, Label: {label.shape})")

        return loss
