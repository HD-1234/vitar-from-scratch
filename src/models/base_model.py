import torch.nn as nn
from torch import Tensor


class BaseModel(nn.Module):
    def __init__(self, **kwargs) -> None:
        super(BaseModel, self).__init__()
        self.num_classes = kwargs["num_classes"]

        # Initialize the specific model
        self.classification_model = self._initialize_model(**kwargs)

        # Replace the last layer with a new one
        self._replace_last_layer()

    def _initialize_model(self, **kwargs) -> nn.Module:
        """
        Initializes the specific classification model

        Args:
            **kwargs: Additional arguments specific to the model.

        Returns:
            nn.Module: The initialized model.
        """
        raise NotImplementedError("Subclasses must implement a '_initialize_model' method.")

    def _replace_last_layer(self) -> None:
        """
        Replaces the last layer of the model.
        """
        raise NotImplementedError("Subclasses must implement a '_replace_last_layer' method.")

    def forward(self, img: Tensor, **kwargs) -> Tensor:
        return self.classification_model(img, **kwargs)
