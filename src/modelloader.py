from typing import Dict

from torch import nn
from src.models.resnet import *
from src.models.vit import *
from src.models.vitar import *


class ModelLoader:
    MODEL_MAPPING: Dict[str, nn.Module] = {
        'resnet50': ResNet50,
        'resnet101': ResNet101,
        'resnet152': ResNet152,
        'resnext50': ResNeXt50,
        'resnext101': ResNeXt101,
        'vit_b_16': VisionTransformerB16,
        'vit_b_32': VisionTransformerB32,
        'vit_l_16': VisionTransformerL16,
        'vit_l_32': VisionTransformerL32,
        'vit_s_16': VisionTransformerS16,
        'vit_t_16': VisionTransformerT16,
        'vitar_t_16': VisionTransformerAnyResolutionT16,
        'vitar_b_16': VisionTransformerAnyResolutionB16,
        'vitar_b_32': VisionTransformerAnyResolutionB32,
        'vitar_l_16': VisionTransformerAnyResolutionL16,
        'vitar_l_32': VisionTransformerAnyResolutionL32,
    }

    def __init__(
            self,
            model_name: str,
            num_classes: int,
            image_size: int = 224,
            drop_path: float = 0.05
    ) -> None:
        """
        Initializes the model loader.

        Args:
            model_name (str): The name of the model.
            num_classes (int): The number of classes.
            image_size (int): The size of the input image.
            drop_path (float): The maximum stochastic depth probability at the last layer.
        """
        self.model_name = model_name.lower()
        self.image_size = image_size
        self.num_classes = num_classes
        self.drop_path = drop_path

    def load_model(self) -> nn.Module:
        """
        Loads the corresponding model.

        Returns:
            nn.Module: The actual model.
        """
        if self.model_name not in self.MODEL_MAPPING:
            raise ValueError(f"Unknown model name: {self.model_name}")

        # Model name to actual model
        model_type = self.MODEL_MAPPING[self.model_name]

        # Initialize the model
        model_kwargs = {"image_size": self.image_size, "num_classes": self.num_classes}

        # Add drop path to the Vision Transformers
        if self.model_name.startswith("vit"):
            model_kwargs["drop_path"] = self.drop_path

        model = model_type(**model_kwargs)

        return model
