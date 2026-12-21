import random
import os
from collections import defaultdict
from typing import List, Tuple, Dict, Union

import pypdfium2 as pdfium
import torch
from PIL import Image
from torch import Tensor
from torch.utils.data.dataset import Dataset
from torchvision.transforms import InterpolationMode, v2

from src.utils import write_log_message


class BaseDataset(Dataset):
    def __init__(
            self,
            img_size: Union[int, List[int]],
            augmentation: bool = False,
            rand_augment_probabilities: Tuple[float, ...] = (0.5, 0.25),
            rand_augment_values: Tuple[int, ...] = (27, 27)
    ) -> None:
        """
        Initializes the base dataset.

        Args:
            img_size (Union[int, List[int]]): The image size or a list of image sizes.
            augmentation (bool): Whether to apply data augmentation or not.
            rand_augment_probabilities (Tuple[float, ...]): The probability of each RandAugment entry. The rest is
                applied to Identity.
            rand_augment_values (Tuple[int, ...]): The magnitude of each RandAugment entry.
        """
        super().__init__()
        self.augmentation = augmentation
        self.img_size = sorted(img_size) if isinstance(img_size, list) else [img_size]

        self.transformation_collection = self._initialize_transformations(
            img_size=self.img_size,
            augmentation=self.augmentation,
            rand_augment_probabilities=rand_augment_probabilities,
            rand_augment_values=rand_augment_values
        )

        self.base_transformation = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.uint8, scale=True)
            ]
        )

    @staticmethod
    def _get_random_image_size(image_size: List[int]) -> int:
        """
        Get a random image size for resizing.

        Args:
            image_size (List[int]): The image sizes.

        Returns:
            int: The image size to apply for resizing.
        """
        image_size_index = random.randint(0, len(image_size) - 1)
        image_size_batch = image_size[image_size_index]
        return image_size_batch

    @staticmethod
    def _load_image(path: str) -> Image.Image:
        """
        Loads an image from a file path.

        Args:
            path (str): The path to the file.

        Returns:
            Image.Image: A PIL Image.
        """
        # Load image file formats using PIL
        _, ext = os.path.splitext(path)
        if ext.lower() in ['.jpg', '.jpeg', '.png', '.tiff']:
            image = Image.open(path).convert('RGB')
        # Open the PDFs using pypdfium2
        elif ext.lower() == '.pdf':
            # Open PDF
            pdf = pdfium.PdfDocument(input=path, autoclose=True)

            # Render first page and convert the page to PIL format
            image = pdf[0].render(scale=300 / 72).to_pil()

            # Ensure the image is in RGB mode
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Close PDF
            pdf.close()
        else:
            raise ValueError(f"Extension '{ext}' in '{path}' is not a supported file format.")

        return image

    @staticmethod
    def _initialize_transformations(
            img_size: List[int],
            augmentation: bool = False,
            rand_augment_probabilities: Tuple[float, ...] = (0.5, 0.25),
            rand_augment_values: Tuple[int, ...] = (27, 27)
    ) -> Dict[int, Union[v2.Compose, v2.Transform]]:
        """
        Initializes the transformations for each image size.

        Args:
            img_size (List[int]): The image sizes to create a transformation for.
            augmentation (bool): Whether to apply data augmentation or not.
            rand_augment_probabilities (Tuple[float, ...]): The probability of each RandAugment entry. The rest is
                applied to Identity.
            rand_augment_values (Tuple[int, ...]): The magnitude of each RandAugment entry.

        Returns:
            Dict[int, Union[v2.Compose, v2.Transform]]: The transformation of each image size.
        """
        # Validations for the augmentation
        if len(rand_augment_probabilities) != len(rand_augment_values):
            raise ValueError(
                f"'rand_augment_probabilities' has {len(rand_augment_probabilities)} entries but "
                f"'rand_augment_values' has {len(rand_augment_values)}."
            )
        if any(probability < 0.0 or probability > 1.0 for probability in rand_augment_probabilities):
            raise ValueError(f"'{rand_augment_probabilities}' contains a probability outside of 0.0 to 1.0.")
        if sum(rand_augment_probabilities) >= 1.0:
            raise ValueError(f"'rand_augment_probabilities' sums to {sum(rand_augment_probabilities)}.")
        if any(value < 0 or value > 30 for value in rand_augment_values):
            raise ValueError(f"'{rand_augment_values}' contains a magnitude outside of 0 to 30.")

        # Report augmentations
        if augmentation:
            write_log_message("RandomResizedCrop and RandomHorizontalFlip enabled during training.")
            if rand_augment_probabilities and len(rand_augment_probabilities) > 1:
                write_log_message("RandAugment enabled during training.")

        # Random augmentations to be used
        random_augment = v2.RandomChoice(
            [v2.Identity()] + [
                v2.RandAugment(num_ops=entry, magnitude=value, interpolation=v2.InterpolationMode.BILINEAR)
                for entry, value in enumerate(rand_augment_values, start=1)
            ],
            # The rest will be applied to Identity
            p=[1.0 - sum(rand_augment_probabilities)] + list(rand_augment_probabilities)
        )

        transformation_collection: Dict[int, Union[v2.Compose, v2.Transform]] = dict()
        for size in img_size:
            # Transform to tensor
            transformations = list()
            if augmentation:
                transformations.extend(
                    [
                        v2.RandomResizedCrop((size, size), interpolation=InterpolationMode.BICUBIC),
                        v2.RandomHorizontalFlip(p=0.5),
                        random_augment
                    ]
                )
            # Validation or training without augmentation
            else:
                transformations.extend(
                    [
                        v2.Resize(round(size * 256 / 224), interpolation=v2.InterpolationMode.BICUBIC),
                        v2.CenterCrop((size, size))
                    ]
                )

            transformation_collection[size] = (
                v2.Compose(transformations)
                if len(transformations) > 1
                else transformations[0]
            )

        return transformation_collection

    def _resize_image(
            self, image: Union[Image.Image, List[Image.Image]], image_size: int
    ) -> Union[Tensor, List[Tensor]]:
        """
        Resizes the image to the specified size and converts it into a tensor.

        Args:
            image (Image.Image): The inout image.
            image_size (int): The image size.

        Returns:
            Union[Tensor, List[Tensor]]: The resized and transformed image.
        """
        # Apply the transformations
        if isinstance(image, Image.Image):
            image = self.transformation_collection[image_size](image)
        else:
            image = [self.transformation_collection[image_size](img) for img in image]

        return self.base_transformation(image)


class ClassifierDataset(BaseDataset):
    def __init__(
            self,
            dataset: Dict[str, List[str]],
            classes: Dict[str, int],
            img_size: Union[int, List[int]],
            augmentation: bool = False,
            rand_augment_probabilities: Tuple[float, ...] = (0.5, 0.25),
            rand_augment_values: Tuple[int, ...] = (27, 27)
    ) -> None:
        """
        Initializes the classification dataset.

        Args:
            dataset (Dict[str, List[str]]): A dictionary of mappings from class labels to a list of sample paths.
            classes (Dict[str, int]): A dictionary of mappings from class labels to the corresponding class index.
            img_size (Union[int, List[int]]): The image size or a list of image sizes.
            augmentation (bool): Whether to apply data augmentation or not.
            rand_augment_probabilities (Tuple[float, ...]): The probability of each RandAugment entry. The rest is
                applied to Identity.
            rand_augment_values (Tuple[int, ...]): The magnitude of each RandAugment entry.
        """
        super().__init__(
            img_size=img_size,
            augmentation=augmentation,
            rand_augment_probabilities=rand_augment_probabilities,
            rand_augment_values=rand_augment_values
        )
        self.paths = dataset
        self.classes = classes
        self.path_to_cls = {s: cls for cls, samples in self.paths.items() for s in samples}
        self.img_paths = list(self.path_to_cls.keys())

    def get_path_and_label(self, index: int) -> Tuple[str, int]:
        """
        Get the file path and label for the image.

        Args:
            index (int): The index of the class.

        Returns:
            Tuple[str, int]: A tuple containing the file path and the class label.
        """
        # Get the class name corresponding to the given index
        img_path = self.img_paths[index]

        # Get the class label
        cls_name = self.path_to_cls[img_path]

        # Class index
        label = self.classes[cls_name]

        return img_path, label

    def __len__(self) -> int:
        return len(self.path_to_cls.keys())

    def __getitem__(
            self, index: Union[int, List[int]]
    ) -> Dict[str, Union[Tensor, Tuple[Tensor], List[Tensor]]]:
        if isinstance(index, list):
            # Get the image size for the current batch
            image_size_batch = self.img_size[0]
            if len(self.img_size) > 1:
                image_size_batch = self._get_random_image_size(self.img_size)

            images = list()
            labels = list()
            for idx in index:
                # Get the file path and label for the image
                img_path, label = self.get_path_and_label(idx)

                # Loads an image from a file path
                image = self._load_image(img_path)

                images.append(image)
                labels.append(torch.tensor(label, dtype=torch.long))

            # Resize the images
            images = self._resize_image(images, image_size=image_size_batch)

            return dict(image=torch.stack(images), label=torch.stack(labels))
        else:
            # Get the file path and label for the image
            img_path, label = self.get_path_and_label(index)

            # Loads an image from a file path
            image = self._load_image(img_path)

            # Resize the image
            image = self._resize_image(image, image_size=self.img_size[0])

            # Label to tensor
            label = torch.tensor(label, dtype=torch.long)

            return dict(image=image, label=label)


def load_dataset(path: str) -> dict:
    """
    Gets a list of image paths grouped by class.

    Args:
        path (str): The root directory containing images.

    Returns:
        dict: A dictionary where keys are class names and values are a list of image paths.
    """
    # Allowed file extensions
    allowed_file_ext = ['.pdf', '.jpg', '.jpeg', '.png', '.tiff']

    paths = defaultdict(list)
    for root, dirs, files in os.walk(path):
        if not dirs:
            class_label = os.path.basename(root)
            for file in files:
                # Only add files with the allowed file extension
                _, ext = os.path.splitext(file)
                if ext.lower() not in allowed_file_ext:
                    continue
                paths[class_label].append(os.path.join(root, file))

    return dict(paths)


def split_dataset(paths: dict, split_ratio: float = 0.9) -> Dict[str, Dict[str, List[str]]]:
    if 0.1 > split_ratio or split_ratio > 0.9:
        raise Exception(f"Split ratio of '{split_ratio}' is not a valid ratio.")

    training_set = dict()
    validation_set = dict()
    for class_label, paths in paths.items():
        # Shuffle the paths
        random.shuffle(paths)

        # Calculate the number of files in the training set
        num_training_samples = round(split_ratio * len(paths))
        if num_training_samples < 1:
            raise Exception("The number of samples in the training set is not sufficient.")

        # Add the class label to the training set
        if class_label not in training_set:
            training_set[class_label] = list()

        # Calculate the number of files in the validation set
        num_validation_samples = len(paths) - num_training_samples
        if num_validation_samples < 1:
            raise Exception("The number of samples in the validation set is not sufficient.")

        # Add the class label to the validation set
        if class_label not in validation_set:
            validation_set[class_label] = list()

        for ind, path in enumerate(paths):
            if ind < num_training_samples:
                training_set[class_label].append(path)
                continue
            validation_set[class_label].append(path)

    return dict(training_set=training_set, validation_set=validation_set)
