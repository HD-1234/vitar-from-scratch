from typing import List, Union, Tuple

from torch import Tensor, nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
import torch.optim as optim
from torchvision.transforms import v2
from tqdm import tqdm

import torch

from src.utils import write_log_message


class Scheduler:
    def __init__(
            self,
            model: nn.Module,
            device: str,
            img_size: int,
            loss_fn: nn.Module,
            optimizer: optim.Optimizer,
            lr_scheduler: LRScheduler,
            training_loader: DataLoader,
            validation_loader: DataLoader,
            max_norm: float = 0.1,
            avg_loss: bool = False,
            num_classes: int = 0,
            augmentation: bool = False,
            cutmix_alpha: float = 0.0,
            mixup_alpha: float = 0.0,
            random_erasing_probability: float = 0.25,
            use_amp: bool = False
    ) -> None:
        """
        Initializes the scheduler.

        Args:
            model (nn.Module): The model to train.
            device (str): The device to use for training.
            img_size (int): The image size.
            loss_fn (nn.Module): The loss function to use.
            optimizer (optim.Optimizer): The optimizer to use.
            lr_scheduler (LRScheduler): The learn rate scheduler.
            training_loader (DataLoader): The training data loader.
            validation_loader (DataLoader): The validation data loader.
            max_norm (float): The maximum norm of the gradients.
            avg_loss (bool): Whether to report the average loss or the running loss.
            num_classes (int): The number of classes.
            augmentation (bool): Whether to apply data augmentation or not.
            cutmix_alpha (float): The probability distribution of the mixing strength used by CutMix.
            mixup_alpha (float): The probability distribution of the mixing strength used by MixUp.
            random_erasing_probability (float): The probability that the random erasing operation will be performed.
            use_amp (bool): Whether to train with mixed precision or not.
        """
        self.model = model
        self.device = device
        self.img_size = img_size
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.max_norm = max_norm

        # Validate the parameters
        if max_norm < 0.0:
            raise ValueError("'max_norm' must be greater or equal to 0.")
        if cutmix_alpha < 0.0:
            raise ValueError("'cutmix_alpha' must be greater or equal to 0.")
        if mixup_alpha < 0.0:
            raise ValueError("'mixup_alpha' must be greater or equal to 0.")
        if (cutmix_alpha > 0.0 or mixup_alpha > 0.0) and num_classes < 1:
            raise ValueError("'num_classes' must be greater than 0 when mixing is enabled.")

        # Mixed precision is only available for CUDA
        self.use_amp = bool(use_amp) and device.startswith("cuda")

        # bf16 for Blackwell
        self.amp_dtype = torch.bfloat16 if (self.use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        # bf16 needs no loss scaling, so the scaler stays a pass through
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype is torch.float16)
        write_log_message(f"Mixed precision enabled: {self.use_amp} using '{self.amp_dtype}'.")

        # Train/Val loader
        self.training_loader = training_loader
        self.validation_loader = validation_loader

        # Shared part of both transformations
        normalize = [
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]

        # Random erasing is only active during training when data augmentation is enabled
        self.train_normalization = v2.Compose(
            [*normalize, v2.RandomErasing(p=random_erasing_probability)]) if augmentation else v2.Compose(normalize)
        self.eval_normalization = v2.Compose(normalize)
        if augmentation:
            write_log_message("RandomErasing enabled during training.")

        # MixUp and CutMix
        mixup_or_cutmix: List[nn.Module] = list()
        if augmentation:
            if cutmix_alpha > 0.0:
                mixup_or_cutmix.append(v2.CutMix(num_classes=num_classes, alpha=cutmix_alpha))
                write_log_message(f"CutMix with alpha of {cutmix_alpha} enabled during training.")
            if mixup_alpha > 0.0:
                mixup_or_cutmix.append(v2.MixUp(num_classes=num_classes, alpha=mixup_alpha))
                write_log_message(f"MixUp with alpha of {mixup_alpha} enabled during training.")

        # Randomly choose one transformation per batch
        self.mix = None
        if mixup_or_cutmix and isinstance(mixup_or_cutmix, list):
            self.mix = mixup_or_cutmix[0] if len(mixup_or_cutmix) == 1 else v2.RandomChoice(mixup_or_cutmix)

        # Report the average loss or the running loss
        self.avg_loss = avg_loss

    @staticmethod
    def compute_accuracy(
            predictions: torch.Tensor, targets: torch.Tensor, top_k: Union[tuple[int, ...], List[int]] = (1, 5)
    ) -> List[torch.Tensor]:
        """
        Compute top-k accuracy for a batch of predictions.

        Args:
            predictions (Tensor): Model output logits of shape (B, num_classes).
            targets (Tensor): Ground-truth labels of shape (B,).
            top_k (Union[tuple, List[int]]): Tuple of k values to evaluate.

        Returns:
            List[torch.Tensor]: Accuracy percentages for each k.
        """
        with torch.no_grad():
            # Get the batch size
            batch_size = targets.shape[0]

            # Ensure inputs are on the same device
            if predictions.device != targets.device:
                targets = targets.to(predictions.device)

            # Get the maximum number of entries
            max_k = max(top_k)
            if max_k > predictions.shape[-1]:
                raise Exception(f"The maximum k of '{max_k}' exceeds the number of classes '{predictions.shape[-1]}'")

            # Get top-k indices
            top_k_indices = predictions.topk(max_k, dim=1)[1]

            # (batch_size,) -> (batch_size, 1)
            targets = targets.unsqueeze(-1)

            # (batch_size, 1) -> (batch_size, max_k)
            targets = targets.expand(top_k_indices.shape)

            # Get the matches for each prediction
            matches = targets == top_k_indices

            output = list()
            for k in top_k:
                # Get the number of true positives
                tp = matches[:, :k].float().sum()

                # Calculate the accuracy
                acc = (tp / batch_size) * 100

                # Add to list
                output.append(acc)

        return output

    def train_one_epoch(self) -> Tensor:
        """
        Trains the model for one epoch.

        Returns:
            Tensor: The average loss.
        """
        # Set the model to train mode
        self.model.train()

        # Initialize the total training loss
        train_loss = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        for batch in tqdm(self.training_loader):
            # Get data and labels from batch
            image = batch["image"]
            label = batch["label"]

            # Get the batch size
            batch_size = image.shape[0]

            # Reset gradients
            self.optimizer.zero_grad()

            # Move data and labels to device
            image = image.to(self.device)
            label = label.to(self.device)

            # Normalize images
            image = self.train_normalization(image)

            # Apply MixUp or CutMix
            if self.mix is not None:
                image, label = self.mix(image, label)

            # Forward pass and loss under mixed precision
            with torch.amp.autocast(self.device, dtype=self.amp_dtype, enabled=self.use_amp):
                predictions = self.model(image, fuzzy_positional_encoding=True)

                # Compute the loss and its gradients
                loss = self.loss_fn(predictions, label)

            if not torch.isfinite(loss):
                write_log_message("Non-finite training loss, skipping batch.")
                continue

            self.scaler.scale(loss).backward()

            # Clip the gradients
            if self.max_norm > 0:
                # Clip the unscaled gradients
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_norm)

            # Update the model parameters by applying the computed gradients
            self.scaler.step(self.optimizer)
            self.scaler.update()

            # Add the average loss or the running loss for the current batch
            loss = loss.item()
            if self.avg_loss:
                loss *= batch_size
            train_loss += loss

        # Adjust the learning rate
        self.lr_scheduler.step()

        if self.avg_loss:
            # Calculate the average loss
            train_loss /= len(list(self.training_loader.sampler))

        return train_loss

    def evaluate(self) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Evaluates the model.

        Returns:
            Tuple[Tensor, Tensor, Tensor]: The average validation loss, the top 1 and the top 5 accuracy.
        """
        # Set the model to eval mode
        self.model.eval()

        # Initialize the total validation loss
        val_loss = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        acc_top_1 = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        acc_top_5 = torch.tensor(0.0, dtype=torch.float32, device=self.device)

        # Evaluation loop
        with torch.no_grad():
            for batch in tqdm(self.validation_loader):
                # Get data and labels from batch
                image = batch["image"]
                label = batch["label"]

                # Get the batch size
                batch_size = image.shape[0]

                # Move data and labels to device
                image = image.to(self.device)
                label = label.to(self.device)

                # Normalize images
                image = self.eval_normalization(image)

                # Forward pass through the model
                predictions = self.model(image)

                # Compute the loss
                loss = self.loss_fn(predictions, label)
                if not torch.isfinite(loss):
                    write_log_message("Non-finite validation loss, skipping batch.")
                    continue

                # Compute the average loss or the running loss for the current batch
                loss = loss.item()
                if self.avg_loss:
                    loss *= batch_size
                val_loss += loss

                # Calculate accuracy
                acc_1, acc_5 = self.compute_accuracy(predictions=predictions, targets=label)
                acc_top_1 += acc_1
                acc_top_5 += acc_5

        if self.avg_loss:
            # Calculate the average loss
            val_loss /= len(list(self.validation_loader.sampler))

        # Calculate average accuracy
        acc_top_1 /= len(self.validation_loader)
        acc_top_5 /= len(self.validation_loader)

        return val_loss, acc_top_1, acc_top_5
