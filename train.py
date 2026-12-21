import argparse
import os
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, BatchSampler, RandomSampler
from datetime import datetime

import torch
import torch.optim as optim

from src.dataset import ClassifierDataset, load_dataset, split_dataset
from src.loss import ClsCrossEntropyLoss
from src.scheduler import Scheduler
from src.modelloader import ModelLoader
from src.utils import (
    BestResult,
    build_param_groups,
    calculate_lr_factor,
    calculate_warmup_lr_factor,
    load_cls_file,
    load_pretrained_weights,
    save_cls_to_json,
    save_training_checkpoint,
    set_seed,
    set_worker_seed,
    write_hyperparameters_to_yaml,
    write_log_message,
)


DEFAULT_IMAGE_SIZES_TRAIN = [224, 240, 272, 304, 336, 368, 400, 432, 448, 480, 512, 560, 640, 672, 896, 1120]
DEFAULT_IMAGE_SIZES_VAL = [224, 336, 448, 560, 672]


def train():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '-e', '--epochs',
        type=int,
        default=100,
        help='Number of epochs to train for.'
    )
    parser.add_argument(
        '-t', '--train-set',
        type=Path,
        required=True,
        help='Path to the training dataset directory. If no validation set will provided the training set will be '
             'split according to the "split-ratio".'
    )
    parser.add_argument(
        '-v', '--val-set',
        type=Path,
        required=False,
        help='Path to the validation dataset directory.'
    )
    parser.add_argument(
        '--classes-json',
        type=Path,
        required=True,
        help='Path to the JSON file containing a mapping of class labels to class indices.'
    )
    parser.add_argument(
        '-b', '--batch-size',
        type=int,
        default=128,
        help='Batch size for training and validation.'
    )
    parser.add_argument(
        '--split-ratio',
        type=float,
        default=0.9,
        help='The percentage of samples in the training set.'
    )
    parser.add_argument(
        '-c', '--checkpoint-folder',
        type=Path,
        default=None,
        help='Path to the training folder containing the latest state to resume from (e.g., "./runs/20250101_000000").'
    )
    parser.add_argument(
        '--checkpoint-frequency',
        type=int,
        default=1,
        help='Number of epochs until the training state should be saved. Set to -1 to disable.'
    )
    parser.add_argument(
        '-s', '--image-size',
        type=int,
        default=224,
        help='Size of the input images.'
    )
    parser.add_argument(
        '--image-sizes-training',
        nargs='+',
        type=int,
        default=None,
        help='Image sizes to sample per training batch. Overrides the default ViTAR training resolutions. '
             'Only supported for ViTAR.'
    )
    parser.add_argument(
        '--image-sizes-val',
        nargs='+',
        type=int,
        default=None,
        help='Image sizes to sample per validation batch. Overrides the default ViTAR evaluation resolutions. '
             'Only supported for ViTAR.'
    )
    parser.add_argument(
        '-n', '--num-workers',
        type=int,
        default=8,
        help='Number of workers for the dataloader.'
    )
    parser.add_argument(
        '--weight-decay',
        type=float,
        default=0.05,
        help='The weight decay coefficient.'
    )
    parser.add_argument(
        '--max-norm',
        type=float,
        default=0,
        help='The maximum norm of the gradients. The norm is computed over all gradients together, as if they were '
             'concatenated into a single vector. A max norm of zero means no clipping.'
    )
    parser.add_argument(
        '-l', '--learning-rate',
        type=float,
        default=0.0001,
        help='Initial learning rate for the optimizer.'
    )
    parser.add_argument(
        '--target-lr',
        type=float,
        default=None,
        help='Learning rate at the end of the training. If not specified, the learning rate is fixed.'
    )
    parser.add_argument(
        '--warmup-epochs',
        type=int,
        default=0,
        help='The number of epochs in which the learning rate is increased linearly from the target learning rate to '
             'the initial learning rate.'
    )
    parser.add_argument(
        '--lr-steps',
        nargs='+',
        type=int,
        default=None,
        help='Epochs at which the learning rate should be adjusted. The new learning rate is calculated based on the '
             'difference between the initial learning rate and the target learning rate divided by the number of steps.'
    )
    parser.add_argument(
        '--lr-schedule',
        type=str,
        default='fixed',
        choices=['fixed', 'linear', 'exponential', 'steps', 'cosine'],
        help='Type of learning rate schedule (Options: "fixed", "linear", "exponential", "steps", "cosine").'
    )
    parser.add_argument(
        '--loss-function',
        type=str,
        default='ClassificationCrossEntropyLoss',
        choices=['ClassificationCrossEntropyLoss'],
        help='The loss function to be used (Options: "ClassificationCrossEntropyLoss").'
    )
    parser.add_argument(
        '--label-smoothing',
        type=float,
        default=0.1,
        help='The weight given to the uniform label distribution instead of the given label.'
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for reproducibility.'
    )
    parser.add_argument(
        '--augment',
        default=False,
        action=argparse.BooleanOptionalAction,
        help='Whether to apply data augmentation during the training.'
    )
    parser.add_argument(
        '--rand-augment-probabilities',
        nargs='+',
        type=float,
        default=[0.5, 0.25],
        help='The probability of every RandAugment entry, the first entry merges one operation, the next one two and '
             'so on. The rest is applied to Identity, so the values must not exceed a total of 1.0.'
    )
    parser.add_argument(
        '--rand-augment-values',
        nargs='+',
        type=int,
        default=[27, 27],
        help='The magnitude of every RandAugment entry on a scale from 0 to 30.'
    )
    parser.add_argument(
        '--cutmix-alpha',
        type=float,
        default=0.5,
        help='The probability distribution of the mixing strength used by CutMix.'
    )
    parser.add_argument(
        '--mixup-alpha',
        type=float,
        default=0.2,
        help='The probability distribution of the mixing strength used by MixUp.'
    )
    parser.add_argument(
        '--random-erasing-probability',
        type=float,
        default=0.25,
        help='The probability that the random erasing operation will be performed.'
    )
    parser.add_argument(
        '--drop-path',
        type=float,
        default=0.0,
        help='The maximum stochastic depth probability. Set to 0 to disable.'
    )
    parser.add_argument(
        '--use-amp',
        default=False,
        action=argparse.BooleanOptionalAction,
        help='Whether automatic mixed precision should be used during training or not.'
    )
    parser.add_argument(
        '--early-stopping',
        type=int,
        default=-1,
        help='Number of epochs without improvement before stopping the training. Set to -1 to disable.'
    )
    parser.add_argument(
        '--pretrained-weights',
        type=Path,
        default=None,
        help='Path to the pretrained weights.'
    )
    parser.add_argument(
        '--log-folder',
        type=Path,
        default='./runs',
        help='Directory where logs and other outputs will be saved.'
    )
    parser.add_argument(
        '--deterministic-algorithms',
        default=False,
        action=argparse.BooleanOptionalAction,
        help='Whether deterministic algorithms should be used during training.'
    )
    parser.add_argument(
        '--compile-model',
        default=False,
        action=argparse.BooleanOptionalAction,
        help='Compile the model with torch.compile to speed up training.'
    )
    parser.add_argument(
        '--model-name',
        type=str,
        default='ViTAR_T_16',
        help='Model architecture to train.',
        choices=[
            'ResNet50', 'ResNet101', 'ResNet152', 'ResNeXt50', 'ResNeXt101', 'ViT_B_16', 'ViT_B_32', 'ViT_L_16',
            'ViT_L_32', 'ViTAR_B_16', 'ViTAR_L_16', 'ViTAR_B_32', 'ViTAR_L_32', 'ViT_S_16', 'ViT_T_16', 'ViTAR_T_16'
        ]
    )
    args = parser.parse_args()

    # The warm-up increases the learning rate up to the initial learning rate
    if args.warmup_epochs >= args.epochs:
        raise Exception(
            f"{args.warmup_epochs} warm-up epochs detected, but the training lasts only {args.epochs} epochs."
        )
    if args.warmup_epochs and args.target_lr is None:
        raise Exception(f"target learning rate must be set for warm-up of {args.warmup_epochs} epochs.")

    # Set gpu, mps or cpu
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    write_log_message(f"Using {device} device.")

    # Create a log folder with the current date and time
    if not args.checkpoint_folder:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = os.path.join(args.log_folder, timestamp)
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
    else:
        # Check if the path exists
        if not os.path.exists(args.checkpoint_folder):
            raise FileNotFoundError(f"'{args.checkpoint_folder}' is not an existing folder.")

        # Set the logdir to the checkpoint folder to continue from the latest checkpoint
        log_dir = args.checkpoint_folder

    # Check if the classes file exists
    if not os.path.exists(args.classes_json):
        raise FileNotFoundError(f"Classes file '{args.classes_json}' does not exist.")
    classes = load_cls_file(path=args.classes_json)

    # Save classes
    save_cls_to_json(path=log_dir, classes=classes)

    # Create model folder
    weights_folder = os.path.join(log_dir, "weights/")
    if not os.path.exists(weights_folder):
        os.makedirs(weights_folder)

    # Save the hyperparameters
    write_hyperparameters_to_yaml(path=log_dir, hyperparameters=vars(args))

    # Initialize the summary writer
    writer = SummaryWriter(log_dir=log_dir)

    # Sets the seed
    generator = set_seed(seed=args.seed, deterministic_algorithms=args.deterministic_algorithms)

    is_vitar = True if "vitar" in args.model_name.lower() else False
    if is_vitar:
        # In the paper only [224, 448, 672, 896, 1120] have been used, but due to the nature GridPadding the
        # additional resolutions help the model to stabilize
        image_size_train = args.image_sizes_training or DEFAULT_IMAGE_SIZES_TRAIN
        image_size_val = args.image_sizes_val or DEFAULT_IMAGE_SIZES_VAL
        write_log_message(f"Training on image sizes: {image_size_train}")
        write_log_message(f"Validation on image sizes: {image_size_val}")
    else:
        if args.image_sizes_training is not None or args.image_sizes_val is not None:
            write_log_message(
                f"Image sizes are only supported for ViTAR. Using '{args.image_size}' for '{args.model_name}'."
            )
        image_size_train = args.image_size
        image_size_val = args.image_size
        write_log_message(f"Training and validating on image size '{args.image_size}'.")

    # Load the training data
    training_set_paths = load_dataset(path=args.train_set)
    if args.val_set:
        val_set_paths = load_dataset(path=args.val_set)
        paths = dict(training_set=training_set_paths, validation_set=val_set_paths)
    # Split the dataset into training and validation set
    else:
        paths = split_dataset(paths=training_set_paths, split_ratio=args.split_ratio)

    # Build the training data loader
    training_set = ClassifierDataset(
        dataset=paths["training_set"],
        classes=classes,
        img_size=image_size_train,
        augmentation=args.augment,
        rand_augment_probabilities=args.rand_augment_probabilities,
        rand_augment_values=args.rand_augment_values
    )
    training_sampler = BatchSampler(
        RandomSampler(training_set, generator=generator),
        batch_size=args.batch_size,
        drop_last=False
    )
    training_loader = DataLoader(
        training_set,
        batch_size=args.batch_size if not is_vitar else None,
        shuffle=True if not is_vitar else None,
        sampler=training_sampler if is_vitar else None,
        num_workers=args.num_workers,
        worker_init_fn=set_worker_seed,
        generator=generator if not is_vitar else None,
        persistent_workers=True if args.num_workers > 0 else False,
        prefetch_factor=3 if args.num_workers > 0 else None,
        pin_memory=True if device != "mps" else False,
        drop_last=True if not is_vitar and args.compile_model else False
    )

    # Build the validation data loader
    validation_set = ClassifierDataset(
        dataset=paths["validation_set"],
        classes=classes,
        img_size=image_size_val,
    )
    validation_sampler = BatchSampler(
        RandomSampler(validation_set, generator=generator),
        batch_size=args.batch_size,
        drop_last=False
    )
    validation_loader = DataLoader(
        validation_set,
        batch_size=args.batch_size if not is_vitar else None,
        sampler=validation_sampler if is_vitar else None,
        num_workers=args.num_workers,
        worker_init_fn=set_worker_seed,
        generator=generator if not is_vitar else None,
        persistent_workers=True if args.num_workers > 0 else False,
        prefetch_factor=3 if args.num_workers > 0 else None,
        pin_memory=True if device != "mps" else False,
        drop_last=True if not is_vitar and args.compile_model else False
    )

    # Load the model
    model_loader = ModelLoader(
        model_name=args.model_name,
        num_classes=len(list(classes.keys())),
        image_size=args.image_size,
        drop_path=args.drop_path
    )
    model = model_loader.load_model()

    if args.pretrained_weights:
        # Get the current weights
        model_state_dict = model.state_dict()

        # Load pretrained weights
        pretrained_state_dict = load_pretrained_weights(
            path=args.pretrained_weights,
            model_state_dict=model_state_dict,
            device=device
        )

        # Filter out size mismatches and load the pretrained weights
        model.load_state_dict(
            {
                k: v for k, v in pretrained_state_dict.items()
                if k in model_state_dict and model_state_dict[k].size() == v.size()
            },
            strict=False
        )

    # Move the model to the device
    model = model.to(device)

    # Define loss function and optimizer
    if args.loss_function == "ClassificationCrossEntropyLoss":
        loss_fn = ClsCrossEntropyLoss(label_smoothing=args.label_smoothing)
    else:
        raise Exception(f"'{args.loss_function}' is not a valid loss function.")

    optimizer = optim.AdamW(
        build_param_groups(
            model=model,
            base_lr=args.learning_rate,
            weight_decay=args.weight_decay,
            no_weight_decay={"pos_encoding", "pos_embedding", "class_token"}
        ),
        betas=(0.9, 0.95) if is_vitar else (0.9, 0.999)
    )

    # Sets the learning rate
    def get_lr_factor(current_epoch: int) -> float:
        """
        Computes the learning rate factor of the given epoch.

        Args:
            current_epoch (int): The epoch that is about to be trained.

        Returns:
            float: The factor to multiply the initial learning rate of every parameter group with.
        """
        # Increase the learning rate linearly up to the initial one, while the warm-up lasts
        if current_epoch < args.warmup_epochs:
            return calculate_warmup_lr_factor(
                lr0=args.learning_rate,
                lr1=args.target_lr,
                epoch=current_epoch,
                warmup_epochs=args.warmup_epochs
            )

        # Apply the requested schedule to all epochs that follow the warm-up
        return calculate_lr_factor(
            lr0=args.learning_rate,
            lr1=args.learning_rate if args.lr_schedule == 'fixed' else args.target_lr,
            epoch=current_epoch - args.warmup_epochs,
            max_epochs=args.epochs - args.warmup_epochs,
            schedule_type=args.lr_schedule,
            steps=args.lr_steps
        )

    # A factor keeps the learning rate ratios of the parameter groups, as it is applied to their initial rates
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr_factor)

    # Load a checkpoint
    checkpoint_epoch = -1
    saved_scaler_state_dict = None
    if args.checkpoint_folder:
        checkpoint_path = os.path.join(weights_folder, f"latest.pth")
        if not os.path.exists(checkpoint_path):
            checkpoint_folder_files = [
                w for w in os.listdir(weights_folder)
                if w.startswith("latest_") and os.path.splitext(w)[0].removeprefix("latest_").isdigit()
            ]
            if checkpoint_folder_files:
                # Sort the files
                checkpoint_folder_files = sorted(
                    checkpoint_folder_files, key=lambda x: int(os.path.splitext(x)[0].removeprefix("latest_"))
                )

                # Choose the latest checkpoint
                checkpoint_path = os.path.join(weights_folder, checkpoint_folder_files[-1])

        write_log_message(f"Loading checkpoint '{checkpoint_path}'.")

        # Get the latest checkpoint
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=device)

        # Update model and optimizer
        checkpoint_epoch = checkpoint["current_epoch"]
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        # Restore the saved learning rate scheduler state
        lr_scheduler.load_state_dict(checkpoint["lr_scheduler_state_dict"])

        # Checkpoints saved before the scaler was stored simply keep the default scale
        saved_scaler_state_dict = checkpoint.get("scaler_state_dict", None)

        # Add a log message for resuming from latest checkpoint
        write_log_message(f"Resuming from epoch {checkpoint_epoch}.")

    # Compile the model
    if args.compile_model:
        if is_vitar:
            # Only the encoder has a fixed shape
            model.classification_model.encoder = torch.compile(model.classification_model.encoder)
        else:
            model = torch.compile(model)

    # Init scheduler
    scheduler = Scheduler(
        model=model,
        device=device,
        img_size=args.image_size,
        loss_fn=loss_fn,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        training_loader=training_loader,
        validation_loader=validation_loader,
        max_norm=args.max_norm,
        avg_loss=True,
        augmentation=args.augment,
        num_classes=len(list(classes.keys())),
        cutmix_alpha=args.cutmix_alpha,
        mixup_alpha=args.mixup_alpha,
        random_erasing_probability=args.random_erasing_probability,
        use_amp=args.use_amp
    )

    # Restore the loss scale
    if saved_scaler_state_dict is not None:
        scheduler.scaler.load_state_dict(saved_scaler_state_dict)
        write_log_message("Restored the gradient scaler state.")

    # Initialize results
    best_result = BestResult()

    # Log training start
    write_log_message(f"Starting training for {args.epochs} epochs.")

    # Train and evaluate
    early_stopping_reason = ""

    for epoch in range(1, args.epochs + 1):
        if early_stopping_reason:
            break

        # Skip epochs when resuming from checkpoint
        if checkpoint_epoch >= epoch:
            best_result.epoch = epoch
            continue

        # Train one epoch
        write_log_message(f"Epoch {epoch}/{args.epochs}")
        write_log_message(f"Training:")
        train_loss = scheduler.train_one_epoch()

        # Save latest model
        if args.checkpoint_frequency != 0:
            if (args.checkpoint_frequency >= 1 and epoch % args.checkpoint_frequency == 0) or (
                    args.checkpoint_frequency <= -1
            ):
                save_training_checkpoint(
                    path=weights_folder,
                    epoch=epoch,
                    model=model,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    scaler=scheduler.scaler,
                    suffix=False if args.checkpoint_frequency <= -1 else True
                )

        # Log the highest group learning rate, the layer decay scales every group separately
        current_lr = max(group["lr"] for group in optimizer.param_groups)

        # Evaluate
        write_log_message(f"Validation:")
        val_loss, acc_top_1, acc_top_5 = scheduler.evaluate()
        write_log_message(
            f"Training loss: {train_loss:.8f}; "
            f"Validation loss: {val_loss:.8f}; "
            f"Top 1 Accuracy: {acc_top_1:.2f}; "
            f"Top 5 Accuracy: {acc_top_5:.2f}; "
            f"Learning rate: {current_lr:.3e}"
        )

        # Add losses to graph
        writer.add_scalars('loss/overview', {'train': train_loss, 'val': val_loss}, epoch)

        # Add accuracy to graph
        writer.add_scalars('accuracy/overview', {'top_1': acc_top_1, 'top_5': acc_top_5}, epoch)

        # Add the LR
        writer.add_scalars('LR/overview', {'LR': current_lr}, epoch)

        # Update best result
        if val_loss <= best_result.loss:
            best_result.loss = val_loss
            best_result.epoch = epoch

            # Save best model
            best_state_dict = {
                ".".join(s for s in key.split(".") if s != "_orig_mod"): value
                for key, value in model.state_dict().items()
            }
            torch.save(best_state_dict, os.path.join(weights_folder, f"best.pt"))

        # Early stopping
        epoch_difference = epoch - best_result.epoch
        if epoch_difference > args.early_stopping >= 0:
            early_stopping_reason = "Model has not improved for {} epoch{}.".format(
                epoch_difference, 's' if epoch_difference != 1 else ''
            )

    writer.close()
    write_log_message(f"Training has been finished. {early_stopping_reason}")


if __name__ == "__main__":
    train()
