from collections import OrderedDict
from typing import Optional, Tuple, Union

from torch import Tensor
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import StochasticDepth

from src.models.vit import MultiHeadAttention
from src.models.base_model import BaseModel

import torch

__all__ = [
    "VisionTransformerAnyResolutionL32",
    "VisionTransformerAnyResolutionL16",
    "VisionTransformerAnyResolutionB32",
    "VisionTransformerAnyResolutionB16",
    "VisionTransformerAnyResolutionT16",
]


class GridPadding(nn.Module):
    def __init__(self, grid_size: int, num_tokens: int, fill_mode: str = 'replicate', fill_value: float = 0.0) -> None:
        """
        Initializes the Grid Padding.

        Args:
            grid_size (int): The size of each grid cell.
            num_tokens (int): The final number of tokens per dimension.
            fill_mode (str): The fill mode for padded tokens.
            fill_value (float): The value used for constant filling.
        """
        super().__init__()
        self.grid_size = grid_size
        self.num_tokens = num_tokens
        self.fill_mode = fill_mode
        self.fill_value = fill_value

        # Validate initialization parameters
        if grid_size <= 0 or num_tokens <= 0:
            raise ValueError("grid_size and num_tokens must be positive integers")

        # Validate the fill mode
        if fill_mode not in ['constant', 'average', 'replicate']:
            raise ValueError("fill_mode must be one of 'constant', 'average' or 'replicate'")

    def forward(
            self,
            x: Tensor,
            target_dim: Optional[int] = None,
            return_mask: bool = False
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Apply the grid padding to the input tensor.

        Args:
            x (Tensor): The input tensor of shape (batch_size, d_model, width, height).
            target_dim (Optional[int]): The target spatial dimension. Defaults to grid_size * num_tokens.
            return_mask (bool): Whether to return the real-token map of the padded tensor or not.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: The padded tensor of shape
                (batch_size, d_model, target_dim, target_dim) and, when return_mask is set, the real-token map of shape
                (target_dim, target_dim).
        """
        batch_size, d_model, width, height = x.shape
        assert width == height

        # Calculate the target dimensions
        if target_dim is None:
            target_dim = self.grid_size * self.num_tokens

        # Identity weights for depth-wise up-sampling
        weights = torch.ones((d_model, 1, 1, 1), dtype=x.dtype, device=x.device)

        # Up-sample with a 2D transposed convolution
        output = F.conv_transpose2d(
            x,
            weight=weights,
            stride=self.grid_size,
            groups=d_model
        )

        # Get the up-sampled dimension
        dim = output.shape[-1]

        # Get the original token indices
        indices = torch.arange(start=0, end=dim, step=self.grid_size, device=x.device)

        # Create a mask to keep only the required padding cells to match the target dimension
        keep_mask = torch.zeros(dim, dtype=torch.bool, device=x.device)
        keep_mask[indices] = True

        # Get the new indices
        padding_indices = torch.arange(start=0, end=dim, step=1, device=x.device)[~keep_mask]

        # Calculate the number of required padding positions
        padding_dim = target_dim - width
        keep_mask[padding_indices[:padding_dim]] = True

        # Get the selected positions
        selected = torch.nonzero(keep_mask).squeeze()

        # Create a mask for the real tokens
        is_real_1d = (selected % self.grid_size) == 0
        is_real = is_real_1d.unsqueeze(0) & is_real_1d.unsqueeze(-1)

        # Create the 2D keep mask
        mask = keep_mask.unsqueeze(0) & keep_mask.unsqueeze(-1)

        # Apply the mask to the output tensor
        output = output[:, :, mask]

        # (batch_size, d_model, width * height) -> (batch_size, d_model, width, height)
        output = output.reshape(batch_size, d_model, target_dim, target_dim)

        # Fill the padded tokens for a non-zero constant fill
        if self.fill_mode == 'constant' and self.fill_value != 0.0:
            is_padding = ~is_real
            output = torch.where(is_padding[None, None], torch.full_like(output, self.fill_value), output)

        # Fill the padded tokens for average or replicate filling
        elif self.fill_mode != 'constant':
            output = self._fill_output(x=x, output=output, is_real=is_real, target_dim=target_dim)

        # Return the real-token map to allow for masking
        if return_mask:
            return output, is_real

        return output

    def _fill_output(self, x: Tensor, output: Tensor, is_real: Tensor, target_dim: int) -> Tensor:
        """
        Fills the padded tokens with the selected fill mode.

        Args:
            x (Tensor): The original input tensor.
            output (Tensor): The masked up-sampled tensor.
            is_real (Tensor): The mask for the real tokens.
            target_dim (int): The target spatial dimension.

        Returns:
            Tensor: The filled tensor.
        """
        batch_size, d_model = x.shape[0], x.shape[1]

        # Store the filled rows
        rows = list()

        # Iterate over the grid cells
        for i in range(0, target_dim, self.grid_size):
            # Store the filled cells of the current row
            row_cells = list()

            # Iterate over the grid cells of the current row
            for j in range(0, target_dim, self.grid_size):
                # Get the current cell
                cell = output[:, :, i:i + self.grid_size, j:j + self.grid_size]

                # Get the real token mask of the current cell
                cell_real = is_real[i:i + self.grid_size, j:j + self.grid_size]

                # Get the padding mask of the current cell
                cell_padding = ~cell_real

                # Safety only - Use the constant fill value if the cell has no real tokens
                if not cell_real.any():
                    cell_fill = torch.full_like(cell, self.fill_value)

                # Fill the padded tokens with the average of the real tokens
                elif self.fill_mode == 'average':
                    # Expand the mask to the batch and channel dimensions
                    mask_exp = cell_real[None, None].expand(batch_size, d_model, self.grid_size, self.grid_size).to(
                        x.dtype)

                    # Calculate the average of the real tokens
                    fill_val = (cell * mask_exp).sum(dim=(2, 3), keepdim=True) / mask_exp.sum(dim=(2, 3),
                                                                                              keepdim=True).clamp(min=1)

                    # Replace the padded tokens with the average value
                    cell_fill = torch.where(cell_padding[None, None],
                                            fill_val.expand(batch_size, d_model, self.grid_size, self.grid_size), cell)

                # Fill the padded tokens with the nearest real token
                else:
                    # Get the padding coordinates
                    pad_coords = torch.nonzero(cell_padding)

                    # Use the cell as is if there are no padded tokens
                    if pad_coords.numel() == 0:
                        cell_fill = cell
                    else:
                        # Get the real token coordinates
                        real_coords = torch.nonzero(cell_real)

                        # Calculate the distance to every real token
                        dist = (pad_coords.unsqueeze(1) - real_coords.unsqueeze(0)).abs().sum(dim=2)

                        # Get the nearest real token for every padded token
                        nearest = real_coords[dist.argmin(dim=1)]

                        # Get the values of the nearest real tokens
                        vals = cell[:, :, nearest[:, 0], nearest[:, 1]]

                        # Flatten the cell and the values
                        flat_cell = cell.reshape(batch_size, d_model, -1)
                        flat_vals = vals.reshape(batch_size, d_model, -1)

                        # Calculate the flat indices of the padded tokens
                        flat_idx = (pad_coords[:, 0] * self.grid_size + pad_coords[:, 1]).unsqueeze(0).unsqueeze(
                            0).expand(batch_size, d_model, -1)

                        # Scatter the nearest values into the padded positions
                        flat_cell = flat_cell.scatter(2, flat_idx, flat_vals)

                        # Restore the cell shape
                        cell_fill = flat_cell.reshape(batch_size, d_model, self.grid_size, self.grid_size)

                # Add the filled cell to the current row
                row_cells.append(cell_fill)

            # Concatenate the cells of the current row
            rows.append(torch.cat(row_cells, dim=3))

        return torch.cat(rows, dim=2)


class FeedForwardNetwork(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, dropout: float) -> None:
        """
        Initializes position-wise fully connected feed-forward network.

        Args:
            d_model (int): The dimension of the model.
            ff_dim (int): The dimension of the feed-forward network.
            dropout (float): The dropout probability.
        """
        super(FeedForwardNetwork, self).__init__()
        self.fc1 = nn.Linear(d_model, ff_dim)
        self.fc2 = nn.Linear(ff_dim, d_model)
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the feed-forward network.

        Args:
            x (Tensor): The input tensor.

        Returns:
            Tensor: The output tensor.
        """
        x = self.fc1(x)
        x = self.silu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class GridAttention(nn.Module):
    def __init__(self, hidden_dim: int, num_heads: int, grid_size: int) -> None:
        """
        Initializes the Grid Attention layer.

        Args:
            hidden_dim (int): The dimension of the model.
            num_heads (int): The number of attention heads.
            grid_size (int): The size of each grid cell.
        """
        super(GridAttention, self).__init__()
        self.grid_size = grid_size
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Initialize the cross attention layer
        self.cross_attention = MultiHeadAttention(
            d_model=hidden_dim,
            num_heads=num_heads
        )

        # Average pooling layer
        self.avg_pooling_layer = nn.AvgPool2d((self.grid_size, self.grid_size))

    def _unfold(self, x: Tensor) -> Tensor:
        """
        Reshapes a feature map into tokens per grid cell.

        Args:
            x (Tensor): The input tensor of shape (batch_size, d_model, width, height).

        Returns:
            Tensor: The tokens of shape (batch_size * num_grid_cells, grid_size ** 2, d_model).
        """
        # (batch_size, d_model, width, height) -> (batch_size, width, height, d_model)
        k_v = x.permute(0, 2, 3, 1)

        # Unfold the rows into grid cells
        k_v = k_v.unfold(1, self.grid_size, self.grid_size)

        # Unfold the columns into grid cells
        k_v = k_v.unfold(2, self.grid_size, self.grid_size)

        # Reorder the dimensions of the grid
        k_v = k_v.permute(0, 1, 2, 4, 5, 3)

        # Build the grid of shape (batch_size * num_grid_cells, GRID_SIZE * GRID_SIZE, d_model)
        k_v = k_v.reshape(-1, self.grid_size * self.grid_size, x.shape[1])

        return k_v

    def _cell_mask(self, pad_mask: Tensor) -> Tensor:
        """
        Expands the real-token map of a padded feature map into one mask per grid cell.

        Args:
            pad_mask (Tensor): The real-token map of shape (width, height).

        Returns:
            Tensor: Bool mask of shape (num_grid_cells, grid_size ** 2).
        """
        # (width, height) -> (g_h, g_w, grid_size, grid_size)
        cells = pad_mask.unfold(0, self.grid_size, self.grid_size).unfold(1, self.grid_size, self.grid_size)

        # (g_h, g_w, grid_size, grid_size) -> (num_grid_cells, grid_size ** 2)
        cell_real = cells.reshape(-1, self.grid_size * self.grid_size)

        # There has to be at least one real token per cell
        if not bool(cell_real.any(dim=1).all()):
            raise ValueError("grid cell without a real token, the padding rule is broken")

        return cell_real

    @staticmethod
    def _masked_pool(k_v: Tensor, cell_real: Tensor, batch_size: int) -> Tensor:
        """
        Pools every grid cell over its real tokens only.

        Args:
            k_v (Tensor): The grid tokens of shape (batch_size * num_grid_cells, grid_size ** 2, d_model).
            cell_real (Tensor): Bool mask of shape (num_grid_cells, grid_size ** 2).
            batch_size (int): The number of images, the cell mask repeats over them.

        Returns:
            Tensor: The pooled queries of shape (batch_size * num_grid_cells, 1, d_model).
        """
        # (num_grid_cells, grid_size ** 2) -> (batch_size * num_grid_cells, grid_size ** 2, 1)
        weights = cell_real.repeat(batch_size, 1).to(k_v.dtype).unsqueeze(-1)

        # Sum the real tokens of each cell
        summed = (k_v * weights).sum(dim=1, keepdim=True)

        # Divide by the number of real tokens, which is never zero after _cell_mask
        counts = weights.sum(dim=1, keepdim=True)

        return summed / counts

    def forward(self, x: Tensor, pad_mask: Optional[Tensor] = None) -> Tensor:
        """
        Forward pass through the Grid Attention Module.

        Args:
            x (Tensor): The input tensor of shape (batch_size, d_model, width, height).
            pad_mask (Optional[Tensor]): Real-token map of x of shape (width, height), as
                returned by GridPadding. Defaults to None, which keeps the padded tokens in
                both the pooled query and the keys.

        Returns:
            Tensor: The output tensor with the shape (batch_size, seq_length, d_model)
        """
        # Get batch size, width, height and d_model
        batch_size, d_model, width, height = x.shape

        # Ensure square input size
        assert width == height

        # Get the number of grid cells for each dimension
        g_h, g_w = height // self.grid_size, width // self.grid_size

        # Calculate the total number of grid cells
        num_grid_cells = g_h * g_w

        # Apply average pooling to each grid
        q = self.avg_pooling_layer(x)

        # (batch_size, d_model, width, height) -> (batch_size, seq_length, d_model)
        q = q.flatten(2).permute(0, 2, 1)

        # (batch_size, seq_length, d_model) -> (batch_size * num_grid_cells 1, d_model)
        q = q.reshape(batch_size * num_grid_cells, d_model).unsqueeze(dim=1)

        # Build the grid of shape (batch_size * num_grid_cells, GRID_SIZE * GRID_SIZE, d_model)
        k_v = self._unfold(x)

        # Mask the padding tokens out of the query and out of the keys
        key_mask = None
        if pad_mask is not None:
            cell_real = self._cell_mask(pad_mask)

            # Overwrite the average pooling applied to each grid
            q = self._masked_pool(k_v, cell_real, batch_size)

            # (num_grid_cells, grid_size ** 2) -> (batch_size * num_grid_cells, 1, 1, grid_size ** 2)
            key_mask = cell_real.repeat(batch_size, 1).view(-1, 1, 1, self.grid_size ** 2)

        # Compute cross attention
        attention = self.cross_attention(q, k_v, k_v, mask=key_mask)

        # Residual connection
        output = q + attention

        # (batch_size * num_grid_cells, 1, d_model) -> (batch_size, num_grid_cells, d_model)
        output = output.reshape(batch_size, num_grid_cells, d_model)

        return output


class AdaptiveTokenMerger(nn.Module):
    def __init__(
            self,
            grid_size: int,
            num_heads: int,
            d_model: int,
            ff_dim: int,
            dropout: float = 0.1
    ) -> None:
        """
        Initialize the Adaptive Token Merger.

        Args:
            grid_size (int): The size of each grid cell.
            num_heads (int): The number of attention heads.
            d_model (int): The hidden dimension.
            ff_dim (int): The dimension of the feed-forward network.
            dropout (float): The dropout probability.
        """
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads

        # Layer normalization before grid attention
        self.ln_1 = nn.LayerNorm(d_model)

        # Grid attention
        self.grid_attention = GridAttention(
            hidden_dim=d_model,
            num_heads=num_heads,
            grid_size=grid_size
        )

        # Layer normalization before the feed-forward network
        self.ln_2 = nn.LayerNorm(d_model)

        # The feed-forward network
        self.feed_forward = FeedForwardNetwork(d_model=d_model, ff_dim=ff_dim, dropout=dropout)

    def forward(self, x: Tensor, pad_mask: Optional[Tensor] = None) -> Tensor:
        """
        Forward pass through the Adaptive Token Merger.

        Args:
            x (Tensor): The input tensor.
            pad_mask (Optional[Tensor]): Real-token map of x, None for an all real token map.

        Returns:
            Tensor: The output tensor.
        """
        batch_size, d_model, width, height = x.shape

        # (batch_size, d_model, width, height) -> (batch_size, seq_length, d_model)
        x = x.flatten(2).permute(0, 2, 1)

        # Apply layer normalization on the token sequence
        x = self.ln_1(x)

        # (batch_size, seq_length, d_model) -> (batch_size, d_model, width, height)
        x = x.permute(0, 2, 1).view(batch_size, d_model, width, height)

        # Merge the tokens with grid attention
        x = self.grid_attention(x, pad_mask=pad_mask)

        # Apply layer normalization
        out = self.ln_2(x)

        # Pass through the feed-forward network
        out = self.feed_forward(out)

        # Residual connection
        x = x + out

        return x


class MLPBlock(nn.Module):
    def __init__(self, d_model: int, mlp_dim: int, dropout: float) -> None:
        """
        Initializes the MLPBlock.

        Args:
            d_model (int): The dimension of the model.
            mlp_dim (int): The dimension of the feed-forward network.
            dropout (float): The dropout probability.
        """
        super(MLPBlock, self).__init__()

        # Define the layers of the MLP block using an OrderedDict
        self._modules = OrderedDict([
            ('0', nn.Linear(d_model, mlp_dim, bias=True)),
            ('1', nn.GELU()),
            ('2', nn.Dropout(dropout)),
            ('3', nn.Linear(mlp_dim, d_model, bias=True)),
            ('4', nn.Dropout(dropout))
        ])

        # Initialize the layers
        for m in self._modules.values():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.normal_(m.bias, std=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass of the MLPBlock.

        Args:
            x (Tensor): The input tensor.

        Returns:
            Tensor: The output tensor.
        """
        # Iterate through the layers and apply them sequentially
        for i in range(5):
            x = self._modules[str(i)](x)
        return x


class EncoderBlock(nn.Module):
    def __init__(
            self,
            num_heads: int,
            d_model: int,
            mlp_dim: int,
            dropout: float = 0.0,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes the EncoderBlock.

        Args:
            num_heads (int): The number of attention heads.
            d_model (int): The dimension of the model.
            mlp_dim (int): The dimension of the feed-forward network.
            dropout (float): The dropout probability.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(EncoderBlock, self).__init__()

        # Layer normalization
        self.ln_1 = nn.LayerNorm(normalized_shape=d_model, eps=1e-6)

        # Multi-head self-attention mechanism
        self.self_attention = MultiHeadAttention(
            d_model=d_model,
            num_heads=num_heads
        )

        # Dropout layer
        self.dropout = nn.Dropout(dropout)

        # Layer normalization
        self.ln_2 = nn.LayerNorm(normalized_shape=d_model, eps=1e-6)

        # MLP block
        self.mlp = MLPBlock(d_model, mlp_dim, dropout)

        # Stochastic depth used to randomly drop residual branches
        self.drop_path = StochasticDepth(p=drop_path, mode='row')

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the encoder block.

        Args:
            x (Tensor): Input tensor of shape (batch_size, seq_length, d_model).

        Returns:
            Tensor: The output tensor.
        """
        # Store input tensor
        original = x

        # Apply layer normalization
        x = self.ln_1(x)

        # Calculate self-attention
        x = self.self_attention(x, x, x)

        # Apply dropout
        x = self.dropout(x)

        # Drop the attention branch
        x = self.drop_path(x)

        # Concatenate input and attention output
        x = x + original

        # Apply layer normalization
        y = self.ln_2(x)

        # Pass through the MLP block
        y = self.mlp(y)

        # Drop the MLP branch
        y = self.drop_path(y)

        return x + y


class Encoder(nn.Module):
    def __init__(
            self,
            num_layers: int,
            num_heads: int,
            d_model: int,
            mlp_dim: int,
            dropout: float = 0.0,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes the Encoder.

        Args:
            num_layers (int): The number of encoder layers.
            num_heads (int): The number of attention heads.
            d_model (int): The dimension of the model.
            mlp_dim (int): The dimension of the feed-forward network.
            dropout (float): The dropout probability.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(Encoder, self).__init__()

        # Linearly increase the drop path rate with depth
        drop_paths = [rate.item() for rate in torch.linspace(0, drop_path, num_layers)]

        # Initialize the layers of the encoder
        layers = OrderedDict()
        for i in range(num_layers):
            layers[f'encoder_layer_{i}'] = EncoderBlock(
                num_heads=num_heads,
                d_model=d_model,
                mlp_dim=mlp_dim,
                dropout=dropout,
                drop_path=drop_paths[i]
            )
        self.layers = nn.Sequential(layers)

        # Layer normalization to apply after the encoder layers
        self.ln = nn.LayerNorm(normalized_shape=d_model, eps=1e-6)

    def forward(self, x: Tensor) -> Tensor:
        """
        Forward pass through the encoder.

        Args:
            x (Tensor): The input tensor.

        Returns:
            Tensor: The output tensor.
        """
        # Pass the input through the encoder layers
        x = self.layers(x)

        # Apply layer normalization to the output of the encoder
        x = self.ln(x)

        return x


class VisionTransformerAnyResolution(nn.Module):
    def __init__(
            self,
            num_classes: int = 1000,
            patch_size: int = 16,
            num_tokens: int = 14,
            grid_size: int = 2,
            d_model: int = 768,
            num_heads: int = 12,
            num_layers: int = 12,
            ff_dim: int = 2048,
            mlp_dim: int = 3072,
            dropout: float = 0.0,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes the Vision Transformer Any Resolution (ViTAR).

        Args:
            num_classes (int): The number of classes,
            patch_size (int): The size of the patches.
            num_tokens (int): The number of tokens per image dimension.
            grid_size (int): The size of each grid cell.
            d_model (int): The hidden dimension.
            num_heads (int): The number of attention heads.
            num_layers (int): The number of encoder layers.
            ff_dim (int): The dimension of the feed-forward network.
            mlp_dim (int): The dimension of the mlp network.
            dropout (float): The dropout probability.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(VisionTransformerAnyResolution, self).__init__()
        self.num_tokens = num_tokens
        self.grid_size = grid_size

        # Convolutional layer to create the patches
        self.conv_proj = nn.Conv2d(
            in_channels=3, out_channels=d_model, kernel_size=patch_size, stride=patch_size
        )

        # Calculate the sequence length including the class token
        seq_length = num_tokens ** 2

        # Positional Encoding
        self.pos_encoding = nn.Parameter(torch.zeros(1, seq_length, d_model))

        # Initialize the positional encoding parameters using a truncated normal distribution
        nn.init.trunc_normal_(self.pos_encoding, std=0.02)

        # Grid Padding
        self.grid_padding = GridPadding(grid_size=self.grid_size, num_tokens=self.num_tokens)

        # Create class tokens
        self.class_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # Calculate the sequence length including the class token
        seq_length += 1

        # Adaptive Token Merger (ATM)
        self.adaptive_token_merger = AdaptiveTokenMerger(
            grid_size=grid_size,
            num_heads=num_heads,
            d_model=d_model,
            ff_dim=ff_dim,
            dropout=dropout
        )

        # Initialize the encoder
        self.encoder = Encoder(
            num_layers=num_layers,
            num_heads=num_heads,
            d_model=d_model,
            mlp_dim=mlp_dim,
            dropout=dropout,
            drop_path=drop_path
        )

        # Fully connected layer for the final output
        self.heads = nn.Sequential(OrderedDict([
            ('head', nn.Linear(d_model, num_classes))
        ]))

        # Initialize the Head
        nn.init.trunc_normal_(self.heads.head.weight, std=0.02)
        nn.init.zeros_(self.heads.head.bias)

    def add_pos_encoding(self, x: Tensor, fuzzy_positional_encoding: bool):
        """
        Adds positional encodings to an input tensor.

        Args:
            x (Tensor): The input tensor of shape (batch_size, d_model, width, height).
            fuzzy_positional_encoding (bool): Whether to apply fuzzy positional encodings or not.

        Returns:
            Tensor: The input tensor with the positional encoding.
        """
        # Get the current size
        width, height = x.shape[-2:]

        # Ensure square input size
        assert width == height

        # (seq_length, d_model) -> (width, height, d_model)
        pos_ref = self.pos_encoding.reshape(self.num_tokens, self.num_tokens, -1)

        # (width, height, d_model) -> (1, d_model, width, height)
        pos_ref = pos_ref.permute(2, 0, 1).unsqueeze(0).contiguous()

        if fuzzy_positional_encoding:
            # Create exact token coordinates of shape (height, width, 2)
            cols, rows = torch.meshgrid(
                torch.arange(width, device=x.device),
                torch.arange(height, device=x.device),
                indexing='xy'
            )
            grid = torch.stack((cols, rows), dim=-1).to(x.dtype)

            # Map the token coordinates on the reference grid
            grid = (grid + 0.5) * (self.num_tokens / width) - 0.5

            # Add an uniform jitter in [-0.5, 0.5] token units
            grid += torch.rand_like(grid) - 0.5

            # Normalize token coordinates to match grid_sample() expectations
            grid = (2.0 * grid + 1.0) / self.num_tokens - 1.0
            grid = grid.clamp(min=-1, max=1)

            # (width, height, 2) -> (1, width, height, 2)
            grid = grid.unsqueeze(0)

            # Sample the reference positional embeddings directly at the fuzzy coordinates
            pos = F.grid_sample(
                pos_ref,
                grid,
                mode="bilinear",
                padding_mode="zeros" if x.device.type == "mps" else "border",
                align_corners=False
            )
        else:
            # Use exact reference positions, interpolating only when the token grid differs
            pos = pos_ref if width == self.num_tokens else F.interpolate(
                pos_ref,
                size=(width, height),
                mode='bilinear',
                align_corners=False
            )

        # (1, d_model, width, height) -> (batch_size, d_model, width, height)
        pos = pos.repeat(x.size(0), 1, 1, 1)

        return x + pos

    def _preprocess(self, x: Tensor, fuzzy_positional_encoding: bool, use_pad_mask: bool) -> Tensor:
        """
        Preprocesses the input tensor.

        Args:
            x (Tensor): The input tensor.
            fuzzy_positional_encoding (bool): Whether to apply fuzzy positional encodings or not.
            use_pad_mask (bool): Whether grid attention has to leave the padded tokens out.

        Returns:
            Tensor: The preprocessed tensor.
        """
        # Image to patches
        x = self.conv_proj(x)

        # Add positional encodings
        x = self.add_pos_encoding(x, fuzzy_positional_encoding=fuzzy_positional_encoding)

        # Get batch size, width, height and d_model
        batch_size, d_model, width, height = x.shape

        while width > self.num_tokens or height > self.num_tokens:
            target_dim = self.grid_size * self.num_tokens

            # An un-padded token map has no slots to mask out
            pad_mask = None

            # Apply grid padding
            if target_dim > width > self.num_tokens or target_dim > height > self.num_tokens:
                x, pad_mask = self.grid_padding(x, target_dim=target_dim, return_mask=True)

            # Pad a single token to keep an indivisible token map from being truncated
            elif width % self.grid_size != 0 or height % self.grid_size != 0:
                x, pad_mask = self.grid_padding(x, target_dim=width + 1, return_mask=True)

            # The fill already neutralises the padded slots, so only the callers that ask for
            # the mask get it
            if not use_pad_mask:
                pad_mask = None

            # Apply the Adaptive token merger with Grid Attention
            x = self.adaptive_token_merger(x, pad_mask=pad_mask)

            # (batch_size, seq_length, d_model) -> (batch_size, d_model, seq_length)
            x = x.permute(0, 2, 1)

            # Get the target size
            size = int(x.shape[-1] ** 0.5)

            # (batch_size, d_model, seq_length) -> (batch_size, d_model, width, height)
            x = x.reshape(batch_size, d_model, size, size)

            # Get widt and height
            width, height = x.shape[-2:]

        # (batch, d_model, width, height) -> (batch, seq_length, d_model)
        x = x.flatten(2).permute(0, 2, 1)

        # Expand the class token to match the embedding tensors
        class_tokens = self.class_token.expand(batch_size, -1, -1)

        # Concatenate the class token with the embeddings
        x = torch.cat([class_tokens, x], dim=1)

        return x

    def forward(self, x: Tensor, fuzzy_positional_encoding: bool = False, use_pad_mask: bool = False) -> Tensor:
        """
        Forward pass of the Vision Transformer.

        Args:
            x (Tensor): The input tensor.
            fuzzy_positional_encoding (bool): Whether to apply fuzzy positional encodings or not.
            use_pad_mask (bool): Whether grid attention has to leave the padded tokens out.

        Returns:
            Tensor: The output tensor.
        """
        # Create embeddings and add a class token
        out = self._preprocess(
            x,
            fuzzy_positional_encoding=fuzzy_positional_encoding,
            use_pad_mask=use_pad_mask
        )

        # Run encoder
        out = self.encoder(out)

        # Extract the class token
        out = out[:, 0]

        # Returns the image embedding
        out = self.heads(out)

        return out


class VisionTransformerAnyResolutionL32(BaseModel):
    def __init__(
            self,
            image_size: int = 224,
            num_classes: int = 1000,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes a ViTAR-Large model with a patch size of 32.

        Args:
            image_size (int): The size of the input image.
            num_classes (int): The number of classes.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(VisionTransformerAnyResolutionL32, self).__init__(
            image_size=image_size,
            num_classes=num_classes,
            drop_path=drop_path
        )

    def _initialize_model(self, **kwargs) -> nn.Module:
        """
        Initializes the specific classification model

        Args:
            **kwargs: Additional arguments specific to the model.

        Returns:
            nn.Module: The initialized model.
        """
        return VisionTransformerAnyResolution(
            num_classes=kwargs["num_classes"],
            patch_size=32,
            d_model=1024,
            num_heads=16,
            num_layers=24,
            mlp_dim=4096,
            drop_path=kwargs["drop_path"]
        )

    def _replace_last_layer(self) -> None:
        num_features = self.classification_model.heads.head.in_features
        self.classification_model.heads.head = nn.Linear(num_features, self.num_classes)


class VisionTransformerAnyResolutionL16(BaseModel):
    def __init__(
            self,
            image_size: int = 224,
            num_classes: int = 1000,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes a ViTAR-Large model with a patch size of 16.

        Args:
            image_size (int): The size of the input image.
            num_classes (int): The number of classes.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(VisionTransformerAnyResolutionL16, self).__init__(
            image_size=image_size,
            num_classes=num_classes,
            drop_path=drop_path
        )

    def _initialize_model(self, **kwargs) -> nn.Module:
        """
        Initializes the specific classification model

        Args:
            **kwargs: Additional arguments specific to the model.

        Returns:
            nn.Module: The initialized model.
        """
        return VisionTransformerAnyResolution(
            num_classes=kwargs["num_classes"],
            patch_size=16,
            d_model=1024,
            num_heads=16,
            num_layers=24,
            mlp_dim=4096,
            drop_path=kwargs["drop_path"]
        )

    def _replace_last_layer(self) -> None:
        num_features = self.classification_model.heads.head.in_features
        self.classification_model.heads.head = nn.Linear(num_features, self.num_classes)


class VisionTransformerAnyResolutionB32(BaseModel):
    def __init__(
            self,
            image_size: int = 224,
            num_classes: int = 1000,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes a ViTAR-Base model with a patch size of 32.

        Args:
            image_size (int): The size of the input image.
            num_classes (int): The number of classes.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(VisionTransformerAnyResolutionB32, self).__init__(
            image_size=image_size,
            num_classes=num_classes,
            drop_path=drop_path
        )

    def _initialize_model(self, **kwargs) -> nn.Module:
        """
        Initializes the specific classification model

        Args:
            **kwargs: Additional arguments specific to the model.

        Returns:
            nn.Module: The initialized model.
        """
        return VisionTransformerAnyResolution(
            num_classes=kwargs["num_classes"],
            patch_size=32,
            d_model=768,
            num_heads=12,
            num_layers=12,
            mlp_dim=3072,
            drop_path=kwargs["drop_path"]
        )

    def _replace_last_layer(self) -> None:
        num_features = self.classification_model.heads.head.in_features
        self.classification_model.heads.head = nn.Linear(num_features, self.num_classes)


class VisionTransformerAnyResolutionB16(BaseModel):
    def __init__(
            self,
            image_size: int = 224,
            num_classes: int = 1000,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes a ViTAR-Base model with a patch size of 16.

        Args:
            image_size (int): The size of the input image.
            num_classes (int): The number of classes.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(VisionTransformerAnyResolutionB16, self).__init__(
            image_size=image_size,
            num_classes=num_classes,
            drop_path=drop_path
        )

    def _initialize_model(self, **kwargs) -> nn.Module:
        """
        Initializes the specific classification model

        Args:
            **kwargs: Additional arguments specific to the model.

        Returns:
            nn.Module: The initialized model.
        """
        return VisionTransformerAnyResolution(
            num_classes=kwargs["num_classes"],
            patch_size=16,
            d_model=768,
            num_heads=12,
            num_layers=12,
            mlp_dim=3072,
            drop_path=kwargs["drop_path"]
        )

    def _replace_last_layer(self) -> None:
        num_features = self.classification_model.heads.head.in_features
        self.classification_model.heads.head = nn.Linear(num_features, self.num_classes)


class VisionTransformerAnyResolutionT16(BaseModel):
    def __init__(
            self,
            image_size: int = 224,
            num_classes: int = 1000,
            drop_path: float = 0.0
    ) -> None:
        """
        Initializes a ViTAR-Tiny model with a patch size of 16.

        Args:
            image_size (int): The size of the input image.
            num_classes (int): The number of classes.
            drop_path (float): The drop probability used for randomly dropping residual branches.
        """
        super(VisionTransformerAnyResolutionT16, self).__init__(
            image_size=image_size,
            num_classes=num_classes,
            drop_path=drop_path
        )

    def _initialize_model(self, **kwargs) -> nn.Module:
        """
        Initializes the specific classification model

        Args:
            **kwargs: Additional arguments specific to the model.

        Returns:
            nn.Module: The initialized model.
        """
        return VisionTransformerAnyResolution(
            num_classes=kwargs["num_classes"],
            patch_size=16,
            d_model=192,
            num_heads=3,
            num_layers=12,
            mlp_dim=768,
            drop_path=kwargs["drop_path"]
        )

    def _replace_last_layer(self) -> None:
        """
        Replaces the last layer of the model.
        """
        num_features = self.classification_model.heads.head.in_features
        self.classification_model.heads.head = nn.Linear(num_features, self.num_classes)
