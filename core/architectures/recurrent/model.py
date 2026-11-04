import torch
from torch import nn

from core.interfaces import SequenceEncoderInterface


class RecurrentSequenceEncoder(nn.Module, SequenceEncoderInterface):
    """Shared implementation for causal recurrent sequence encoders."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 384,
        n_layers: int = 4,
        dropout: float = 0.1,
        cell_type: str = "gru",
    ):
        super().__init__()

        if min(vocab_size, d_model, n_layers) <= 0:
            raise ValueError("Model dimensions must be positive.")

        cell_type = cell_type.lower()
        cells = {
            "rnn": nn.RNN,
            "lstm": nn.LSTM,
            "gru": nn.GRU,
        }

        if cell_type not in cells:
            raise ValueError(f"Unsupported recurrent cell: {cell_type}")

        self.cell_type = cell_type
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.architecture_name = cell_type

        self.token_embeddings = nn.Embedding(vocab_size, d_model)

        recurrent_class = cells[cell_type]

        kwargs = {
            "input_size": d_model,
            "hidden_size": d_model,
            "num_layers": n_layers,
            "batch_first": True,
        }

        if cell_type == "rnn":
            kwargs["nonlinearity"] = "tanh"

        if n_layers > 1:
            kwargs["dropout"] = dropout

        self.recurrent = recurrent_class(**kwargs)
        self.output_norm = nn.LayerNorm(d_model)

        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    @property
    def output_dimension(self) -> int:
        return self.d_model

    def encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2:
            raise ValueError(
                "token_ids must have shape [batch, sequence_length]."
            )

        if token_ids.shape[1] == 0:
            raise ValueError("Input sequence cannot be empty.")

        if token_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError("token_ids must contain integer token IDs.")

        if torch.any(token_ids < 0) or torch.any(token_ids >= self.vocab_size):
            raise ValueError("Input contains token IDs outside the vocabulary.")

        x = self.token_embeddings(token_ids)
        output, _ = self.recurrent(x)

        return self.output_norm(output)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.encode(token_ids)


class RNNEncoder(RecurrentSequenceEncoder):
    def __init__(self, vocab_size, d_model=384, n_layers=4, dropout=0.1):
        super().__init__(vocab_size, d_model, n_layers, dropout, "rnn")


class LSTMEncoder(RecurrentSequenceEncoder):
    def __init__(self, vocab_size, d_model=384, n_layers=4, dropout=0.1):
        super().__init__(vocab_size, d_model, n_layers, dropout, "lstm")


class GRUEncoder(RecurrentSequenceEncoder):
    def __init__(self, vocab_size, d_model=384, n_layers=4, dropout=0.1):
        super().__init__(vocab_size, d_model, n_layers, dropout, "gru")
