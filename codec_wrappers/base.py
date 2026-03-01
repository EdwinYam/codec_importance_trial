from abc import ABC, abstractmethod
from dataclasses import dataclass
import torch


@dataclass
class CodecInfo:
    name: str
    sample_rate: int
    frame_rate: float
    num_codebooks: int
    codebook_size: int
    frame_duration_ms: float


class CodecInterface(ABC):
    """Unified interface for neural audio codecs that expose RVQ tokens."""

    @abstractmethod
    def load(self, device: str = "cuda") -> None:
        ...

    @abstractmethod
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """Encode waveform to RVQ tokens.

        Args:
            wav: [1, T] mono waveform at codec's native sample rate

        Returns:
            codes: [K, N] int tensor, K=num_codebooks, N=num_frames
        """
        ...

    @abstractmethod
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Decode RVQ tokens back to waveform.

        Args:
            codes: [K, N] int tensor

        Returns:
            wav: [1, T] mono waveform
        """
        ...

    @abstractmethod
    def decode_partial(self, codes: torch.Tensor, n_layers: int) -> torch.Tensor:
        """Decode using only the first n_layers of RVQ.

        Args:
            codes: [K, N] full codes
            n_layers: number of layers to use (1..K)

        Returns:
            wav: [1, T] reconstructed waveform from partial codes
        """
        ...

    @abstractmethod
    def info(self) -> CodecInfo:
        ...
