import sys
import os
import torch

sys.path.insert(0, "/home/dala/share/personalplex_trials2/nvidia-personaplex/moshi")

from .base import CodecInterface, CodecInfo


class MimiCodec(CodecInterface):
    """Mimi codec from Kyutai/Moshi — 24 kHz, 8 RVQ codebooks, 12.5 fps."""

    def __init__(self, weight_path: str | None = None, num_codebooks: int = 8):
        self.weight_path = weight_path or os.getenv(
            "MIMI_WEIGHT_PATH",
            os.path.expanduser(
                "~/.cache/huggingface/hub/models--nvidia--personaplex-7b-v1/"
                "snapshots/3343b641d663e4c851120b3575cbdfa4cc33e7fa/"
                "tokenizer-e351c8d8-checkpoint125.safetensors"
            ),
        )
        self._num_codebooks = num_codebooks
        self.model = None
        self.device = "cpu"

    def load(self, device: str = "cuda") -> None:
        from moshi.models.loaders import get_mimi

        self.device = device
        self.model = get_mimi(self.weight_path, device=device)
        self.model.set_num_codebooks(self._num_codebooks)
        self.model.eval()

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        x = wav.unsqueeze(0).to(self.device)  # [1, 1, T]
        codes = self.model.encode(x)  # [1, K, N]
        return codes[0]  # [K, N]

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        x = codes.unsqueeze(0).to(self.device)  # [1, K, N]
        wav = self.model.decode(x)  # [1, 1, T]
        return wav[0]  # [1, T]

    @torch.no_grad()
    def decode_partial(self, codes: torch.Tensor, n_layers: int) -> torch.Tensor:
        partial = codes[:n_layers]  # [n_layers, N]
        orig_num = self.model.num_codebooks
        self.model.set_num_codebooks(n_layers)
        wav = self.decode(partial)
        self.model.set_num_codebooks(orig_num)
        return wav

    def info(self) -> CodecInfo:
        return CodecInfo(
            name="mimi",
            sample_rate=24000,
            frame_rate=12.5,
            num_codebooks=self._num_codebooks,
            codebook_size=2048,
            frame_duration_ms=1000.0 / 12.5,  # 80ms
        )
