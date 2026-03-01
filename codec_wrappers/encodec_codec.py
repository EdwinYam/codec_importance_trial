import torch
from .base import CodecInterface, CodecInfo


class EncodecCodec(CodecInterface):
    """Meta's EnCodec — 24 kHz, up to 32 RVQ codebooks, 75 fps.

    Used as a SoundStream-like baseline (similar architecture to Lyra v2).
    At bandwidth=6.0 kbps we get 8 codebooks; 3.0 → 4 codebooks, etc.
    """

    def __init__(self, bandwidth: float = 6.0):
        self.bandwidth = bandwidth
        self.model = None
        self.device = "cpu"

    def load(self, device: str = "cuda") -> None:
        from encodec import EncodecModel

        self.device = device
        self.model = EncodecModel.encodec_model_24khz()
        self.model.set_target_bandwidth(self.bandwidth)
        self.model.to(device)
        self.model.eval()

    @property
    def _num_codebooks(self) -> int:
        bw_to_nq = {1.5: 2, 3.0: 4, 6.0: 8, 12.0: 16, 24.0: 32}
        return bw_to_nq.get(self.bandwidth, 8)

    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        x = wav.unsqueeze(0).to(self.device)  # [1, 1, T]
        frames = self.model.encode(x)
        # frames is list of (codes, scale); for 24k model, typically 1 frame
        all_codes = torch.cat([f[0] for f in frames], dim=-1)  # [1, K, N]
        return all_codes[0]  # [K, N]

    @torch.no_grad()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        x = codes.unsqueeze(0).to(self.device)  # [1, K, N]
        frames = [(x, None)]
        wav = self.model.decode(frames)  # [1, 1, T]
        return wav[0]  # [1, T]

    @torch.no_grad()
    def decode_partial(self, codes: torch.Tensor, n_layers: int) -> torch.Tensor:
        K = codes.shape[0]
        padded = codes.clone()
        padded[n_layers:] = 0
        x = padded.unsqueeze(0).to(self.device)  # [1, K, N]
        frames = [(x, None)]
        wav = self.model.decode(frames)
        return wav[0]

    def info(self) -> CodecInfo:
        return CodecInfo(
            name="encodec",
            sample_rate=24000,
            frame_rate=75.0,
            num_codebooks=self._num_codebooks,
            codebook_size=1024,
            frame_duration_ms=1000.0 / 75.0,  # ~13.3ms
        )
