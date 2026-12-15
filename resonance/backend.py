"""Lazy speech backends. Keep the MLX and PyTorch dependencies disjoint."""

import sys
from types import SimpleNamespace

import numpy as np

WINDOWS = sys.platform == "win32"


def load_model(path):
    if WINDOWS:
        return TorchSpeech(path)
    from mlx_audio.tts.utils import load_model as mlx_load

    return mlx_load(path)


def seed_rng(seed):
    if WINDOWS:
        import torch

        torch.manual_seed(seed)
    else:
        import mlx.core as mx

        mx.random.seed(seed)


def clear_cache():
    if WINDOWS:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        import mlx.core as mx

        mx.clear_cache()


def reference_array(samples):
    if WINDOWS:
        return np.asarray(samples, dtype=np.float32)
    import mlx.core as mx

    return mx.array(samples)


class TorchSpeech:
    """Qwen's Python API returns complete utterances at 24 kHz."""

    def __init__(self, path):
        import torch
        from qwen_tts import Qwen3TTSModel

        cuda = torch.cuda.is_available()
        self.model = Qwen3TTSModel.from_pretrained(
            str(path),
            device_map="cuda:0" if cuda else "cpu",
            dtype=torch.float16 if cuda else torch.float32,
            attn_implementation="sdpa",
            local_files_only=True,
        )

    @staticmethod
    def packet(result):
        waves, rate = result
        if rate != 24000 or len(waves) != 1:
            raise ValueError("Expected one 24 kHz result from Qwen.")
        return SimpleNamespace(audio=np.asarray(waves[0], dtype=np.float32))

    def extract_speaker_embedding(self, samples):
        return self.model.create_voice_clone_prompt(
            ref_audio=(samples, 24000), x_vector_only_mode=True
        )[0].ref_spk_embedding

    def generate(
        self,
        *,
        text,
        ref_audio,
        temperature,
        max_tokens,
        ref_text=None,
        lang_code="english",
        stream=False,
        streaming_interval=None,
        **kwargs,
    ):
        if ref_text is None:
            from qwen_tts import VoiceClonePromptItem

            vector = self.extract_speaker_embedding(ref_audio)
            prompt = VoiceClonePromptItem(
                ref_code=None,
                ref_spk_embedding=vector,
                x_vector_only_mode=True,
                icl_mode=False,
            )
            kwargs["voice_clone_prompt"] = [prompt]
        else:
            if isinstance(ref_audio, str):
                import soundfile as sf

                ref_audio, rate = sf.read(ref_audio, dtype="float32")
            else:
                rate = 24000
            kwargs.update(ref_audio=(ref_audio, rate), ref_text=ref_text)
        # The PyTorch API accepts the complete text. Keep short phrases
        # from running to the global 400-frame ceiling on a stalled decoder.
        limit = min(max_tokens, max(80, 32 + 3 * len(text)))
        packet = self.packet(
            self.model.generate_voice_clone(
                text=text,
                language=lang_code,
                temperature=temperature,
                non_streaming_mode=True,
                max_new_tokens=limit,
                **kwargs,
            )
        )

        audio = packet.audio
        if (
            len(audio) >= (limit - 1) * 1920
            or not np.isfinite(audio).all()
            or not audio.size
            or audio.std() < 0.004
        ):
            raise ValueError(
                "Speech was too quiet or exceeded the expected length. Try a shorter sentence or a different reference."
            )
        yield packet

    def generate_voice_design(self, *, max_tokens, **kwargs):
        yield self.packet(
            self.model.generate_voice_design(max_new_tokens=max_tokens, **kwargs)
        )
