"""Ariadne-CPU: a CPU-first codec around the published Ariadne scientific field tokenizer
(Lingsch et al., arXiv:2612.19893; https://github.com/LeviLingsch/Ariadne).

    from ariadne_cpu import Tokenizer
    codec = Tokenizer.from_checkpoint("ariadne_final.pt", threads=4)
    enc = codec.encode(field)                 # (128, 128) float array
    codec.save(enc, "wave.acpu"); rec = codec.decode(codec.load("wave.acpu"))
"""
__version__ = "0.1.0.dev0"
__all__ = ["Tokenizer", "Encoded", "Identity", "Affine", "__version__"]


def __getattr__(name):            # lazy: `import ariadne_cpu.tokenfile` must not import torch
    if name == "Tokenizer":
        from ariadne_cpu.runtime import Tokenizer
        return Tokenizer
    if name == "Encoded":
        from ariadne_cpu.tokenfile import Encoded
        return Encoded
    if name in ("Identity", "Affine"):
        from ariadne_cpu import normalise
        return getattr(normalise, name)
    raise AttributeError(name)
