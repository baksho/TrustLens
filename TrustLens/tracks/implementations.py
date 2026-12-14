"""Concrete tracks. Heavy dependencies are imported inside methods."""

from __future__ import annotations

import torch.nn as nn

from trustlens.data.base import TrackData
from trustlens.tracks.base import Track, register


@register
class SyntheticTabularTrack(Track):
    name = "synthetic_tabular"
    modality = "tabular"

    def _make_data(self, seed: int) -> TrackData:
        from trustlens.data.synthetic_tabular import make_tabular_data
        return make_tabular_data(seed, self.cfg.data)

    def build_model(self, seed: int, member: int = 0) -> nn.Module:
        import torch
        from trustlens.models.vision_and_tabular import MLP
        torch.manual_seed(self.run_seed(seed, member))
        d = self.cfg.data
        return MLP(d.d_causal + d.d_spurious + d.d_noise, self.n_classes,
                   tuple(self.cfg.model.hidden), float(self.cfg.model.get("dropout", 0.0)))


@register
class SyntheticSequenceTrack(Track):
    name = "synthetic_sequence"
    modality = "tokens"
    input_key = "tokens"
    uses_transformer_lens = True

    def _make_data(self, seed: int) -> TrackData:
        from trustlens.data.synthetic_sequence import make_sequence_data
        return make_sequence_data(seed, self.cfg.data)

    def build_model(self, seed: int, member: int = 0) -> nn.Module:
        from trustlens.data.synthetic_sequence import vocab_size
        from trustlens.models.transformers_tl import TinyTransformerClassifier
        m = self.cfg.model
        return TinyTransformerClassifier(vocab_size(self.cfg.data), self.cfg.data.seq_len + 1, self.n_classes,
                                         m.n_layers, m.d_model, m.n_heads, m.d_mlp,
                                         seed=self.run_seed(seed, member))

    @property
    def baseline_token(self) -> int:
        from trustlens.data.synthetic_sequence import PAD
        return PAD


@register
class ColoredMNISTTrack(Track):
    name = "colored_mnist"
    modality = "image"

    def prepare_data(self) -> None:
        if not self.cfg.data.get("fake_data", False):
            from trustlens.data.colored_mnist import load_mnist_arrays
            load_mnist_arrays(self.paths.data)

    def _make_data(self, seed: int) -> TrackData:
        from trustlens.data.colored_mnist import make_colored_mnist_data
        return make_colored_mnist_data(seed, self.cfg.data, self.paths.data)

    def build_model(self, seed: int, member: int = 0) -> nn.Module:
        import torch
        from trustlens.models.vision_and_tabular import SmallCNN
        torch.manual_seed(self.run_seed(seed, member))
        return SmallCNN(self.n_classes, 3, int(self.cfg.model.width))


@register
class CIFAR10ResNet18Track(Track):
    name = "cifar10_resnet18"
    modality = "image"

    def prepare_data(self) -> None:
        if self.cfg.data.get("fake_data", False):
            return
        from trustlens.data.cifar10 import load_cifar10_arrays, prepare_cifar10c
        load_cifar10_arrays(self.paths.data)
        prepare_cifar10c(self.paths.data, list(self.cfg.data.corruptions))

    def _make_data(self, seed: int) -> TrackData:
        from trustlens.data.cifar10 import make_cifar10_data
        return make_cifar10_data(seed, self.cfg.data, self.paths.data)

    def build_model(self, seed: int, member: int = 0) -> nn.Module:
        import torch
        from trustlens.models.vision_and_tabular import ResNet18CIFAR
        torch.manual_seed(self.run_seed(seed, member))
        return ResNet18CIFAR(self.n_classes)

    def augment(self):
        from trustlens.training.augment import cifar_crop_flip
        return cifar_crop_flip


@register
class CivilCommentsGPT2Track(Track):
    name = "civilcomments_gpt2"
    modality = "tokens"
    input_key = "tokens"
    uses_transformer_lens = True

    def __init__(self, cfg, paths):
        super().__init__(cfg, paths)
        self._tokenizer = None
        self._base_state = None

    @property
    def fake(self) -> bool:
        return bool(self.cfg.data.get("fake_data", False))

    def tokenizer(self):
        if self._tokenizer is None:
            if self.fake:
                from trustlens.tracks.fakes import FakeTokenizer
                self._tokenizer = FakeTokenizer()
            else:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.cfg.model.pretrained_name)
        return self._tokenizer

    def prepare_data(self) -> None:
        if not self.fake:
            from trustlens.data.civilcomments import prepare_civilcomments
            prepare_civilcomments(self.paths.data)

    def _make_data(self, seed: int) -> TrackData:
        from trustlens.data.civilcomments import make_civil_data
        return make_civil_data(seed, self.cfg.data, self.paths.data, self.tokenizer(),
                               self.paths.data / "civilcomments")

    def _base_tl(self):
        """Pretrained TL model; loaded once, then deep-copied per member."""
        import copy
        if self._base_state is None:
            if self.fake:
                from trustlens.tracks.fakes import fake_gpt2_like
                self._base_state = fake_gpt2_like()
            else:
                from transformer_lens import HookedTransformer
                self._base_state = HookedTransformer.from_pretrained(self.cfg.model.pretrained_name, device="cpu")
        return copy.deepcopy(self._base_state)

    def build_model(self, seed: int, member: int = 0) -> nn.Module:
        import torch
        from trustlens.models.transformers_tl import GPT2Classifier
        torch.manual_seed(self.run_seed(seed, member))
        return GPT2Classifier(self.n_classes, int(self.cfg.model.n_frozen_blocks), tl_model=self._base_tl())

    @property
    def baseline_token(self) -> int:
        tok = self.tokenizer()
        return tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
