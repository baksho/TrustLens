"""Model definitions. Every model implements

    forward(**inputs) -> logits
    forward_with_features(**inputs) -> (logits, {layer_name: (n, d) features})

with the penultimate representation under the key ``"penultimate"``.
TransformerLens-based models live in tiny_transformer.py / gpt2_classifier.py
and are imported only when needed (``[mech]`` extra)."""
