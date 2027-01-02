"""Retired placeholder: this module does not contain experimental Perturb-seq data.

The previous implementation embedded control-expression and knockout-shift arrays
in source code while describing them as experimentally measured. Those values
were not loaded from a real Perturb-seq count matrix and must not be used as
ground truth or reported as external validation.

Use a documented, versioned experimental dataset and an independent evaluation
split before implementing a Perturb-seq benchmark.
"""

def get_gold_standard_perturb_seq_dataset():
    raise RuntimeError(
        "No validated experimental Perturb-seq dataset is bundled here. "
        "The former hard-coded placeholder has been retired."
    )

def evaluate_perturb_seq_predictions(*args, **kwargs):
    raise RuntimeError(
        "Perturb-seq evaluation disabled: no experimental measurement matrix "
        "is loaded by this project version."
    )
