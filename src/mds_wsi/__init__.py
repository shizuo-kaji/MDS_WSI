"""PyTorch companion package for WSI-based morphological assessment of cytogenetically defined MDS.

Reference:
    Kaji, S., Kawai, H., Shimbo, K., Maeda, T., Matsuda, A., & Mori, J.
    Deep learning-based morphological assessment of myelodysplastic syndrome on bone marrow smears.
    Leukemia Research 157, 107923 (2025). https://doi.org/10.1016/j.leukres.2025.107923
"""

from .config import MODEL_PRESETS, WSIExperimentConfig
from .model import MDSClassifier
from .segmentation import SimpleUNet
from .stats import delong_roc_test

__version__ = "1.1.0"

__all__ = [
    "MDSClassifier",
    "MODEL_PRESETS",
    "SimpleUNet",
    "WSIExperimentConfig",
    "__version__",
    "delong_roc_test",
]
