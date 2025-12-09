from .utils.base import (
    prepare_to_run
)
from .utils.model import (
    load_model
)
from .utils.io import (
    load_infer_data
)
from .utils.vis import (
    colorize_distance,
    concatenate_images
)
from .utils.d2pc import (
    distance2pointcloud
)

from .predictor import (
    OrbPredictor,
    predict_pano_depth
)

# COLMAP export is optional (requires pycolmap)
try:
    from .export_colmap import export_to_colmap
    _HAS_COLMAP_EXPORT = True
except ImportError:
    _HAS_COLMAP_EXPORT = False
    export_to_colmap = None

__all__ = [
    # Legacy CLI API
    'prepare_to_run',
    'load_model',
    'load_infer_data',
    'colorize_distance',
    'concatenate_images',
    'distance2pointcloud',

    # New simple API
    'OrbPredictor',
    'predict_pano_depth',

    # COLMAP export (optional)
    'export_to_colmap',
]
