"""
modules-core: the core analysis module service for the image-analysis-pipeline.

Each analysis is registered below with a version. Bump an analysis's version whenever a change could alter
its results; the pipeline stores the version with every result. The HTTP contract is in
``module_service/contract.py``.
"""
import logging
import logging.config

import dotenv

dotenv.load_dotenv()

from module_service import Analysis, create_app  # noqa: E402

from ct_brain_iq.main import run_ctiq_functions, evaluate_lens_sparing, assess_centrality  # noqa: E402
from infant_dx.main import infant_dx_iq  # noqa: E402
from wed.wed import wed  # noqa: E402

logging.config.fileConfig('logging.conf', disable_existing_loggers=False)
logger = logging.getLogger(__name__)

ANALYSES = [
    Analysis('CTBrainQuality', run_ctiq_functions, '1.0.0',
             'CT brain image quality: noise, MTF, positioning angle, centrality, detectability'),
    Analysis('EyeLens', evaluate_lens_sparing, '1.0.0', 'Whether the eye lenses are in the CT head scan range'),
    Analysis('Isocenter', assess_centrality, '1.0.0', 'Patient centring relative to the CT isocentre'),
    Analysis('WED', wed, '1.0.0', 'Water-equivalent diameter and SSDE'),
    Analysis('Infant CXR IQ', infant_dx_iq, '1.0.0', 'Infant chest X-ray detector dose metric'),
]

app = create_app(ANALYSES, service_name='modules-core')
