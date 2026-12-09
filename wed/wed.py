

from medphunc.image_analysis.water_equivalent_diameter import WED
import numpy as np
import pydicom


def wed(im: np.array, d: pydicom.Dataset) -> dict:
    
    wed = WED.from_volume(im, d, method='full')
    # WED.ssde is already a single value (medphunc takes .iloc[0] itself)
    wed.wed_results['ssde'] = wed.ssde
    
    return wed.wed_results


