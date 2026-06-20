from .convert import Data
import os
from glob import glob

def iter_data():
    root = os.path.dirname(__file__)
    for file in glob(f"{root}/preprocessed/*.h5"):
        yield Data(file)