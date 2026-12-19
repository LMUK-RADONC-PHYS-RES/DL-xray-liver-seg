"""The no-motion baseline of the article (NoRegRef): the pDRR label propagated unchanged to every target image.
Settings and paths: config.py.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import config  # noqa: E402  (sets the paths, puts auxiliary/ and models/ on sys.path)

import numpy as np  # noqa: E402

from utilities import list_images, read_image, write_label  # noqa: E402


def main():
    for scan in config.scans():
        for imager in config.imagers:
            folder = os.path.join(config.path_project_data, scan, imager)
            pDRR_label = (read_image(os.path.join(folder, 'pDRR_label.mha'))[0] > 0.5).astype(np.uint8)
            out = os.path.join(config.path_results_inference, 'NoRegRef', scan, imager)
            os.makedirs(out, exist_ok=True)
            for path in list_images(os.path.join(folder, 'tDRR')):
                _, header = read_image(path)
                write_label(pDRR_label, header, os.path.join(out, os.path.basename(path)))


if __name__ == '__main__':
    main()
