"""Liver center-of-mass (COM) extraction.

``com2d`` gives the pixel centroid ``(row, col)`` of a 2D mask. ``com3d`` gives the world-mm centroid
of a 3D mask via SimpleITK's ``TransformContinuousIndexToPhysicalPoint``, which applies the full
direction matrix.
"""
import numpy as np
from scipy.ndimage import center_of_mass


def com2d(mask):
    """Pixel-index centroid ``(row, col)`` of a 2D boolean mask, or ``None`` if empty."""
    idx = np.column_stack(np.nonzero(np.asarray(mask, dtype=bool)))
    if idx.shape[0] == 0:
        return None
    return idx.mean(axis=0).astype(float)


def com3d(mask, img):
    """World-frame (mm) centroid of a 3D boolean mask, or ``None`` if empty.

    ``mask`` must be the array from ``sitk.GetArrayFromImage(img)`` (axis order
    ``[z, y, x]``); ``img`` supplies the origin/spacing/direction used to convert
    the voxel-index centroid to world mm.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None
    com_zyx = center_of_mass(mask.astype(np.float64))
    com_xyz_index = com_zyx[::-1]  # reverse array order -> sitk (x, y, z) index order
    return np.array(img.TransformContinuousIndexToPhysicalPoint(tuple(com_xyz_index)),
                    dtype=float)
