import numpy as np
from scipy.ndimage import map_coordinates
from skimage import exposure


def fast_smooth_adaptive_match(src_img, ref_img, grid_size=(3, 3), num_bins=1024):
    """
    Scipy-optimized adaptive histogram matching: local histogram matching of `src_img` to `ref_img`
    on a grid of tiles, interpolated smoothly between the tile centres. The defaults (3x3 tiles,
    1024 bins) are the settings used for the histogram matching of the real X-rays in the article:
    "Instead of one global adjustment, our HM breaks the image into a (3×3) grid to handle varying
    intensity conditions and smoothly interpolates the mapping functions of the 4 surrounding tiles."
    (Radonic et al. 2026, Phys Imaging Radiat Oncol, doi:10.1016/j.phro.2026.101151)
    
    Args:
        src_img: Source image (any range).
        ref_img: Reference image (any range).
        grid_size: Number of local tiles (rows, cols).
        num_bins: Intensity resolution for the local LUTs.
    """
    h, w = src_img.shape
    rows, cols = grid_size
    
    # 1. Normalize source to [0, num_bins-1] for grid indexing
    src_min, src_max = src_img.min(), src_img.max()
    # We create a normalized version just to serve as the 'Z' index in our 3D grid
    src_norm = (num_bins - 1) * (src_img - src_min) / (src_max - src_min + 1e-8)
    
    # 2. Build the 3D Control Grid (Transformation Volume)
    # Shape: (Rows, Cols, Intensity_Levels)
    control_grid = np.zeros((rows, cols, num_bins), dtype=np.float32)
    
    # Calculate local LUTs at each grid point
    rh, rw = h // rows, w // cols
    for i in range(rows):
        for j in range(cols):
            # Define tile boundaries
            s_tile = src_img[i*rh:(i+1)*rh, j*rw:(j+1)*rw]
            r_tile = ref_img[i*rh:(i+1)*rh, j*rw:(j+1)*rw]
            
            # Get local CDFs
            cdf_s, bins_s = exposure.cumulative_distribution(s_tile, nbins=num_bins)
            cdf_r, bins_r = exposure.cumulative_distribution(r_tile, nbins=num_bins)
            
            # Create a LUT for this tile mapped to the global num_bins resolution
            # This maps: Normalized_Intensity -> Local_CDF -> Ref_Intensity
            global_bins = np.linspace(src_min, src_max, num_bins)
            local_cdf_vals = np.interp(global_bins, bins_s, cdf_s)
            control_grid[i, j, :] = np.interp(local_cdf_vals, cdf_r, bins_r)

    # 3. Fast 3D Interpolation
    # We need to map every pixel (y, x, intensity) to its value in the control_grid
    # Generate the coordinates for mapping
    # y-coords scaled to [0, rows-1], x-coords to [0, cols-1], z-coords are normalized intensity
    y_idx = np.linspace(0, rows - 1, h)
    x_idx = np.linspace(0, cols - 1, w)
    yy, xx = np.meshgrid(y_idx, x_idx, indexing='ij')
    
    # The 3D coordinates we want to sample from the control_grid
    coords = np.array([yy, xx, src_norm]).reshape(3, -1)
    
    # map_coordinates does the bilinear (spatial) and linear (intensity) 
    # interpolation simultaneously in one pass.
    matched_flat = map_coordinates(control_grid, coords, order=1, mode='nearest')
    

    return matched_flat.reshape(h, w)
