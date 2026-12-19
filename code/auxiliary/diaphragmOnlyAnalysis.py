"""Diaphragm-only mask of a liver mask in an X-ray image, and the projected SI direction of an imager."""
import numpy as np
from skimage import measure
import cv2


def closeLines(mask, kernel_size=7):
    """
    Connects nearby foreground pixels (gaps and lines) using the morphological closing operation.

    Args:
        mask (np.ndarray): The 2D binary mask.
        kernel_size (int): The size (side length) of the square kernel. Gaps smaller than this are closed.

    Returns:
        np.ndarray: The closed mask (uint8).
    """

    # Ensure the mask is in the correct format (e.g., 8-bit single channel)
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    # 1. Define the kernel (structuring element)
    # The size determines the scale of the gaps to be closed.
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    
    # 2. Perform Morphological Closing
    # This is equivalent to cv2.dilate() followed by cv2.erode()
    cleaned_mask = cv2.morphologyEx(
        mask, 
        cv2.MORPH_CLOSE,  # The operation type: Closing
        kernel           # The kernel that defines the maximum size of the gaps to close
    )
    
    return cleaned_mask

def get_diaphragm_only_mask_robust(label_mask, si_vector, num_bins=200):
    """
    Given a label image, returns a binary mask where the diaphragm region is marked as 1 and all other regions as 0.

    Parameters:
    label_mask (numpy.ndarray): The input label image (2D), the liver is 1.
    si_vector (numpy.ndarray): Projected SI direction of the imager, shape (2,).

    Returns:
    numpy.ndarray: A binary mask of the same shape as the input label, with 1s in the diaphragm region and 0s elsewhere.
    """
    try:
        diaphragm_label = (label_mask==1).astype(np.float32)

        v_motion = si_vector

        diaphragm_line_points, diaphragm_line_points2 = find_diaphragm_envelope_robust(diaphragm_label, v_motion, num_bins=num_bins)

        mask1 =getRobustMaskFromLinePoints(diaphragm_line_points, diaphragm_label)
        mask2 = getRobustMaskFromLinePoints(diaphragm_line_points2, diaphragm_label)

        #now lets get a mask which is true only where both masks agree
        diaphragm_mask = np.logical_and(mask1, mask2).astype(np.uint8)

        #morphological close to connect lines
        diaphragm_mask = closeLines(diaphragm_mask, kernel_size=7)

    except ValueError as e:
        #confirm its the specific error we are looking for
        if str(e) == "need at least one array to concatenate":
            #no diaphragm points found
            return np.zeros_like(label_mask, dtype=np.uint8)
        else:
            raise e

    return diaphragm_mask


def get_diaphragm_only_mask(label_mask, si_vector):
    """The robust diaphragm mask, dilated with a 5x5 kernel (uint8)."""
    diaphragm_mask = get_diaphragm_only_mask_robust(label_mask, si_vector, num_bins=200)
    return cv2.dilate(diaphragm_mask.copy(), np.ones((5,5),np.uint8), iterations = 1)


def compute_projected_SI_vector(P, orientation_sign=1):
    """Projected SI direction in the image of the imager with 3x4 projection matrix P."""
    #now lets define SI vector in world coordinates
    SI_1=np.array([0, 0, 0, 0])  #SI direction in world coordinates
    SI_2=np.array([0, 1, 0, 0])  #SI direction in world coordinates

    #project SI vector to image coordinates
    img_SI_1= P @ SI_1
    img_SI_2= P @ SI_2

    img_SI_vector = img_SI_1 - img_SI_2

    #normalize the vector
    img_SI_vector = [img_SI_vector[1], img_SI_vector[0]]

    #normalize
    img_SI_vector = img_SI_vector / np.linalg.norm(img_SI_vector)

    #apply orientation sign
    img_SI_vector = img_SI_vector * orientation_sign

    return img_SI_vector

def getRobustMaskFromLinePoints(diaphragm_line_points, diaphragm_label):
    """Line mask through the diaphragm line points, without the 4 px at the image border."""
    #create a binary mask from the diaphragm line points
    diaphragm_line_points_transformed = np.stack((diaphragm_line_points[:,1], diaphragm_line_points[:,0]), axis=1)
    diaphragm_mask = create_line_mask_from_boundary(diaphragm_line_points_transformed, diaphragm_label.shape)

    #put all 255 to 1
    diaphragm_mask[diaphragm_mask == 255] = 1

    #remove points that are located at all of the image boundary
    height, width = diaphragm_mask.shape

    pad_thick=4
    pad_value=0
    diaphragm_mask[0:pad_thick, :] = pad_value
    diaphragm_mask[height-pad_thick:height, :] = pad_value
    diaphragm_mask[:, 0:pad_thick] = pad_value
    diaphragm_mask[:, width-pad_thick:width] = pad_value

    return diaphragm_mask

def find_diaphragm_envelope_robust(diaphragm_label, v_motion, num_bins=200):

    #for the diaphragm label get coordinates of all non zero points
    diaphragm_points = np.column_stack(np.nonzero(diaphragm_label))

    #np.vstack raises "need at least one array to concatenate" for an empty label, which the caller turns into an empty mask
    np.vstack(measure.find_contours(diaphragm_label, 0.5))

    diaphragm_line_points = find_diaphragm_envelope(diaphragm_points, v_motion, num_bins=num_bins)
    diaphragm_line_points2 = find_diaphragm_envelope(diaphragm_points, v_motion, num_bins=num_bins)

    return diaphragm_line_points, diaphragm_line_points2

def find_diaphragm_envelope(contour_points, v_motion, num_bins=100):
    """
    Filters a 2D contour to find the "extreme envelope" along a given vector.

    This is ideal for finding the liver-diaphragm border, where v_motion
    is the superior-inferior breathing direction.

    Args:
        contour_points (np.ndarray): Shape (N, 2), all (x, y) points of the contour.
        v_motion (np.ndarray): Shape (2,), the direction vector (e.g., from PCA).
        num_bins (int): The resolution for "scanning" the contour. More bins
                          is more precise but may be sensitive to noise.

    Returns:
        np.ndarray: Shape (M, 2), the filtered 'diaphragm line' points (M <= num_bins).
    """
    
    # 1. Normalize the motion vector to create a new "Y-axis" (Y-prime)
    v_motion_norm = v_motion / np.linalg.norm(v_motion)
    
    # 2. Create a perpendicular "X-axis" (X-prime)
    #    This is the "sideways" vector.
    v_perp = np.array([-v_motion_norm[1], v_motion_norm[0]])
    
    # 3. Create a change-of-basis matrix (from new axes to old axes)
    #    The rows are the new basis vectors.
    change_of_basis = np.array([v_perp, v_motion_norm])

    # 4. Transform all contour points into the new (X', Y') coordinate system.
    #    (p_new = p_old @ R.T)
    transformed_points = contour_points @ change_of_basis.T
    
    # 5. Find the "highest" point (max Y') for each "sideways" (X') position.
    
    # Get the X' and Y' coordinates
    x_prime = transformed_points[:, 0]
    y_prime = transformed_points[:, 1]
    
    # Create bins along the "sideways" X-prime axis
    bins = np.linspace(np.min(x_prime), np.max(x_prime), num_bins)
    binned_indices = np.digitize(x_prime, bins)
    
    envelope_points_transformed = []

    for i in range(1, num_bins + 1):
        # Find all points that fall into this "sideways" bin
        points_in_bin_mask = (binned_indices == i)
        
        if np.any(points_in_bin_mask):
            # Get their Y' (motion axis) values
            y_prime_in_bin = y_prime[points_in_bin_mask]
            
            # Find the index of the most extreme point in this bin
            max_y_prime_idx_in_bin = np.argmax(y_prime_in_bin)
            
            # Get the original index of that point
            original_indices = np.where(points_in_bin_mask)[0]
            extreme_point_original_idx = original_indices[max_y_prime_idx_in_bin]
            
            # Add its (X', Y') coordinates to our list
            envelope_points_transformed.append(transformed_points[extreme_point_original_idx])

    if not envelope_points_transformed:
        return np.array([])
        
    envelope_points_transformed = np.array(envelope_points_transformed)

    #compute the x' 10 percentile and x' 90 percentile
    x_10_percentile = np.percentile(transformed_points[:,0], 10)
    x_90_percentile = np.percentile(transformed_points[:,0], 90)

    #filter out points that are not within x' 10 and x' 90 percentile
    envelope_points_transformed = envelope_points_transformed[
        (envelope_points_transformed[:,0] >= x_10_percentile) &
        (envelope_points_transformed[:,0] <= x_90_percentile)
    ]


    
    # 6. Transform the filtered (X', Y') points back to the original (x, y) space
    #    (p_old = p_new @ R)
    diaphragm_line_points = envelope_points_transformed @ change_of_basis
    
    return diaphragm_line_points


def create_line_mask_from_boundary(points, image_shape):
    
    """
    Converts a list of 2D coordinates representing a boundary (contour)
    into a continuous, 1-pixel thick line mask. This is suitable for 
    boundary-only metrics like Hausdorff distance.

    Args:
        points (np.ndarray): The (N, 2) array of coordinates 
                             (e.g., your diaphragm_line_points).
        image_shape (tuple): The (height, width) of the final image mask.

    Returns:
        np.ndarray: A 2D binary line mask (dtype=np.uint8) of the given shape.
    """
    
    # 1. Initialize a blank image (all zeros)
    mask = np.zeros(image_shape, dtype=np.uint8)

    # 2. Draw a line segment between consecutive points that are close enough
    max_distance_threshold=20

    num_points = points.shape[0]
    for i in range(num_points - 1):
        
        P1_coords = points[i]
        P2_coords = points[i+1]
        
        # Calculate the Euclidean distance between the two points
        distance = np.linalg.norm(P2_coords - P1_coords)
        
        if distance <= max_distance_threshold:
            
            # Distance is acceptable, draw the segment
            P1 = (int(P1_coords[0]), int(P1_coords[1]))
            P2 = (int(P2_coords[0]), int(P2_coords[1]))
            
            # Draw the 1-pixel line segment (Bresenham's algorithm ensures continuity)
            cv2.line(
                img=mask, 
                pt1=P1, 
                pt2=P2, 
                color=255, 
                thickness=1
            )

    integer_points = np.round(points).astype(np.int32)

    for point in integer_points:
        center_x, center_y = point[0], point[1]
        
        # Draw a small filled circle (radius=1) at each vertex location.
        # This guarantees the point is included in the mask.
        cv2.circle(
            img=mask, 
            center=(center_x, center_y), 
            radius=2, 
            color=1, 
            thickness=1 # -1 fills the circle
        )

    return mask

