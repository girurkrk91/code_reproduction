import tifffile
import cv2 as cv
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.signal import firwin, lfilter
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import transforms as mtransforms
from scipy.cluster.hierarchy import dendrogram, leaves_list
from dataclasses import dataclass
import matplotlib as mpl
from moviepy import ImageSequenceClip
from typing import List, Tuple, Optional, Callable
from scipy.spatial.distance import pdist
from matplotlib.patches import Rectangle

cmap_name = 'black_to_green'
colors = [(0, 0, 0), (0, 1, 0)]  # Black to Green in RGB
cmap_black_to_green = LinearSegmentedColormap.from_list(cmap_name, colors)

def _pixel_order_from_linkage(Z):
    """Order pixels by dendrogram leaves for nicer blocky correlation plots."""
    return leaves_list(Z)

def _labels_to_image(label_vec, mask_2d):
    """
    Put 1D cluster labels back into a 2D image using the same mask order that
    was used to build selected_pixels = X[:, mask].
    """
    yy, xx = np.where(mask_2d)          # row/col indices in row-major order
    lab_img = np.zeros_like(mask_2d, dtype=int)
    lab_img[yy, xx] = label_vec
    return lab_img

def fir_lowpass(sig: np.ndarray, lowpass_cutoff, fs) -> np.ndarray:
    if fs is None or lowpass_cutoff is None:
        raise ValueError("apply_lowpass=True requires fs and lowpass_cutoff.")
    nyq = 0.5 * fs
    taps = firwin(5, lowpass_cutoff / nyq, window="hamming")
    return lfilter(taps, 1.0, sig)

def get_rotated_roi_pixels(
    image_shape: Tuple[int, int],
    anchor_xy: Tuple[int, int],
    size: int,
    angle_deg: float,
    *,
    anchor: str = 'bottom_left',   # 'top_left' or 'bottom_left'
    origin: str = 'upper'          
) -> List[Tuple[int, int]]:
    """
    Return a list of (py, px) pixel indices whose centers lie inside the
    rotated square defined exactly like make_roi_patch:
      - square placed at top-left edge (x0e, y0e)
      - rotated about (x0e, y0e) by theta
      - half-open interior [x0e, x0e+size) × [y0e, y0e+size)

    image_shape: (H, W)
    anchor_xy:   (x, y) in pixel-center coords, either top_left or bottom_left per `anchor`.
    """
    H, W = image_shape
    x, y = anchor_xy

    # --- Top-left edge of the unrotated square in *edge* coords ---
    if anchor == 'top_left':
        x0e = x - 0.5
        y0e = y - 0.5
    elif anchor == 'bottom_left':
        x0e = x - 0.5
        y0e = y - size + 0.5  # convert BL center to TL edge
    else:
        raise ValueError("anchor must be 'top_left' or 'bottom_left'")

    theta = np.deg2rad(angle_deg)
    if origin == 'lower':
        theta = -theta

    # Pivot is the top-left edge point (matches make_roi_patch)
    pxv, pyv = x0e, y0e

    # Unrotated corners (edge coords)
    corners = np.array([
        [x0e,         y0e        ],
        [x0e + size,  y0e        ],
        [x0e + size,  y0e + size ],
        [x0e,         y0e + size ],
    ])

    # Rotate corners about (pxv, pyv) to get an AABB to scan
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s],
                  [s,  c]])
    C_rel = corners - np.array([pxv, pyv])
    C_rot = (C_rel @ R.T) + np.array([pxv, pyv])
    x_min, y_min = C_rot.min(axis=0)
    x_max, y_max = C_rot.max(axis=0)

    # Convert to integer pixel-center ranges, padded a bit
    # Pixel centers are integers; edges are +/- 0.5 from centers.
    x_lo = max(0, int(np.floor(x_min - 1)))
    x_hi = min(W - 1, int(np.ceil(x_max + 1)))
    y_lo = max(0, int(np.floor(y_min - 1)))
    y_hi = min(H - 1, int(np.ceil(y_max + 1)))

    if x_lo > x_hi or y_lo > y_hi:
        return []

    # Grid of pixel centers in the bounding box
    xs = np.arange(x_lo, x_hi + 1, dtype=float)
    ys = np.arange(y_lo, y_hi + 1, dtype=float)
    XX, YY = np.meshgrid(xs, ys)  # shape (ny, nx)

    # Inverse-rotate grid about pivot to the unrotated frame
    # (so we can test vs the axis-aligned square)
    # Inverse rotation is -theta -> use R^T
    Xrel = XX - pxv
    Yrel = YY - pyv
    Xp =  c * Xrel + s * Yrel + pxv
    Yp = -s * Xrel + c * Yrel + pyv

    # Half-open containment test matches how the patch spans edges
    inside = (
        (Xp >= x0e) & (Xp < x0e + size) &
        (Yp >= y0e) & (Yp < y0e + size)
    )

    pys, pxs = np.nonzero(inside)  # indices into [y_lo:y_hi], [x_lo:x_hi]
    py = (y_lo + pys).astype(int)
    px = (x_lo + pxs).astype(int)

    # Clip (safety) and pack
    in_bounds = (py >= 0) & (py < H) & (px >= 0) & (px < W)
    py, px = py[in_bounds], px[in_bounds]

    return list(zip(py, px))

import matplotlib as mpl
from scipy.cluster.hierarchy import fcluster, dendrogram

def visualize_full_image_story(t=0.5, *, origin='upper', anchor='bottom_left'):
    
    composite = np.zeros((height, width), dtype=int)
    next_label_base = 1
    label_offsets = []

    for ridx, data in enumerate(roi_data):
        Z = data.linkage_matrix
        if Z is None:
            continue
        labels = fcluster(Z, t=t, criterion='distance')
        lab_img = _labels_to_image(labels, data.filtered_mask)

        # Offset cluster labels so different ROIs don’t share numeric IDs
        mask = lab_img > 0
        lab_img_off = np.zeros_like(lab_img)
        lab_img_off[mask] = lab_img[mask] + next_label_base - 1
        composite = np.maximum(composite, lab_img_off)
        label_offsets.append((ridx, next_label_base, labels.max()))
        next_label_base += int(labels.max())

    # Plot
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    base = img_smoothed.mean(axis=0)*alpha + beta

    ax[0].imshow(base, cmap=cmap_black_to_green, origin=origin)
    for i, color in plot_dict.items():
        r = roi_data[i]
        # Rebuild a correctly-rotated patch (don’t trust any stored old rect)
        patch = make_roi_patch(ax[0], r.bottom_left, r.size, r.angle,
                               anchor=anchor, origin=origin,
                               edgecolor=color, linewidth=1.5)
        ax[0].add_patch(patch)
        x, y = r.bottom_left
        ax[0].annotate(f'{i}', (x-10, y-10), color='white', fontsize=12)
    ax[0].set_title('Mean image with ROIs'); ax[0].axis('off')

    cm = mpl.cm.get_cmap('tab20', max(next_label_base, 20))  # categorical, repeats if >20
    ax[1].imshow(base, cmap=cmap_black_to_green, origin=origin)
    ax[1].imshow(composite, cmap=cm, alpha=0.45, origin=origin,
                 vmin=0, vmax=max(1, next_label_base-1))
    ax[1].set_title(f'Composite cluster map (cut t={t})'); ax[1].axis('off')
    plt.show(block=False)

    return composite, label_offsets

def visualize_roi_explainer(roi_idx, t=0.5, fs=20, *, origin='upper', anchor='bottom_left'):
    data = roi_data[roi_idx]
    Z = data.linkage_matrix
    if Z is None:
        raise ValueError(f"ROI {roi_idx} has no linkage (no valid pixels earlier).")

    labels = fcluster(Z, t=t, criterion='distance')
    order  = _pixel_order_from_linkage(Z)

    # Correlation (T×P -> P×P), reorder by dendrogram leaves for block structure
    X = data.detrend_pixels                     # (T, P)
    R = np.corrcoef(X.T)
    R_sorted = R[np.ix_(order, order)]

    # Build cluster map image for overlay
    label_img = _labels_to_image(labels, data.filtered_mask)
    nclust = int(labels.max())
    cluster_cmap = mpl.cm.get_cmap('tab10', max(nclust, 1))

    # ---- Figure layout ----
    fig = plt.figure(figsize=(13, 8))
    gs  = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.4], height_ratios=[1, 1], wspace=0.35, hspace=0.35)
    axA = fig.add_subplot(gs[0,0])   # mean image + ROI box
    axB = fig.add_subplot(gs[0,1])   # correlation heatmap
    axC = fig.add_subplot(gs[0,2])   # dendrogram
    axD = fig.add_subplot(gs[1,0])   # cluster map overlay
    axE = fig.add_subplot(gs[1,1:])  # mean traces per cluster

    # A) Mean image with ROI box
    base = img_smoothed.mean(axis=0)*alpha + beta
    axA.imshow(base, cmap=cmap_black_to_green, origin=origin)
    patch = make_roi_patch(axA, data.bottom_left, data.size, data.angle,
                           anchor=anchor, origin=origin, edgecolor='yellow', linewidth=1.5)
    axA.add_patch(patch)
    axA.set_title(f'ROI {roi_idx} on mean image')
    axA.axis('off')

    # B) Correlation heatmap (sorted)
    imB = axB.imshow(R_sorted, vmin=-1, vmax=1, cmap='coolwarm', origin='lower')
    fig.colorbar(imB, ax=axB, fraction=0.046, pad=0.04, label='Pearson r')
    axB.set_title('Pixel–pixel correlation (sorted by dendrogram)')
    axB.set_xlabel('pixels'); axB.set_ylabel('pixels')

    # C) Dendrogram + cut
    dendrogram(Z, ax=axC, no_labels=True, color_threshold=t)
    axC.axhline(t, ls='--', lw=1)
    axC.set_title('Dendrogram with cut')
    axC.set_ylabel('distance (1 − r)')

    # D) Cluster map overlay on mean image
    axD.imshow(base, cmap=cmap_black_to_green, origin=origin)
    axD.imshow(label_img, cmap=cluster_cmap, alpha=0.45, origin=origin)
    patch2 = make_roi_patch(axD, data.bottom_left, data.size, data.angle,
                            anchor=anchor, origin=origin, edgecolor='yellow', linewidth=1.5)
    axD.add_patch(patch2)
    axD.set_title('Cluster membership (overlay)')
    axD.axis('off')

    # E) Mean trace per cluster
    tt = np.arange(X.shape[0]) / fs
    for k in range(1, nclust+1):
        m = X[:, labels == k].mean(axis=1)
        axE.plot(tt, m, label=f'cluster {k}', lw=2)
    axE.set_xlim(tt[0], tt[-1])
    axE.set_xlabel('Time (s)')
    axE.set_ylabel('Intensity (AU)')
    axE.grid(True, alpha=0.3)
    axE.legend(title='Clusters', ncols=min(nclust, 4))

    fig.suptitle('Clustering explainer for one ROI', y=0.98, fontsize=13)
    plt.show(block=False)
def make_roi_patch(ax, anchor_xy, size, angle_deg, *,
                   anchor='bottom_left',  # 'top_left' or 'bottom_left'
                   origin='upper',
                   edgecolor='red', linewidth=1.5):

    x, y = anchor_xy

    if anchor == 'top_left':
        x0e = x - 0.5
        y0e = y - 0.5                 # top edge
    elif anchor == 'bottom_left':
        x0e = x - 0.5
        y0e = y - size + 0.5          # convert BL → TL edge for Rectangle
    else:
        raise ValueError("anchor must be 'top_left' or 'bottom_left'")

    cx, cy = x0e + size/2.0, y0e + size/2.0

    rect = Rectangle((x0e, y0e), size, size, fill=False,
                     edgecolor=edgecolor, linewidth=linewidth)

    theta = np.deg2rad(angle_deg)
    if origin == 'lower':
        theta = -theta

    rect.set_transform(mtransforms.Affine2D().rotate_around(x0e, y0e, theta) + ax.transData)
    return rect

@dataclass
class ROIResult:
    bottom_left: Tuple[int, int]
    size: int
    angle: float
    roi_mask: np.ndarray          # (H, W) bool
    filtered_mask: np.ndarray     # (H, W) bool (global filter & ROI)
    selected_indices_1d: np.ndarray  # indices into flattened H*W
    clusters: Optional[np.ndarray]   # cluster id per selected pixel
    dominant_cluster: Optional[int]
    linkage_matrix: Optional[np.ndarray]
    rect: Optional[Rectangle]     # matplotlib Rectangle (if requested)
    # Optional: store per-pixel matrices (can be large)
    selected_pixels: Optional[np.ndarray] = None  # (T, n_sel)
    detrend_pixels: Optional[np.ndarray] = None   # (T, n_sel)

def extract_roi_signals(
    rois: List[Tuple[Tuple[int, int], int, float]],
    img_smoothed: np.ndarray,
    img_detrend: np.ndarray,
    get_rotated_roi_pixels: Callable[[Tuple[int, int], Tuple[int, int], int, float], List[Tuple[int, int]]],
    *,
    height: Optional[int] = None,
    width: Optional[int] = None,
    anchor: str = "top_left",                # "top_left" or "bottom_left"
    std_min: float = 1e-6,
    threshold: float = 0.5,                  # distance threshold for fcluster
    linkage_method: str = "complete",
    include_rects: bool = True,
    store_pixel_arrays: bool = True,
    apply_lowpass: bool = False,
    fs: Optional[float] = None,              # sampling rate, required if apply_lowpass=True
    lowpass_cutoff: Optional[float] = None,  # Hz
    lowpass_numtaps: int = 51
):
    """
    Parameters
    ----------
    rois : list of ((x, y), size, angle)
        ROI spec. If anchor="top_left", (x,y) is top-left; if "bottom_left", (x,y) is bottom-left.
    img_smoothed, img_detrend : np.ndarray
        Time x pixels arrays shaped either (T, H*W) or (T, H, W). Detrended values feed the output signals.
    get_rotated_roi_pixels : callable
        Function ( (H,W), bottom_left, size, angle ) -> list of (py, px) pixel coordinates.
    height, width : optional
        Required if img_* are provided as (T, H*W). If img_* are (T, H, W), they are inferred.
    threshold : float
        Distance threshold for hierarchical clustering (on correlation distance).
    Returns
    -------
    roi_data : list[ROIResult]
    signals : list[np.ndarray] (each shape = (T,))
    composite_cluster_map : np.ndarray uint8, shape (H, W), 255 for dominant-cluster pixels, 0 otherwise.
    """
    # Resolve shapes and flatten to (T, H*W) internally for simple indexing.
    if img_detrend.ndim == 3:
        T, H, W = img_detrend.shape
        img_d_flat = img_detrend.reshape(T, -1)
        img_s_flat = img_smoothed.reshape(T, -1)
    elif img_detrend.ndim == 2:
        if height is None or width is None:
            raise ValueError("When img_* are (T, N), you must pass height and width.")
        T, N = img_detrend.shape
        if height * width != N:
            raise ValueError(f"height*width ({height*width}) != N ({N}).")
        H, W = height, width
        img_d_flat = img_detrend
        img_s_flat = img_smoothed
    else:
        raise ValueError("img_* must be (T, H, W) or (T, H*W).")

    # Optional FIR lowpass for the final 1D signals
    def _fir_lowpass(sig: np.ndarray) -> np.ndarray:
        if not apply_lowpass:
            return sig
        if fs is None or lowpass_cutoff is None:
            raise ValueError("apply_lowpass=True requires fs and lowpass_cutoff.")
        nyq = 0.5 * fs
        taps = firwin(lowpass_numtaps, lowpass_cutoff / nyq, window="hamming")
        return lfilter(taps, 1.0, sig)

    pos_mask_1d = (img_d_flat.mean(axis=0) > 0)
    pos_mask_2d = pos_mask_1d.reshape(H, W)

    composite_cluster_map = np.zeros((H, W), dtype=np.uint8)
    roi_data: List[ROIResult] = []
    signals: List[np.ndarray] = []

    for (x, y), size, angle in rois:
        # Convert anchor to bottom-left
        if anchor == "top_left":
            bottom_left = (int(x), int(y + size))
        elif anchor == "bottom_left":
            bottom_left = (int(x), int(y))
        else:
            raise ValueError('anchor must be "top_left" or "bottom_left".')

        # Build ROI mask
        roi_mask = np.zeros((H, W), dtype=bool)
        for py, px in get_rotated_roi_pixels((H, W), bottom_left, size, angle):
            if 0 <= py < H and 0 <= px < W:
                roi_mask[py, px] = True

        # Apply global positive-mean filter inside ROI
        filtered_mask = roi_mask & pos_mask_2d

        # Boolean mask to 1D indices for column selection
        idx1d = np.flatnonzero(filtered_mask.ravel())

        # Select columns (pixels) from the time x pixels matrices
        selected_pixels = img_s_flat[:, idx1d]
        detrend_pixels  = img_d_flat[:, idx1d]

        # Drop near-constant pixels to avoid NaNs in correlation distance
        if selected_pixels.size > 0:
            keep = (np.std(selected_pixels, axis=0) > std_min)
            selected_pixels = selected_pixels[:, keep]
            detrend_pixels  = detrend_pixels[:, keep]
            idx1d           = idx1d[keep]

        if selected_pixels.shape[1] == 0:
            # No valid pixels: return zero signal
            print('No valid pixels')
            sig = np.zeros(T, dtype=img_d_flat.dtype)
            signals.append(_fir_lowpass(sig))
            roi_data.append(ROIResult(
                bottom_left=bottom_left, size=size, angle=angle,
                roi_mask=roi_mask, filtered_mask=filtered_mask,
                selected_indices_1d=np.array([], dtype=int),
                clusters=None, dominant_cluster=None, linkage_matrix=None,
                rect=Rectangle(bottom_left, size, size, angle=angle,
                               edgecolor='red', facecolor='none', linewidth=1.5) if include_rects else None,
                selected_pixels=selected_pixels if store_pixel_arrays else None,
                detrend_pixels=detrend_pixels if store_pixel_arrays else None
            ))
            continue

        # Compute correlation distance directly (saves memory vs corrcoef -> squareform)
        if selected_pixels.shape[1] >= 2:
            dist_condensed = pdist(selected_pixels.T, metric='correlation')
            # Robustify against any lingering NaNs
            if np.isnan(dist_condensed).any():
                dist_condensed = np.nan_to_num(dist_condensed, nan=0.0)
            Z = linkage(dist_condensed, method=linkage_method)
            clusters = fcluster(Z, t=threshold, criterion='distance')
        else:
            # Only one pixel; treat it as a single cluster
            Z = None
            clusters = np.ones((selected_pixels.shape[1],), dtype=int)

        # Pick dominant cluster and make per-ROI cluster map (dominant=255, others=0)
        unique, counts = np.unique(clusters, return_counts=True)
        dominant_cluster = unique[np.argmax(counts)]

        roi_cluster_map = np.zeros((H, W), dtype=np.uint8)
        # Fill map only for the selected pixels inside filtered_mask
        dom_sel = (clusters == dominant_cluster)
        if dom_sel.any():
            roi_cluster_map.ravel()[idx1d[dom_sel]] = 255

        # Composite map keeps the max (so overlaps stay "on")
        composite_cluster_map = np.maximum(composite_cluster_map, roi_cluster_map)

        # Average the detrended pixels in the dominant cluster to form the signal
        if dom_sel.any():
            sig = detrend_pixels[:, dom_sel].mean(axis=1)
        else:
            sig = np.zeros(T, dtype=img_d_flat.dtype)

        signals.append(_fir_lowpass(sig))

        roi_data.append(ROIResult(
            bottom_left=bottom_left, size=size, angle=angle,
            roi_mask=roi_mask, filtered_mask=filtered_mask,
            selected_indices_1d=idx1d,
            clusters=clusters, dominant_cluster=dominant_cluster,
            linkage_matrix=Z,
            rect=Rectangle(bottom_left, size, size, angle=angle,
                           edgecolor='red', facecolor='none', linewidth=1.5) if include_rects else None,
            selected_pixels=selected_pixels if store_pixel_arrays else None,
            detrend_pixels=detrend_pixels if store_pixel_arrays else None
        ))

    return roi_data, signals, composite_cluster_map


# ---------------------------
# Load image stack and smooth it
# ---------------------------
img = tifffile.imread('data/capture_20x_4_MMStack_Default.ome.tif')
frames, height, width = img.shape
kernel = np.ones((3, 3), np.float32) / 9
img_smoothed = np.array([cv.filter2D(frame, -1, kernel) for frame in img])

# Apply 85th percentile thresholding
img_detrend = img_smoothed.copy()

img_prctl1 = np.percentile(img_detrend, 95, axis=0)
img_prctl2 = np.percentile(img_detrend, 5, axis=0)
img_prctl_diff = img_prctl1 - img_prctl2
img_detrend[:, img_prctl_diff < 80] = 0
img_detrend = img_detrend - img_detrend.mean(axis=0)
img_detrend = img_detrend - img_detrend.min(axis=0)

# ---------------------------
# Define the ROIs.
# For each ROI, the format is: [(x, y), size, angle]
# NOTE: The provided coordinate is assumed to be the TOP-LEFT corner.
# Since our get_rotated_roi_pixels expects a bottom-left anchor, we convert:
#   bottom_left = (x, y - size)
# ---------------------------

rois = [
    [(65, 170), 100, 5],
    [(185, 838), 100, -20],
    [(636, 935), 100, 35],
    [(-20, 520), 100, 5],
    [(480, 999), 60, -10],
    [(554, 248), 60, -10],
    [(630, 284), 60, -25],
    [(650, 440), 60, -40],
    [(683, 120), 60, 0],
]


rois = [
    [(65, 170), 100, 5],
    [(185, 838), 100, -20],
    [(636, 935), 100, 35],
    [(-20, 520), 100, 5],
    [(480, 999), 60, -10],
    [(554, 248), 60, -10],
    [(630, 284), 60, -25],
    [(683, 120), 60, 0],
]

# ---------------------------
# Precompute ROI data for each ROI.
# For each ROI, we store:
#   - The adjusted bottom-left coordinate (conversion from top-left).
#   - The ROI mask (boolean array for pixels in the ROI).
#   - The selected pixels time series (from smoothed images).
#   - The linkage matrix computed from the pixel correlation.
# ---------------------------


alpha = 0.5
beta = 300

roi_data, signals, composite_map = extract_roi_signals(
    rois=rois,
    img_smoothed=img_smoothed,   # (T, H, W) or (T, H*W)
    img_detrend=img_detrend,     # (T, H, W) or (T, H*W)
    get_rotated_roi_pixels=get_rotated_roi_pixels,
    height=height, width=width,  # only if img_* are (T, H*W)
    threshold=0.5,
    linkage_method="complete",
    anchor="top_left",            
    apply_lowpass=False           
)

plot_dict = {0: 'magenta', 1: 'blue', 2: 'red', 3: 'green', 4: 'yellow', 5: 'orange', 6: 'cyan', 7: 'gray'}


visualize_full_image_story()

def get_transformed_corner(anchor_xy, angle_deg, offset=(0,0), origin='upper'):
    x, y = anchor_xy
    theta = np.deg2rad(angle_deg)
    if origin == 'lower':
        theta = -theta

    # Create the transform
    tr = mtransforms.Affine2D().rotate_around(x, y, theta)
    # Return the new global coordinate of the corner plus an optional offset
    return tr.transform((x + offset[0], y + offset[1]))

fig, ax = plt.subplots()
f = ax.imshow(img_smoothed.mean(axis=0)*alpha + beta, cmap=cmap_black_to_green)

for i, color in plot_dict.items():
    r = roi_data[i]
    # Draw patch
    patch = make_roi_patch(ax, r.bottom_left, r.size, r.angle, anchor='bottom_left', origin='upper', edgecolor=color, linewidth=1.5)
    ax.add_patch(patch)

    # Get the visually correct corner for the text
    #text_coords = get_transformed_corner(r.bottom_left, r.angle, offset=(-20, -20))
    #ax.annotate(f'{i}', text_coords, color='white', fontsize=12, fontweight='bold')

f.set_clim(0, 5000)

plt.show(block=False)

fig, axs = plt.subplots(4,2)
j = 0
for i, color in plot_dict.items():
    ax = axs[int(j/2)][j%2]
    filtered_fir = fir_lowpass(signals[i], lowpass_cutoff=6, fs=20)
    ax.plot(np.arange(256) * 0.05, filtered_fir, color=color, linewidth=3)
    #ax.grid(True, color='lightgray', linewidth=0.5, linestyle='--')
    ax.grid()
    if int(j/2) == 3:
        ax.set_xlabel('Time (seconds)', fontsize=12)
    if int(j%2)==0:
        ax.set_ylabel('Intensity (AU)')
    ax.set_xlim([0.1, 12.8])
    ax.set_yticklabels([])
    ax.tick_params(axis='both', labelsize=12)
    j = j + 1


plt.show(block=False)

fig, axs = plt.subplots(4,2)
j = 0
for i, color in plot_dict.items():
    ax = axs[int(j/2)][j%2]
    filtered_fir = fir_lowpass(signals[i], lowpass_cutoff=6, fs=20)
    ax.plot(np.arange(256) * 0.05, filtered_fir, color=color, linewidth=2)
    #ax.grid(True, color='lightgray', linewidth=0.5, linestyle='--')
    ax.grid()
    ax.set_xlim([0.1, 12.8])
    ax.set_yticklabels([])
    ax.tick_params(axis='both', labelsize=12)
    j = j + 1

    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='both', bottom=False, top=False, left=False, right=False, labelbottom=False, labelleft=False)

plt.show(block=False)
