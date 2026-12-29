"""Sensor recordings to 78 AAL region time courses, with the recipe of Seedat et al. (2020).

Nothing here depends on where a recording comes from: scripts/meg/hcp_meg.py reads the HCP's files
and calls this. Lengths are in metres; region numbers are 1-78 in the "nottingham" order.

The recipe (NeuroImage 209:116537, section 2.2), which made the recordings in meg_data/raw_data:
  - 4 mm voxels in each of the 78 cortical AAL regions;
  - forward model: a current dipole in a local sphere per sensor coil (Sarvas 1987; Huang et al. 1999);
  - scalar LCMV beamformer, 1-150 Hz covariance of the whole recording, plus 5% of its largest
    eigenvalue on the diagonal; each dipole in the tangential direction with the highest SNR;
  - region = sum of its voxels, weighted by a Gaussian (17 mm FWHM) of the distance to its centre;
  - 1-48 Hz, then symmetric orthogonalisation (Colclough et al. 2015).
The paper does not say how voxels are scaled or how their signs are matched before the sum. Here every
voxel has unit noise gain, and is flipped if it correlates negatively with the voxel nearest the centre.
"""

import os

import numpy as np
from scipy.signal import butter, sosfiltfilt

N_REGIONS = 78
GAUSSIAN_FWHM_M = 0.017
SPHERE_PATCH_M = 0.085       # a coil's sphere is fitted to the head surface within this distance of the coil
MAX_SPHERE_RADIUS_M = 0.20   # flatter patches than this use the sphere of the whole head
GRID_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aal78_on_mni_4mm_grid.txt.gz")


def aal_voxels():
    """Voxels of the 78 regions in FieldTrip's 4 mm MNI grid (standard_sourcemodel3d4mm, 38 x 48 x 41
    points, x fastest), as (index into the grid from 0, region 1-78). Labels: the AAL atlas (ROI_MNI_V4)."""
    index, region = np.loadtxt(GRID_FILE, dtype=int, unpack=True)
    return index - 1, region


# ----------------------------------------------------------------------------
# Forward model
# ----------------------------------------------------------------------------

def fit_sphere(points):
    """Centre and radius of the sphere closest to the points (linear least squares)."""
    middle = points.mean(axis=0)
    shifted = points - middle
    solution = np.linalg.lstsq(np.c_[2 * shifted, np.ones(len(points))], (shifted ** 2).sum(axis=1), rcond=None)[0]
    return solution[:3] + middle, np.sqrt(solution[3] + solution[:3] @ solution[:3])


def local_sphere_centres(coil_positions, head_surface):
    """For each coil, the centre of the sphere that fits the head surface near it."""
    whole_head, _ = fit_sphere(head_surface)
    centres = np.tile(whole_head, (len(coil_positions), 1))
    for k, coil in enumerate(coil_positions):
        near = head_surface[np.linalg.norm(head_surface - coil, axis=1) < SPHERE_PATCH_M]
        if len(near) >= 10:
            centre, radius = fit_sphere(near)
            if radius <= MAX_SPHERE_RADIUS_M and np.linalg.norm(coil - centre) > radius:
                centres[k] = centre
    return centres


def dipole_fields(dipole_positions, coil_positions, coil_directions, sphere_centres):
    """Field along each coil's direction of unit dipoles along x, y and z (Sarvas 1987, eq. 25).
    Returns dipoles x coils x 3, in tesla per ampere-metre."""
    r = (coil_positions - sphere_centres)[None]                          # 1 x coils x 3
    r0 = dipole_positions[:, None] - sphere_centres[None]                # dipoles x coils x 3
    a = r - r0
    a_len = np.linalg.norm(a, axis=2)
    r_len = np.linalg.norm(r, axis=2)
    a_dot_r = (a * r).sum(axis=2)
    f = a_len * (r_len * a_len + r_len ** 2 - (r0 * r).sum(axis=2))
    grad_f = ((a_len ** 2 / r_len + a_dot_r / a_len + 2 * a_len + 2 * r_len)[..., None] * r
              - (a_len + 2 * r_len + a_dot_r / a_len)[..., None] * r0)
    n = coil_directions[None]
    # B = (F q x r0 - (q x r0 . r) grad F) / F^2, and (q x r0) . v = q . (r0 x v)
    along_coil = f[..., None] * np.cross(r0, np.broadcast_to(n, r0.shape))
    volume = np.cross(r0, np.broadcast_to(r, r0.shape)) * (grad_f * n).sum(axis=2)[..., None]
    return 1e-7 * (along_coil - volume) / f[..., None] ** 2


def lead_fields(voxels, sensors, head_surface):
    """Voxels x sensors x 3. `sensors` has coil_positions, coil_directions and coil_weights
    (sensors x coils: how the coils add up to a sensor, corrections made to the data included)."""
    used = np.any(sensors["coil_weights"] != 0, axis=0)
    positions, directions = sensors["coil_positions"][used], sensors["coil_directions"][used]
    centres = local_sphere_centres(positions, head_surface)
    weights = sensors["coil_weights"][:, used]
    parts = [np.einsum("vcx,sc->vsx", dipole_fields(some, positions, directions, centres), weights, optimize=True)
             for some in np.array_split(voxels, max(1, len(voxels) // 500))]
    return np.concatenate(parts)


# ----------------------------------------------------------------------------
# Beamformer
# ----------------------------------------------------------------------------

def band_pass(data, fs, low, high, order=3):
    """Butterworth filter run forwards and backwards along the last axis, as for the model's output."""
    return sosfiltfilt(butter(order, (low, high), btype="bandpass", fs=fs, output="sos"), data, axis=-1)


def covariance(trials, fs, band=(1, 150), edge_s=0.1):
    """Mean covariance of trials x sensors x time in a band, without the filter's ends."""
    edge = int(round(edge_s * fs))
    total = np.zeros((trials.shape[1],) * 2)
    for trial in trials:
        inner = band_pass(trial, fs, *band)[:, edge:-edge]
        total += np.cov(inner)
    return total / len(trials)


def voxel_weights(leads, cov, regularisation=0.05):
    """Scalar LCMV weights (voxels x sensors) with unit noise gain, each dipole along the tangential
    direction with the highest SNR."""
    inverse = np.linalg.inv(cov + regularisation * np.linalg.eigvalsh(cov)[-1] * np.eye(len(cov)))
    # the two directions the sensors can see: a dipole towards the centre of the head makes no field
    _, _, directions = np.linalg.svd(leads, full_matrices=False)
    tangential = np.einsum("vsx,vdx->vsd", leads, directions[:, :2])
    filtered = np.einsum("st,vtd->vsd", inverse, tangential, optimize=True)
    signal = np.einsum("vsd,vse->vde", tangential, filtered)             # L' C^-1 L
    noise = np.einsum("vsd,vse->vde", filtered, filtered)                # L' C^-2 L
    # maximise (o' signal o) / (o' noise o)
    values, vectors = np.linalg.eig(np.linalg.solve(noise, signal))
    best = np.take_along_axis(vectors.real, values.real.argmax(axis=1)[:, None, None], axis=2)[..., 0]
    weights = np.einsum("vsd,vd->vs", filtered, best)
    return weights / np.linalg.norm(weights, axis=1, keepdims=True)


def region_weights(weights, voxels, regions, cov):
    """78 x sensors: the voxels of each region summed with a Gaussian of the distance to its centre."""
    sigma = GAUSSIAN_FWHM_M / np.sqrt(8 * np.log(2))
    result = np.zeros((N_REGIONS, weights.shape[1]))
    for region in range(N_REGIONS):
        mine = np.flatnonzero(regions == region + 1)
        distance = np.linalg.norm(voxels[mine] - voxels[mine].mean(axis=0), axis=1)
        middle = weights[mine[distance.argmin()]]
        signs = np.where(weights[mine] @ cov @ middle < 0, -1.0, 1.0)
        result[region] = (signs * np.exp(-0.5 * (distance / sigma) ** 2)) @ weights[mine]
    return result


def beamform_to_regions(cov, sensors, head_surface, voxels, regions, regularisation=0.05):
    """The 78 x sensors matrix that turns sensor data into region time courses."""
    leads = lead_fields(voxels, sensors, head_surface)
    scale = np.sqrt(np.trace(cov) / len(cov))                            # tesla squared is too small a number
    weights = voxel_weights(leads / np.abs(leads).max(), cov / scale ** 2, regularisation)
    return region_weights(weights, voxels, regions, cov / scale ** 2) / scale


def symmetric_orthogonalise(signals, max_iterations=100, tolerance=1e-8):
    """The orthogonal signals closest to `signals` (regions x time), as symmetric_orthogonalise in
    src/network/functional_connectivity.jl."""
    basis, mixing = np.linalg.qr(signals.T)              # the long time axis is only used here
    size = np.linalg.svd(mixing, compute_uv=False)
    if size[-1] <= 1e-9 * size[0]:
        raise ValueError("the region signals are not independent (too few sensors left?)")
    scales = np.ones(len(signals))
    previous = np.inf
    for _ in range(max_iterations):
        left, _, right = np.linalg.svd(mixing * scales)
        orthonormal = left @ right
        scales = (mixing * orthonormal).sum(axis=0)
        misfit = ((mixing - orthonormal * scales) ** 2).sum()
        if abs(previous - misfit) <= tolerance * misfit:
            break
        previous = misfit
    return (basis @ (orthonormal * scales)).T
