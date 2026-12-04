"""Read-only candidate board from four photographed pendant poses.
Never writes production calibration or sends robot commands.
"""
import numpy as np
import cv2
from vision.fixed_camera import CORNERS, CELLS, rc, grid_pixels

# Short edges (8 intervals), long edges (9 intervals), in measured cyclic order.
MAPPINGS = {
    'P1': ('P1','P4','P2','P3'),
    'P2': ('P2','P3','P1','P4'),
    'P3': ('P3','P2','P4','P1'),
    'P4': ('P4','P1','P3','P2'),
}


GEOMETRY_VERSION = 'rectangle_3d_v1'


def fit_rectangle(points):
    """Least-squares 3D rectangle, ordered A0,A8,J0,J8; independent side lengths."""
    p = np.asarray(points, float)
    if p.shape != (4, 3) or not np.isfinite(p).all():
        raise ValueError('Invalid corner XYZ')
    u = (p[1] + p[3] - p[0] - p[2]) / 4
    v = (p[2] + p[3] - p[0] - p[1]) / 4
    lu = np.linalg.norm(u)
    if lu < 1e-6: raise ValueError('Degenerate rectangle')
    e = u / lu
    v1 = v @ e
    b = v - v1 * e
    v2 = np.linalg.norm(b)
    if v2 < 1e-6: raise ValueError('Degenerate rectangle')
    f = b / v2
    # Maximize squared projected half-edge lengths over orthogonal axes.
    _, eig = np.linalg.eigh([[lu**2 + v2**2, -v1*v2], [-v1*v2, v1**2]])
    c, s = eig[:, -1]
    if c < 0: c, s = -c, -s
    E, F = c*e+s*f, -s*e+c*f
    U, V = (u@E)*E, (v@F)*F
    if min(np.linalg.norm(U), np.linalg.norm(V)) < 1e-6:
        raise ValueError('Degenerate fitted rectangle')
    center = p.mean(axis=0)
    return center + np.array([-U-V, U-V, -U+V, U+V])


def candidate_table(dataset, a0, z_mode='plane'):
    if a0 not in MAPPINGS: raise ValueError('Select the physical P1/P2/P3/P4 corresponding to camera A0')
    if z_mode not in ('plane','fixed6'): raise ValueError('Invalid preview Z mode')
    mapping = dict(zip(CORNERS,MAPPINGS[a0]))
    p = np.asarray([dataset['poses'][mapping[c]] for c in CORNERS],float)
    if p.shape != (4,6) or not np.isfinite(p).all(): raise ValueError('Invalid measured data')
    corrected = fit_rectangle(p[:,:3])
    fit = np.array([corrected[0],(corrected[1]-corrected[0])/8,(corrected[2]-corrected[0])/9])
    err = np.linalg.norm(corrected-p[:,:3],axis=1)
    # Rotation vectors are not Euler angles. Compare physical rotation matrices,
    # do not average opposite +/- pi representations.
    reference = np.asarray(dataset['poses']['P1'][3:],float)
    R = cv2.Rodrigues(reference)[0]
    rot_errors = [float(np.rad2deg(np.linalg.norm(cv2.Rodrigues(R.T@cv2.Rodrigues(q[3:])[0])[0]))) for q in p]
    rows=[]
    for c in CELLS:
        r,k=rc(c); xyz=np.array([1,k,r])@fit
        if z_mode=='fixed6': xyz[2]=6.
        rows.append({'cell':c,'reference_xyz_mm':xyz.tolist(),'reference_tcp_pose_m_rad':[*list(xyz/1000),*reference.tolist()]})
    return {'mode':'PREVIEW_ONLY','motion_authorized':False,'coordinate_validation_pass':False,
            'mapping':mapping,'z_mode':z_mode,'measured_poses_mm_rad':dataset['poses'],
            'geometry_version':GEOMETRY_VERSION,
            'corrected_corners_xyz_mm':dict(zip(CORNERS,corrected.tolist())),
            'corrected_physical_xyz_mm':dict(zip(MAPPINGS[a0],corrected.tolist())),
            'corner_correction_mm':dict(zip(CORNERS,err.tolist())),
            'grid_to_base_mm':{'origin':fit[0].tolist(),'col_step':fit[1].tolist(),'row_step':fit[2].tolist()},
            'fit_rms_mm':float(np.sqrt(np.mean(err**2))), 'fit_max_mm':float(max(err)),
            'step_col_mm':float(np.linalg.norm(fit[1])), 'step_row_mm':float(np.linalg.norm(fit[2])),
            'measured_z_range_mm':[float(p[:,2].min()),float(p[:,2].max())],
            'rotation_difference_max_deg':max(rot_errors),
            'orientation_reference_rad':reference.tolist(),
            'note':'Photo-derived TCP reference only; not a pick/place pose. No independent validation. Fixed 6 mm is display-only.', 'cells':rows}


def attach_pixels(candidate, matrix):
    for row,uv in zip(candidate['cells'],grid_pixels(matrix)):
        row['pixel_uv']=uv.tolist()
    return candidate
