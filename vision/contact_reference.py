"""Operator-taught tip-contact TCP datum; not a collision surface or motion permission."""
import numpy as np


def fit_contact_reference(dataset):
    points = np.asarray([dataset['poses'][k][:3] for k in ('P1','P2','P3','P4')], dtype=float)
    if points.shape != (4,3) or not np.isfinite(points).all():
        raise ValueError('Invalid P1-P4 contact observations')
    xy = points[:,:2].mean(axis=0)
    a = np.column_stack((points[:,:2]-xy, np.ones(4)))
    coeff, _, rank, _ = np.linalg.lstsq(a, points[:,2], rcond=None)
    if rank != 3:
        raise ValueError('P1-P4 contact observations do not span a plane')
    return {'source':'P1-P4 operator-taught finger-tip contact TCP observations',
            'points_xyz_mm':points.tolist(), 'origin_xy_mm':xy.tolist(),
            'coefficients':coeff.tolist(), 'mean_z_mm':float(points[:,2].mean()),
            'range_z_mm':[float(points[:,2].min()),float(points[:,2].max())],
            'reference_z_mm':float(points[:,2].min()),
            'reference_policy':'minimum of measured P1-P4 TCP contact observations; datum only',
            'reference_corner':('P1','P2','P3','P4')[int(np.argmin(points[:,2]))],
            'corner_delta_z_mm':{k:float(p[2]-points[:,2].min()) for k,p in zip(('P1','P2','P3','P4'),points)},
            'fit_rms_mm':float(np.sqrt(np.mean((a@coeff-points[:,2])**2))),
            'physical_surface_validated':False,'motion_authorized':False}


def contact_z_mm(reference, xy_mm):
    xy=np.asarray(xy_mm,dtype=float); origin=np.asarray(reference['origin_xy_mm'],dtype=float)
    coeff=np.asarray(reference['coefficients'],dtype=float)
    if xy.shape!=(2,) or origin.shape!=(2,) or coeff.shape!=(3,) or not np.isfinite(np.r_[xy,origin,coeff]).all():
        raise ValueError('Invalid contact reference')
    return float((xy-origin)@coeff[:2]+coeff[2])
