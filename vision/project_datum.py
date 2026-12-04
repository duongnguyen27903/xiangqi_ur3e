"""Single project datum for reporting. Never a motion target or collision limit."""
import json
import math
from pathlib import Path


def project_datum():
    path = Path(__file__).resolve().parents[1] / 'config/project_datum.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    z = float(data['tcp_contact_reference_z_mm'])
    if not math.isfinite(z) or data['scope'] != 'reference_and_reporting_only':
        raise ValueError('Invalid project datum')
    return {**data, 'tcp_contact_reference_z_mm': z,
            'physical_surface_validated': False, 'motion_authorized': False}


def reference_z_mm():
    return project_datum()['tcp_contact_reference_z_mm']
