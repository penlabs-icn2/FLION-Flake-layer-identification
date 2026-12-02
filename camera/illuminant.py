# camera/illuminant.py
"""Create illuminant spectrum (black‑body or from CSV)."""
import numpy as np


def load_illuminant(wl, illum_cfg):
    """
    wl : ndarray (nm)
    illum_cfg : dict from config['illuminant']
        type: 'blackbody' -> uses temperature_K
              'csv'        -> uses path
    Returns
    -------
    I : ndarray normalised to max = 1.
    """
    if illum_cfg["type"] == "blackbody":
        T = illum_cfg["temperature_K"]
        h = 6.62607015e-34
        c = 2.99792458e8
        kb = 1.380649e-23
        lam_m = wl * 1e-9
        I = (2 * h * c ** 2 / lam_m ** 5) / (np.exp(h * c / (lam_m * kb * T)) - 1)
        I /= I.max()
        return I

    elif illum_cfg["type"] == "csv":
        data = np.loadtxt(illum_cfg["path"], delimiter=",")
        # interpolation
        from scipy.interpolate import interp1d
        I_interp = interp1d(data[:, 0], data[:, 1],
                            kind="linear", bounds_error=False, fill_value=0.0)
        I = I_interp(wl)
        I /= I.max()
        return I

    else:
        raise ValueError(f"Unknown illuminant type: {illum_cfg['type']}")