"""Write hBN_n.csv from the single-oscillator dispersion formula of
Lee et al., Phys. Status Solidi B 256, 1800417 (2018) (see References.txt):

    n^2 - 1 = a * wl^2 / (wl^2 - pole_wl^2),  wl in micrometres

Run from the repository root:
    python physics/refractive_index/hBN/n_hBN.py
"""
import csv
import numpy as np


def generate_refractive_index_csv(
    wl_min=.380,
    wl_max=.800,
    num_points=500,
    filename="physics/refractive_index/hBN/hBN_n.csv",
    a=3.263,
    pole_wl=0.1644,
):
    """
    Create a CSV file with two columns, wavelength (um) and refractive index.

    Parameters
    ----------
    wl_min, wl_max : float
        Wavelength range in micrometres. Must be entirely > pole_wl to avoid
        a singularity and keep n real.
    num_points : int
        Number of wavelength points.
    filename : str
        Output CSV file name.
    a : float
        Coefficient in the numerator (default 3.263).
    pole_wl : float
        Pole wavelength (default 0.1644 um).

    Returns
    -------
    wavelengths, refractive_indices : np.ndarray
    """
    if wl_min <= pole_wl:
        raise ValueError(
            f"wl_min ({wl_min}) must be > pole_wl ({pole_wl}) to avoid singularity."
        )

    wavelengths = np.linspace(wl_min, wl_max, num_points)
    denominator = wavelengths**2 - pole_wl**2
    n_squared = 1.0 + a * wavelengths**2 / denominator
    refractive_indices = np.sqrt(n_squared)

    with open(filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(["wl", "n"])
        for wl, n in zip(wavelengths, refractive_indices):
            writer.writerow([wl, n])

    return wavelengths, refractive_indices


if __name__ == "__main__":
    wl, n = generate_refractive_index_csv()
    print(f"Generated {len(wl)} points. First 5 wl: {wl[:5]}")
