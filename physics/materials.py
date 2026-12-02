# physics/materials.py
import numpy as np
import pandas as pd

class Material:
    """Base class: must implement nk(wl_nm) -> (n, k) arrays"""
    def nk(self, wl_nm: np.ndarray):
        raise NotImplementedError

class ConstantMaterial(Material):
    def __init__(self, n=1.0, k=0.0, name="const"):
        self.n0 = float(n)
        self.k0 = float(k)
        self.name = name

    def nk(self, wl_nm):
        wl_nm = np.asarray(wl_nm, float)
        n = np.full_like(wl_nm, self.n0, dtype=float)
        k = np.full_like(wl_nm, self.k0, dtype=float)
        return n, k

class CSVMaterialSeparateNK(Material):
    """
    Material from two CSVs: one for n(λ), one for k(λ).
    Each CSV should have columns like: wavelength,n  or wl,n
    wl_unit: 'um' or 'nm' in the CSVs (internally converted to nm).
    """
    def __init__(
        self,
        n_csv_path: str,
        k_csv_path: str,
        wl_col="wavelength",
        n_col="n",
        k_col="k",
        wl_unit="um",
        name=None,
        clip=True,
    ):
        self.name = name or "csv_material"

        # --- Load n file ---
        df_n = pd.read_csv(n_csv_path)
        wl_n = df_n[wl_col].to_numpy(float)
        n_data = df_n[n_col].to_numpy(float)

        # --- Load k file ---
        df_k = pd.read_csv(k_csv_path)
        wl_k = df_k[wl_col].to_numpy(float)
        k_data = df_k[k_col].to_numpy(float)

        # sort both
        on = np.argsort(wl_n)
        ok = np.argsort(wl_k)
        wl_n, n_data = wl_n[on], n_data[on]
        wl_k, k_data = wl_k[ok], k_data[ok]

        # convert to nm internally
        if wl_unit == "um":
            wl_n = wl_n * 1000.0
            wl_k = wl_k * 1000.0
        elif wl_unit != "nm":
            raise ValueError("wl_unit must be 'um' or 'nm'")

        self.wl_n_nm = wl_n
        self.n_data = n_data
        self.wl_k_nm = wl_k
        self.k_data = k_data
        self.clip = bool(clip)

    def nk(self, wl_nm):
        wl_nm = np.asarray(wl_nm, float)

        if self.clip:
            wl_n = np.clip(wl_nm, self.wl_n_nm[0], self.wl_n_nm[-1])
            wl_k = np.clip(wl_nm, self.wl_k_nm[0], self.wl_k_nm[-1])
        else:
            wl_n = wl_nm
            wl_k = wl_nm

        n = np.interp(wl_n, self.wl_n_nm, self.n_data)
        k = np.interp(wl_k, self.wl_k_nm, self.k_data)
        return n, k

class AnalyticMaterial(Material):
    """
    Provide n(λ) and optionally k(λ) via python functions.
    Functions must accept wl_nm array and return array.
    """
    def __init__(self, n_func, k_func=None, name="analytic"):
        self.n_func = n_func
        self.k_func = k_func
        self.name = name

    def nk(self, wl_nm):
        wl_nm = np.asarray(wl_nm, float)
        n = np.asarray(self.n_func(wl_nm), float)
        if self.k_func is None:
            k = np.zeros_like(wl_nm, dtype=float)
        else:
            k = np.asarray(self.k_func(wl_nm), float)
        return n, k

class LayerDependentMaterial:
    """
    Chooses a different underlying Material depending on N_layers.
    mats_by_N: dict like {1: Material1L, 2: Material2L, ...}
    fallback:
      - 'nearest': use closest available N
      - 'raise'  : raise error if N not available
    """
    def __init__(self, mats_by_N: dict, fallback="nearest", name="layer_dependent"):
        if not mats_by_N:
            raise ValueError("mats_by_N cannot be empty")
        self.mats_by_N = dict(mats_by_N)
        self.available = np.array(sorted(self.mats_by_N.keys()), dtype=int)
        self.fallback = fallback
        self.name = name

    def for_N(self, N_layers: int) -> Material:
        N_layers = int(N_layers)
        if N_layers in self.mats_by_N:
            return self.mats_by_N[N_layers]

        if self.fallback == "raise":
            raise KeyError(f"{self.name}: No optical constants for N={N_layers}. Available: {self.available.tolist()}")

        # nearest
        idx = int(np.argmin(np.abs(self.available - N_layers)))
        return self.mats_by_N[int(self.available[idx])]
    
class InterpolatedBulkMaterial:
    """
    Material whose n,k interpolate smoothly between a monolayer (1L) and a bulk
    (graphite) endpoint as the number of layers increases.
    """
    def __init__(self, mat_1L: Material, mat_bulk: Material,
                 N_bulk=10, name="interpolated"):
        self.mat_1L = mat_1L
        self.mat_bulk = mat_bulk
        self.N_bulk = float(N_bulk)   # layers at which bulk properties are reached
        self.name = name

    def for_N(self, N_layers: int) -> Material:
        N = int(N_layers)
        if N == 1:
            return self.mat_1L
        if N >= self.N_bulk:
            return self.mat_bulk

        f = (N - 1.0) / (self.N_bulk - 1.0)

        mat_1L = self.mat_1L
        mat_bulk = self.mat_bulk

        class BlendedMaterial(Material):
            def nk(s, wl_nm):
                n1, k1 = mat_1L.nk(wl_nm)
                nb, kb = mat_bulk.nk(wl_nm)
                n = n1 + f * (nb - n1)
                k = k1 + f * (kb - k1)
                return n, k

        mat = BlendedMaterial()
        mat.name = f"{self.name}_{N}L"
        return mat