"""Tests for SROCalc and multi-shell Warren-Cowley short-range order calculations."""

from __future__ import annotations

import itertools
import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.neighborlist import neighbor_list
from ase.units import kB
from monty.serialization import dumpfn, loadfn
from pymatgen.core import Composition, Lattice, Species, Structure

from matcalc import ChainedCalc, RelaxCalc, SROCalc, _sro
from matcalc.utils import to_ase_atoms

if TYPE_CHECKING:
    from pathlib import Path

    from matgl.ext.ase import PESCalculator


class _PairIsingCalculator(Calculator):
    """Lightweight analytical pair-interaction ASE calculator for statistical-mechanics verification."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]  # noqa: RUF012

    def __init__(
        self,
        *,
        rc: float = 3.0,
        e_unlike: float = -0.15,
        site_energies: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.rc = rc
        self.e_unlike = e_unlike
        self.site_energies = site_energies or {}

    def calculate(
        self,
        atoms: Any = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert self.atoms is not None
        syms = self.atoms.get_chemical_symbols()
        idx_i, idx_j = neighbor_list("ij", self.atoms, self.rc)
        n_unlike = sum(syms[int(i)] != syms[int(j)] for i, j in zip(idx_i, idx_j, strict=True))
        energy = 0.5 * self.e_unlike * float(n_unlike) + sum(self.site_energies.get(s, 0.0) for s in syms)
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": np.zeros((len(self.atoms), 3), dtype=float),
            "stress": np.zeros(6, dtype=float),
        }


class _TwoShellMatrixCalculator(Calculator):
    """Exact two-shell multicomponent pair-matrix calculator for Boltzmann partition-function checks."""

    implemented_properties = ["energy", "free_energy", "forces", "stress"]  # noqa: RUF012

    def __init__(self, sym_to_idx: dict[str, int], j1: np.ndarray, j2: np.ndarray, r1: float, r2: float) -> None:
        super().__init__()
        self.sym_to_idx = sym_to_idx
        self.j1 = j1
        self.j2 = j2
        self.r1 = r1
        self.r2 = r2

    def calculate(
        self,
        atoms: Any = None,
        properties: list[str] | None = None,
        system_changes: list[str] = all_changes,
    ) -> None:
        super().calculate(atoms, properties, system_changes)
        assert self.atoms is not None
        t = np.array([self.sym_to_idx[s] for s in self.atoms.get_chemical_symbols()], dtype=np.intp)
        ii, jj, dd = neighbor_list("ijd", self.atoms, self.r2)
        m1 = dd <= self.r1
        energy = 0.5 * float(self.j1[t[ii[m1]], t[jj[m1]]].sum() + self.j2[t[ii[~m1]], t[jj[~m1]]].sum())
        self.results = {
            "energy": energy,
            "free_energy": energy,
            "forces": np.zeros((len(t), 3), dtype=float),
            "stress": np.zeros(6, dtype=float),
        }


@pytest.fixture(scope="module")
def b2_MoTa() -> Structure:
    """Ordered B2 (CsCl-type) MoTa supercell (2x2x2, 16 atoms)."""
    unit = Structure(Lattice.cubic(3.2), ["Mo", "Ta"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    return unit * (2, 2, 2)


@pytest.fixture(scope="module")
def l12_Cu3Au(Cu: Structure) -> Structure:
    """Ordered L1_2 Cu3Au conventional cell built from the shared Cu fixture."""
    cell = Cu.copy()
    cell.scale_lattice(3.75**3)
    cell[0] = "Au"
    return cell


@pytest.fixture(scope="module")
def disordered_CuAu(Cu: Structure) -> Structure:
    """Disordered Cu0.5Au0.5 fcc supercell (8 sites) built from the shared Cu fixture."""
    base = Cu.copy()
    base.scale_lattice(3.7**3)
    for idx in range(len(base)):
        base[idx] = {"Cu": 0.5, "Au": 0.5}
    return base * (2, 1, 1)


def test_compute_sro_exact_b2_and_auto_shells(b2_MoTa: Structure) -> None:
    """B2 MoTa reproduces exact analytical 1NN (+/-1) and 2NN (-/+1) Warren-Cowley tensors."""
    res = SROCalc.compute_sro(b2_MoTa, n_shells=2)
    assert res["species"] == ("Mo", "Ta")
    assert len(res["cutoffs"]) == 2
    assert 2.85 < res["cutoffs"][0] < 3.10
    assert 3.40 < res["cutoffs"][1] < 4.20
    assert res["concentrations"] == {"Mo": pytest.approx(0.5), "Ta": pytest.approx(0.5)}
    np.testing.assert_allclose(res["coordination_numbers"], [[8.0, 8.0], [6.0, 6.0]])
    np.testing.assert_allclose(res["sro"][0], [[1.0, -1.0], [-1.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(res["sro"][1], [[-1.0, 1.0], [1.0, -1.0]], atol=1e-12)
    assert res["sro_by_shell"][0]["Mo-Ta"] == pytest.approx(-1.0)
    assert res["sro_by_shell"][1]["Mo-Ta"] == pytest.approx(1.0)


def test_compute_sro_exact_l12_sum_rule(l12_Cu3Au: Structure) -> None:
    """Asymmetric L1_2 Cu3Au satisfies alpha_AuCu == alpha_CuAu == -1/3, alpha_CuCu == +1/9, and sum rule."""
    res = SROCalc.compute_sro(l12_Cu3Au, cutoffs=[2.9, 4.0])
    assert res["species"] == ("Au", "Cu")
    sro_1nn = res["sro"][0]
    assert sro_1nn[0, 0] == pytest.approx(1.0)
    assert sro_1nn[0, 1] == pytest.approx(-1.0 / 3.0)
    assert sro_1nn[1, 0] == pytest.approx(-1.0 / 3.0)
    assert sro_1nn[1, 1] == pytest.approx(1.0 / 9.0)

    concs = np.array([res["concentrations"]["Au"], res["concentrations"]["Cu"]])
    for shell_sro in res["sro"]:
        np.testing.assert_allclose(shell_sro @ concs, [0.0, 0.0], atol=1e-12)


def test_compute_sro_triclinic_multicomponent_and_nan_guards() -> None:
    """4-element triclinic RHEA cell obeys sum-rule, reciprocity, absent-species NaN, and empty-shell NaN."""
    lat = Lattice.from_parameters(3.2, 3.25, 3.15, 85.0, 92.0, 88.0)
    rng = np.random.default_rng(123)
    base = Structure(lat, ["Mo", "Ta"], [[0, 0, 0], [0.5, 0.5, 0.5]]) * (2, 2, 2)
    labels = ["Mo"] * 4 + ["Ta"] * 4 + ["V"] * 4 + ["W"] * 4
    rng.shuffle(labels)
    for idx, sym in enumerate(labels):
        base[idx] = sym

    res = SROCalc.compute_sro(to_ase_atoms(base), cutoffs=[1.0, 3.0, 3.9], species=["Cr", "Mo", "Ta", "V", "W"])
    assert res["concentrations"]["Cr"] == 0.0
    assert np.isnan(res["coordination_numbers"][0, 0])
    np.testing.assert_allclose(res["coordination_numbers"][0, 1:], 0.0)
    assert np.all(np.isnan(res["sro"][0]))

    c_present = np.array([res["concentrations"][sp] for sp in ("Mo", "Ta", "V", "W")])
    for s_idx in (1, 2):
        assert np.all(np.isnan(res["sro"][s_idx, 0, :]))
        assert np.all(np.isnan(res["sro"][s_idx, :, 0]))
        sub_sro = res["sro"][s_idx, 1:, 1:]
        sub_z = res["coordination_numbers"][s_idx, 1:]
        assert not np.any(np.isnan(sub_sro))
        np.testing.assert_allclose(sub_sro @ c_present, np.zeros(4), atol=1e-12)
        lhs = (sub_z * c_present)[:, None] * (1.0 - sub_sro)
        np.testing.assert_allclose(lhs, lhs.T, atol=1e-12)


def test_compute_sro_isolated_cell_free_atoms_and_distortion_error(b2_MoTa: Structure) -> None:
    """Cell-free non-periodic Atoms clusters, exact outer cutoff boundary, and broadened-shell error."""
    # Pair distance is exactly 2.5 A: right-closed (0, 2.5] must include it whether 2.5 is outermost or inner shell.
    dimer = Atoms("CuAu", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0]], pbc=False)
    res_outer = SROCalc.compute_sro(dimer, cutoffs=[2.5])
    res_inner = SROCalc.compute_sro(dimer, cutoffs=[2.5, 3.3])
    np.testing.assert_allclose(res_outer["coordination_numbers"], [[1.0, 1.0]])
    np.testing.assert_allclose(res_outer["sro"][0], [[1.0, -1.0], [-1.0, 1.0]], atol=1e-12)
    np.testing.assert_allclose(res_outer["sro"][0], res_inner["sro"][0], atol=1e-12)

    cluster = Atoms(
        "CuAuAuCu", positions=[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0], [2.5, 2.5, 0.0]], pbc=False
    )
    res_explicit = SROCalc.compute_sro(cluster, cutoffs=[2.6], sublattice_species=[["Cu", "Au"], ["Ni", "Pd"]])
    np.testing.assert_allclose(res_explicit["sro"][0, :2, :2], [[1.0, -1.0], [-1.0, 1.0]], atol=1e-12)
    assert np.all(np.isnan(res_explicit["sro"][0, 2:, :]))

    res_auto = SROCalc.compute_sro(cluster, n_shells=2, shell_tol=0.2)
    assert len(res_auto["cutoffs"]) == 2
    assert res_auto["cutoffs"][0] == pytest.approx(0.5 * (2.5 + 2.5 * np.sqrt(2.0)))
    assert res_auto["cutoffs"][1] == pytest.approx(2.5 * np.sqrt(2.0) + 0.1)

    # Rattled BCC cell merges 1NN and 2NN into a broadened shell -> raises ValueError instead of silent merge.
    rng = np.random.default_rng(0)
    rattled = to_ase_atoms(b2_MoTa * (2, 2, 1))
    rattled.positions += rng.normal(0.0, 0.06, rattled.positions.shape)
    with pytest.raises(ValueError, match="broadened radial distribution"):
        SROCalc.compute_sro(rattled, n_shells=1, shell_tol=0.1)

    # Periodic crystal where requested shell reaches _MAX_AUTO_CUTOFF without seeing shell n_shells + 1 -> raises.
    sparse_pbc = Structure(Lattice.cubic(24.5), ["Cu"], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="upper boundary of coordination shell"):
        SROCalc.compute_sro(sparse_pbc, n_shells=1)


def _independent_sro_2shell(cfg: tuple[int, ...], shell_ij: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    t = np.asarray(cfg, dtype=np.intp)
    counts = np.bincount(t, minlength=3).astype(float)
    concs = counts / 6.0
    out = np.full((2, 3, 3), np.nan)
    for s_idx, (ii_s, jj_s) in enumerate(shell_ij):
        for a in range(3):
            if counts[a] == 0:
                continue
            nbrs = t[jj_s[t[ii_s] == a]]
            for b in range(3):
                if counts[b] > 0 and nbrs.size > 0:
                    out[s_idx, a, b] = 1.0 - (float(np.sum(nbrs == b)) / float(nbrs.size)) / concs[b]
    return out


def _exact_boltzmann_reference(
    configs: list[tuple[int, ...]],
    shell_ij: list[tuple[np.ndarray, np.ndarray]],
    j1: np.ndarray,
    j2: np.ndarray,
    temp: float,
    mu: np.ndarray | None = None,
) -> dict[str, Any]:
    energies = []
    sro_list = []
    for cfg in configs:
        t = np.asarray(cfg, dtype=np.intp)
        e_val = 0.5 * float(
            j1[t[shell_ij[0][0]], t[shell_ij[0][1]]].sum() + j2[t[shell_ij[1][0]], t[shell_ij[1][1]]].sum()
        )
        energies.append(e_val)
        sro_list.append(_independent_sro_2shell(cfg, shell_ij))
    e_arr = np.asarray(energies)
    counts = np.asarray([np.bincount(cfg, minlength=3) for cfg in configs], dtype=float)
    h_arr = e_arr - (counts @ mu if mu is not None else 0.0)
    w = np.exp(-(h_arr - h_arr.min()) / (kB * temp))
    w /= w.sum()
    sros = np.asarray(sro_list)
    valid = ~np.isnan(sros)
    ws = np.where(valid, w[:, None, None, None], 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        cond_sro = np.nansum(ws * np.nan_to_num(sros), axis=0) / ws.sum(axis=0)
    mean_h = float(w @ h_arr)
    cv = float((w @ ((h_arr - mean_h) ** 2)) / (kB * temp**2))
    return {"mean_e": float(w @ e_arr), "mean_h": mean_h, "cv": cv, "sro": cond_sro, "conc": w @ (counts / 6.0)}


@pytest.mark.ase_only("uses custom Python ASE _TwoShellMatrixCalculator")
def test_sro_calc_exact_boltzmann_partition_function() -> None:
    """Canonical (60 microstates) and SGC (729 microstates) MC match independent exact Boltzmann enumeration."""
    names = ("Cu", "Ni", "Pd")
    sym_to_idx = {s: i for i, s in enumerate(names)}
    j1 = np.array([[0.00, -0.06, 0.03], [-0.06, 0.02, -0.04], [0.03, -0.04, 0.00]])
    j2 = np.array([[0.00, 0.02, -0.01], [0.02, 0.00, 0.015], [-0.01, 0.015, 0.00]])
    r1, r2 = 3.1, 4.3
    base = Structure(Lattice.orthorhombic(3.0, 3.0, 3.5), ["Cu"], [[0, 0, 0]]) * (2, 3, 1)
    atoms = to_ase_atoms(base)
    calc = _TwoShellMatrixCalculator(sym_to_idx, j1, j2, r1, r2)
    ii_all, jj_all, dd_all = neighbor_list("ijd", atoms, r2)
    shell_ij = [(ii_all[dd_all <= r1], jj_all[dd_all <= r1]), (ii_all[dd_all > r1], jj_all[dd_all > r1])]

    init_cfg = (0, 0, 0, 1, 1, 2)
    can_configs = sorted(set(itertools.permutations(init_cfg)))
    assert len(can_configs) == 60
    ex_can = _exact_boltzmann_reference(can_configs, shell_ij, j1, j2, temp=700.0)
    can_struct = base.copy()
    for idx, code in enumerate(init_cfg):
        can_struct[idx] = names[code]
    res_can = SROCalc(
        calc,
        cutoffs=[r1, r2],
        species=names,
        temperature=700.0,
        equilibration_steps=400,
        nsteps=3500,
        sample_interval=2,
        n_chains=8,
        n_jobs=1,
        seed=17,
    ).calc(can_struct)
    assert res_can["mean_energy"] == pytest.approx(ex_can["mean_e"], abs=0.01)
    assert res_can["heat_capacity"] == pytest.approx(ex_can["cv"], rel=0.10)
    assert res_can["energy_std"] ** 2 / (kB * 700.0**2) == pytest.approx(res_can["heat_capacity"], rel=1e-12)
    np.testing.assert_allclose(res_can["sro"], ex_can["sro"], atol=0.035)

    mu_vec = np.array([0.0, 0.04, -0.05])
    sgc_configs = list(itertools.product(range(3), repeat=6))
    ex_sgc = _exact_boltzmann_reference(sgc_configs, shell_ij, j1, j2, temp=800.0, mu=mu_vec)
    res_sgc = SROCalc(
        calc,
        cutoffs=[r1, r2],
        species=names,
        ensemble="sgc",
        chemical_potentials=dict(zip(names, mu_vec, strict=True)),
        temperature=800.0,
        equilibration_steps=400,
        nsteps=3500,
        sample_interval=2,
        n_chains=8,
        n_jobs=1,
        seed=23,
    ).calc(can_struct)
    assert res_sgc["mean_energy"] == pytest.approx(ex_sgc["mean_e"], abs=0.015)
    assert res_sgc["mean_sgc_energy"] == pytest.approx(ex_sgc["mean_h"], abs=0.015)
    assert res_sgc["heat_capacity"] == pytest.approx(ex_sgc["cv"], rel=0.10)
    mc_conc = np.array([res_sgc["concentrations"][sp] for sp in names])
    np.testing.assert_allclose(mc_conc, ex_sgc["conc"], atol=0.018)
    np.testing.assert_allclose(res_sgc["sro"], ex_sgc["sro"], atol=0.04)


@pytest.mark.ase_only("uses custom Python ASE _PairIsingCalculator")
def test_sro_calc_canonical_ordering_vs_clustering_physics() -> None:
    """Attractive unlike pair energy produces negative 1NN alpha_AB; repulsive produces positive alpha_AB."""
    rng = np.random.default_rng(0)
    bcc_3x3x3 = Structure(Lattice.cubic(3.2), ["Mo", "Ta"], [[0, 0, 0], [0.5, 0.5, 0.5]]) * (3, 3, 3)
    syms = [s.specie.symbol for s in bcc_3x3x3]
    rng.shuffle(syms)
    for i, sym in enumerate(syms):
        bcc_3x3x3[i] = sym

    res_order = SROCalc(
        _PairIsingCalculator(rc=2.95, e_unlike=-0.20),
        cutoffs=[2.95, 3.60],
        temperature=300.0,
        equilibration_steps=200,
        nsteps=200,
        sample_interval=10,
        seed=42,
    ).calc(bcc_3x3x3)
    res_cluster = SROCalc(
        _PairIsingCalculator(rc=2.95, e_unlike=+0.20),
        cutoffs=[2.95, 3.60],
        temperature=300.0,
        equilibration_steps=200,
        nsteps=200,
        sample_interval=10,
        seed=42,
    ).calc(bcc_3x3x3)

    assert res_order["sro_by_shell"][0]["Mo-Ta"] < -0.3
    assert res_cluster["sro_by_shell"][0]["Mo-Ta"] > 0.2
    assert res_order["concentrations"] == {"Mo": pytest.approx(0.5), "Ta": pytest.approx(0.5)}
    assert res_order["heat_capacity"] > 0.0
    assert res_order["_units"]["heat_capacity"] == "eV/K"


@pytest.mark.ase_only("uses custom Python ASE _PairIsingCalculator")
def test_sro_calc_multi_sublattice_rocksalt_random_limit_and_dual_sublattice() -> None:
    """Multi-sublattice crystals normalize CSRO per mutable sublattice (random alpha -> 0, spectators -> NaN)."""
    zero_calc = _PairIsingCalculator(rc=2.5, e_unlike=0.0)
    rocksalt = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.2), [{"Ni": 0.5, "Mn": 0.5}, "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    ) * (2, 2, 2)

    # With explicit [2.3, 3.1] cutoffs: shell 0 has only TM-O bonds (NaN on cation sublattice),
    # shell 1 has 12 TM-TM bonds where infinite-T random alpha_NiMn ~ -1/31 ~ -0.032 (not -1.06!).
    res = SROCalc(
        zero_calc,
        cutoffs=[2.3, 3.1],
        temperature=1e6,
        equilibration_steps=80,
        nsteps=400,
        sample_interval=4,
        seed=0,
    ).calc(rocksalt)
    assert np.all(np.isnan(res["sro"][0]))
    o_idx = res["species"].index("O")
    assert np.all(np.isnan(res["sro"][:, o_idx, :]))
    assert np.all(np.isnan(res["sro"][:, :, o_idx]))
    assert abs(res["sro_by_shell"][1]["Mn-Ni"]) < 0.08

    # With cutoffs=None, auto-detection directly finds the 1st and 2nd cation-sublattice shells.
    res_auto = SROCalc(zero_calc, n_shells=2, equilibration_steps=0, nsteps=4, seed=1).calc(rocksalt)
    assert res_auto["cutoffs"][0] > 3.2
    assert not np.isnan(res_auto["sro_by_shell"][0]["Mn-Ni"])

    # Dual disordered sublattice oxyfluoride (Ni,Mn)(O,F): intra-sublattice blocks finite, cross-sublattice NaN.
    oxyfluoride = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.2), [{"Ni": 0.5, "Mn": 0.5}, {"O": 0.5, "F": 0.5}], [[0, 0, 0], [0.5, 0.5, 0.5]]
    )
    res_dual = SROCalc(zero_calc, cutoffs=[3.1], equilibration_steps=10, nsteps=30, seed=2).calc(oxyfluoride)
    assert np.isnan(res_dual["sro_by_shell"][0]["Ni-F"])
    assert not np.isnan(res_dual["sro_by_shell"][0]["Ni-Mn"])
    assert not np.isnan(res_dual["sro_by_shell"][0]["O-F"])

    # Unassigned SGC dopant Co across >= 2 disordered sublattices raises ValueError instead of silent ignore.
    with pytest.raises(ValueError, match="Ambiguous dopant species"):
        SROCalc(
            zero_calc,
            cutoffs=[3.1],
            ensemble="sgc",
            chemical_potentials={"Ni": 0.0, "Mn": 0.0, "O": 0.0, "F": 0.0, "Co": 5.0},
            nsteps=4,
        ).calc(oxyfluoride)

    # Explicit sublattice_species covering the full species set of each disordered sublattice assigns Co cleanly.
    res_explicit_dopant = SROCalc(
        zero_calc,
        cutoffs=[3.1],
        ensemble="sgc",
        sublattice_species=[["Ni", "Mn", "Co"], ["O", "F"]],
        chemical_potentials={"Ni": 0.0, "Mn": 0.0, "Co": 2.0, "O": 0.0, "F": 0.0},
        equilibration_steps=10,
        nsteps=20,
        seed=5,
    ).calc(oxyfluoride)
    assert res_explicit_dopant["concentrations"]["Co"] > 0.0

    # Partial sublattice_species omitting part of a disordered sublattice's species set raises ValueError.
    with pytest.raises(ValueError, match="full species set of each disordered sublattice"):
        SROCalc(
            zero_calc,
            cutoffs=[3.1],
            ensemble="sgc",
            sublattice_species=[["Ni", "Co"]],
            chemical_potentials={"Ni": 0.0, "Co": 0.0},
            nsteps=0,
            equilibration_steps=0,
            seed=0,
        ).calc(rocksalt)


@pytest.mark.ase_only("uses custom Python ASE _PairIsingCalculator")
def test_sro_calc_sgc_variable_composition_depletion_and_disordered_dopant(b2_MoTa: Structure) -> None:
    """SGC reports mean_sgc_energy, handles depletion NaNs, and inserts dopants on single disordered lattices."""
    ising = _PairIsingCalculator(rc=2.95, e_unlike=-0.05)

    res_mixed = SROCalc(
        ising,
        cutoffs=[2.95, 3.60],
        ensemble="sgc",
        chemical_potentials={"Mo": 0.0, "Ta": 0.15},
        temperature=800.0,
        equilibration_steps=80,
        nsteps=160,
        sample_interval=4,
        seed=11,
    ).calc(b2_MoTa)
    assert "mean_sgc_energy" in res_mixed
    assert res_mixed["_units"]["mean_sgc_energy"] == "eV"
    assert res_mixed["concentrations"]["Ta"] > 0.5
    assert sum(res_mixed["concentrations"].values()) == pytest.approx(1.0)

    res_pure = SROCalc(
        ising,
        cutoffs=[2.95],
        ensemble="sgc",
        chemical_potentials={"Mo": -5.0, "Ta": 5.0},
        temperature=300.0,
        equilibration_steps=80,
        nsteps=40,
        sample_interval=5,
        seed=7,
    ).calc(b2_MoTa)
    assert res_pure["concentrations"]["Ta"] == pytest.approx(1.0)
    assert res_pure["concentrations"]["Mo"] == pytest.approx(0.0)
    assert np.all(np.isnan(res_pure["sro"][0, 0, :]))
    assert res_pure["sro"][0, 1, 1] == pytest.approx(0.0)

    disordered_oxide = Structure.from_spacegroup(
        "Fm-3m", Lattice.cubic(4.2), [{"Ni": 0.5, "Mn": 0.5}, "O"], [[0, 0, 0], [0.5, 0.5, 0.5]]
    ) * (2, 1, 1)
    res_doped = SROCalc(
        ising,
        cutoffs=[3.1],
        ensemble="sgc",
        chemical_potentials={"Ni": 0.0, "Mn": 0.0, "Co": 1.0},
        temperature=500.0,
        equilibration_steps=40,
        nsteps=40,
        seed=3,
    ).calc(disordered_oxide)
    assert res_doped["concentrations"]["Co"] > 0.0
    assert res_doped["concentrations"]["O"] == pytest.approx(0.5)


def test_sro_calc_preserves_oxidation_states_and_mixed_valence_species(
    matpes_calculator: PESCalculator,
) -> None:
    """Both spectator and mutable sublattices retain oxidation states, including mixed-valence Fe2+/Fe3+."""
    struct = Structure(
        Lattice.cubic(4.15),
        [Species("Li", 1), Species("Ni", 2), Species("Mn", 4), Species("O", -2)],
        [[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]],
        site_properties={"tag": ["li_site", "tm_1", "tm_2", "o_site"]},
    )
    sro_calc = SROCalc(
        matpes_calculator,
        cutoffs=[3.1],
        sublattice_species=[["Ni", "Mn"]],
        equilibration_steps=2,
        nsteps=6,
        seed=5,
    )
    assert "SROCalc(" in repr(sro_calc)
    res = sro_calc.calc(struct)
    final = res["final_structure"]
    assert final[0].specie == Species("Li", 1)
    assert final[3].specie == Species("O", -2)
    assert {final[1].specie, final[2].specie} == {Species("Ni", 2), Species("Mn", 4)}
    assert final.site_properties["tag"] == ["li_site", "tm_1", "tm_2", "o_site"]

    # Mixed-valence Fe2+ / Fe3+ / Ni2+ disordered oxide preserves all four distinct Species even after relaxation.
    mixed_valence = Structure.from_spacegroup(
        "Fm-3m",
        Lattice.cubic(4.2),
        [{Species("Fe", 2): 0.5, Species("Fe", 3): 0.25, Species("Ni", 2): 0.25}, Species("O", -2)],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    res_mv = SROCalc(
        matpes_calculator,
        cutoffs=[3.1],
        equilibration_steps=1,
        nsteps=3,
        relax_structure=True,
        relax_calc_kwargs={"max_steps": 5, "fmax": 0.5},
        seed=2,
    ).calc(mixed_valence)
    assert res_mv["species"] == ("Fe2+", "Fe3+", "Ni2+", "O2-")
    assert sorted({str(site.specie) for site in res_mv["final_structure"]}) == ["Fe2+", "Fe3+", "Ni2+", "O2-"]


def test_sro_calc_omp_num_threads_cap_and_independent_seed_streams(
    disordered_CuAu: Structure, matpes_calculator: PESCalculator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OMP_NUM_THREADS oversubscription cap uses loky cleanly, and SeedSequence avoids seed+k stream overlap."""
    monkeypatch.setenv("OMP_NUM_THREADS", "999")
    res_par = SROCalc(
        matpes_calculator,
        cutoffs=[2.8],
        equilibration_steps=2,
        nsteps=8,
        n_chains=2,
        n_jobs=2,
        seed=0,
    ).calc(disordered_CuAu)
    res_ser = SROCalc(
        matpes_calculator,
        cutoffs=[2.8],
        equilibration_steps=2,
        nsteps=8,
        n_chains=2,
        n_jobs=1,
        seed=0,
    ).calc(disordered_CuAu)
    assert res_par["energies"] == res_ser["energies"]

    res_seed1 = SROCalc(
        matpes_calculator,
        cutoffs=[2.8],
        equilibration_steps=2,
        nsteps=8,
        n_chains=1,
        seed=1,
    ).calc(disordered_CuAu)
    assert res_par["energies"][8:] != res_seed1["energies"]


def test_sro_calc_matpes_disordered_selection_and_lru_cache(
    disordered_CuAu: Structure, matpes_calculator: PESCalculator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Disordered sampling is deterministic, honors select_structure, reuses cached energies, and bounds LRU size."""
    res1 = SROCalc(
        matpes_calculator,
        nsteps=12,
        equilibration_steps=4,
        sample_interval=2,
        temperature=900.0,
        seed=42,
        select_structure="representative",
    ).calc(disordered_CuAu)
    res2 = SROCalc(
        matpes_calculator,
        nsteps=12,
        equilibration_steps=4,
        sample_interval=2,
        temperature=900.0,
        seed=42,
        select_structure="representative",
    ).calc(disordered_CuAu)
    assert res1["energies"] == res2["energies"]
    np.testing.assert_allclose(res1["sro"], res2["sro"])
    assert res1["final_structure"].is_ordered
    assert res1["final_structure"].composition == Composition("Cu4Au4")

    res_low = SROCalc(
        matpes_calculator,
        nsteps=10,
        equilibration_steps=2,
        temperature=900.0,
        seed=42,
        select_structure="lowest_energy",
    ).calc(disordered_CuAu)
    assert res_low["energy"] == pytest.approx(min(res_low["energies"]))

    res_last = SROCalc(
        matpes_calculator,
        nsteps=10,
        equilibration_steps=2,
        temperature=900.0,
        seed=42,
        select_structure="last",
    ).calc(disordered_CuAu)
    assert res_last["energy"] == pytest.approx(res_last["energies"][-1])

    # Tiny 4-site Cu2Au2 cell (only 6 unique configurations total!) must never call run_pes_calc more than 6 times.
    tiny = Structure(
        Lattice.cubic(3.7),
        ["Cu", "Cu", "Au", "Au"],
        [[0, 0, 0], [0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
    )
    n_calls = 0
    orig_run_pes = _sro.run_pes_calc

    def counting_run_pes(*args: Any, **kwargs: Any) -> Any:
        nonlocal n_calls
        n_calls += 1
        return orig_run_pes(*args, **kwargs)

    monkeypatch.setattr(_sro, "run_pes_calc", counting_run_pes)
    SROCalc(matpes_calculator, cutoffs=[2.8], temperature=2000.0, equilibration_steps=5, nsteps=25, seed=3).calc(tiny)
    assert n_calls <= 6

    # Byte-bounded LRU cache eviction path via public SROCalc.calc (~400 B = 2 entries including dict overhead).
    monkeypatch.setattr(_sro, "_MAX_CACHE_BYTES", 400)
    res_bounded = SROCalc(
        matpes_calculator, cutoffs=[2.8], temperature=2000.0, equilibration_steps=2, nsteps=15, seed=3
    ).calc(tiny)
    assert len(res_bounded["energies"]) == 15


def test_sro_calc_multi_chain_chained_relax_and_zero_step_heat_capacity(
    matpes_calculator: PESCalculator,
) -> None:
    """Multi-chain nsteps=0 keeps heat_capacity NaN; relax_structure=True scales resolved_cutoffs smoothly."""
    unit_b2 = Structure(Lattice.cubic(3.15), ["Cu", "Au"], [[0, 0, 0], [0.5, 0.5, 0.5]])

    static_multi = SROCalc(
        matpes_calculator,
        equilibration_steps=0,
        nsteps=0,
        n_chains=2,
        n_jobs=1,
        seed=9,
    ).calc(unit_b2)
    assert static_multi["acceptance_ratio"] == 0.0
    assert np.isnan(static_multi["heat_capacity"])

    chained = ChainedCalc(
        [
            RelaxCalc(matpes_calculator, relax_cell=True, fmax=0.2),
            SROCalc(
                matpes_calculator,
                species=["Au", "Cu"],
                temperature=0.0,
                equilibration_steps=0,
                nsteps=2,
                sample_interval=10,
                relax_structure=True,
                relax_calc_kwargs={"max_steps": 50, "fmax": 0.2},
                seed=1,
            ),
        ]
    )
    chain_res = chained.calc(unit_b2)
    assert len(chain_res["final_cutoffs"]) == 2
    assert chain_res["_units"]["sro"] == "dimensionless"
    assert chain_res["_units"]["final_cutoffs"] == "A"
    assert chain_res["_units"]["energy"] == "eV"


@pytest.mark.ase_only("uses custom Python ASE _PairIsingCalculator")
def test_sro_calc_multi_sublattice_weighted_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sublattice move proposals weight selection strictly by mutable sublattice site count (6:2 = 3:1)."""
    struct = Structure(
        Lattice.orthorhombic(7.2, 3.6, 3.6),
        ["Cu", "Cu", "Cu", "Au", "Au", "Au", "Ni", "Pd"],
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.25, 0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.5],
            [0.75, 0.5, 0.0],
            [0.25, 0.0, 0.5],
            [0.75, 0.0, 0.5],
        ],
    )
    visited: list[list[str]] = []
    orig_run_pes = _sro.run_pes_calc

    def tracking_run_pes(s_arg: Any, c_arg: Any) -> Any:
        visited.append([site.specie.symbol for site in s_arg])
        return orig_run_pes(s_arg, c_arg)

    monkeypatch.setattr(_sro, "_MAX_CACHE_BYTES", 0)
    monkeypatch.setattr(_sro, "run_pes_calc", tracking_run_pes)
    calc = _PairIsingCalculator(rc=2.8, e_unlike=0.0)
    res = SROCalc(
        calc,
        cutoffs=[2.8],
        sublattice_species=[["Cu", "Au"], ["Ni", "Pd"]],
        temperature=1e6,
        equilibration_steps=0,
        nsteps=600,
        sample_interval=1,
        seed=12,
    ).calc(struct)
    final = res["final_structure"]
    assert {site.specie.symbol for site in final[:6]} == {"Cu", "Au"}
    assert {site.specie.symbol for site in final[6:]} == {"Ni", "Pd"}
    # Zero pair energy ensures delta == 0 on every trial move (100% acceptance, 601 exact sequential evaluations).
    assert res["acceptance_ratio"] == 1.0
    assert len(visited) == 601

    sub0_moves = sum(a[:6] != b[:6] for a, b in itertools.pairwise(visited))
    sub1_moves = sum(a[6:] != b[6:] for a, b in itertools.pairwise(visited))
    assert sub0_moves + sub1_moves == 600
    ratio = sub0_moves / max(sub1_moves, 1)
    assert 2.2 < ratio < 4.0


def test_sro_calc_serialization_roundtrip(b2_MoTa: Structure, matpes_calculator: PESCalculator, tmp_path: Path) -> None:
    """SROCalc output dict round-trips cleanly through Monty JSON files."""
    res = SROCalc(matpes_calculator, equilibration_steps=0, nsteps=0, cutoffs=[3.0, 3.6]).calc(b2_MoTa)
    json_file = tmp_path / "sro_out.json"
    dumpfn(res, json_file)
    reloaded = loadfn(json_file)
    np.testing.assert_allclose(reloaded["sro"], res["sro"])
    assert reloaded["sro_by_shell"][0]["Mo-Ta"] == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"ensemble": "npt"}, "ensemble"),
        ({"temperature": -10.0}, "non-negative"),
        ({"temperature": float("nan")}, "non-negative"),
        ({"nsteps": -1}, "nsteps"),
        ({"equilibration_steps": -1}, "equilibration_steps"),
        ({"sample_interval": 0}, "sample_interval"),
        ({"n_chains": 0}, "n_chains"),
        ({"select_structure": "median"}, "select_structure"),
        ({"cutoffs": []}, "at least one"),
        ({"cutoffs": [-1.0]}, "positive"),
        ({"cutoffs": [3.0, 2.5]}, "strictly increasing"),
        ({"n_shells": 0}, "n_shells"),
        ({"shell_tol": 0.0}, "shell_tol"),
        ({"ensemble": "sgc"}, "chemical_potentials"),
    ],
)
def test_sro_calc_invalid_init_args(matpes_calculator: PESCalculator, kwargs: dict[str, Any], match: str) -> None:
    """Invalid constructor parameters raise ValueError immediately."""
    with pytest.raises(ValueError, match=match):
        SROCalc(matpes_calculator, **kwargs)


def test_sro_calc_runtime_validation_errors(
    Si: Structure,
    Si_atoms: Atoms,
    LiFePO4: Structure,
    disordered_CuAu: Structure,
    matpes_calculator: PESCalculator,
) -> None:
    """Invalid structures, cation-anion swaps, unassigned dopants, and non-movable sublattices raise ValueErrors."""
    with pytest.raises(ValueError, match="ordered structure"):
        SROCalc.compute_sro(disordered_CuAu)
    with pytest.raises(ValueError, match="omits element"):
        SROCalc.compute_sro(Si, cutoffs=[3.0], species=["Cu"])
    with pytest.raises(ValueError, match="multiple sublattice_species"):
        SROCalc.compute_sro(Si_atoms, cutoffs=[3.0], sublattice_species=[["Si", "Ge"], ["Ge", "Sn"]])
    with pytest.raises(ValueError, match="n_shells must be >= 1"):
        SROCalc.compute_sro(Si, n_shells=0)
    with pytest.raises(ValueError, match="shell_tol must be finite and positive"):
        SROCalc.compute_sro(Si, shell_tol=-0.1)

    isolated = Structure(Lattice.cubic(60.0), ["Si"], [[0, 0, 0]])
    with pytest.raises(ValueError, match="coordination shell"):
        SROCalc.compute_sro(isolated, n_shells=2)

    # Ordered compound mixing metals and non-metallic/metalloid anions without sublattice_species is rejected.
    with pytest.raises(ValueError, match="sublattice_species"):
        SROCalc(matpes_calculator, cutoffs=[3.0], nsteps=2).calc(LiFePO4)
    ga_as = Structure.from_spacegroup("F-43m", Lattice.cubic(5.65), ["Ga", "As"], [[0, 0, 0], [0.25, 0.25, 0.25]])
    with pytest.raises(ValueError, match="metalloid"):
        SROCalc(matpes_calculator, cutoffs=[3.0], nsteps=2).calc(ga_as)

    # Disordered sublattices sharing a common species (e.g. Ni on both {Ni,Mn} and {Ni,Co}) raise ValueError.
    shared_ni = Structure(
        Lattice.cubic(3.0), [{"Ni": 0.5, "Mn": 0.5}, {"Ni": 0.5, "Co": 0.5}], [[0, 0, 0], [0.5, 0.5, 0.5]]
    ) * (2, 1, 1)
    with pytest.raises(ValueError, match="multiple sublattices"):
        SROCalc(matpes_calculator, cutoffs=[2.8], nsteps=2).calc(shared_ni)

    # Bare element symbol in chemical_potentials when oxidation states are active raises ValueError.
    mv_fe = Structure.from_spacegroup(
        "Fm-3m",
        Lattice.cubic(4.2),
        [{Species("Fe", 2): 0.5, Species("Fe", 3): 0.5}, Species("O", -2)],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    with pytest.raises(ValueError, match="Ambiguous bare element"):
        SROCalc(
            matpes_calculator,
            cutoffs=[3.1],
            ensemble="sgc",
            chemical_potentials={"Fe2+": 0.0, "Fe3+": 0.0, "Fe": 1.0},
            nsteps=2,
        ).calc(mv_fe)

    # Ordered structure with opposite oxidation states without sublattice_species is rejected.
    oxi_ordered = Structure(
        Lattice.cubic(3.6),
        [Species("Cu", 1), Species("Au", -1)],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    with pytest.raises(ValueError, match="mixed oxidation states"):
        SROCalc(matpes_calculator, cutoffs=[3.2], nsteps=2).calc(oxi_ordered)

    vac_disordered = Structure.from_spacegroup("Fm-3m", Lattice.cubic(4.0), [{"Cu": 0.75}], [[0, 0, 0]])
    with pytest.raises(ValueError, match="fully occupied"):
        SROCalc(matpes_calculator, nsteps=2).calc(vac_disordered)

    incomm = Structure(
        Lattice.cubic(4.0),
        [{"Cu": 1 / 3, "Au": 2 / 3}, {"Cu": 1 / 3, "Au": 2 / 3}],
        [[0, 0, 0], [0.5, 0.5, 0.5]],
    )
    with pytest.raises(ValueError, match="not commensurate"):
        SROCalc(matpes_calculator, nsteps=2).calc(incomm)

    with pytest.raises(ValueError, match="No valid canonical Monte Carlo moves"):
        SROCalc(matpes_calculator, cutoffs=[3.0], equilibration_steps=0, nsteps=2).calc(Si)

    with pytest.raises(ValueError, match="No valid sgc Monte Carlo moves"):
        SROCalc(
            matpes_calculator,
            cutoffs=[3.0],
            ensemble="sgc",
            chemical_potentials={"Cu": 0.0, "Au": 0.0},
            equilibration_steps=0,
            nsteps=2,
        ).calc(Si)

    b2 = Structure(Lattice.cubic(3.0), ["Cu", "Au"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    with pytest.raises(ValueError, match="multiple sublattice_species"):
        SROCalc(matpes_calculator, cutoffs=[3.0], sublattice_species=[["Cu", "Au"], ["Au", "Ag"]], nsteps=1).calc(b2)
    with pytest.raises(ValueError, match="omits active element"):
        SROCalc(matpes_calculator, cutoffs=[3.0], species=["Cu"], nsteps=0, equilibration_steps=0).calc(b2)
    with pytest.raises(ValueError, match="missing mutable sublattice species"):
        SROCalc(
            matpes_calculator,
            cutoffs=[3.0],
            ensemble="sgc",
            chemical_potentials={"Cu": 0.0},
            sublattice_species=[["Cu", "Au"]],
            nsteps=1,
        ).calc(b2)
    with pytest.raises(ValueError, match="not assigned to any sublattice"):
        SROCalc(
            matpes_calculator,
            cutoffs=[3.0],
            ensemble="sgc",
            chemical_potentials={"Cu": 0.0, "Au": 0.0, "Ag": 0.0},
            sublattice_species=[["Cu", "Au"]],
            nsteps=1,
        ).calc(b2)
