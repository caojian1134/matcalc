"""Finite-temperature chemical short-range order (CSRO) and alloy Monte Carlo calculations."""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from contextlib import nullcontext
from typing import TYPE_CHECKING

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list
from ase.units import kB
from joblib import Parallel, delayed, parallel_config
from pymatgen.core import DummySpecies, Element, Species, Structure
from pymatgen.core.periodic_table import get_el_sp
from pymatgen.util.due import Doi, due

from ._base import PropCalc, _worker_thread_cap
from .backend import run_pes_calc
from .utils import to_ase_atoms, to_pmg_structure

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from typing import Any, Literal

    from ase.calculators.calculator import Calculator
    from pymatgen.core import Molecule

    SpeciesLike = Species | Element | DummySpecies

_MIN_NEIGHBOR_DIST = 1e-3
_CUTOFF_SEARCH_PAD = 1e-7
_ZERO_SRO_TOL = 1e-12
_OCCUPANCY_TOL = 1e-4
_MIN_MUTABLE_SPECIES = 2
_MIN_VARIANCE_SAMPLES = 2
_SHELL_EXPANSION_TRIES = 4
_MAX_AUTO_CUTOFF = 25.0
_BROAD_SHELL_TOL_FACTOR = 2.0
_BROAD_SHELL_REL_SPAN = 0.15
_MAX_CACHE_BYTES = 16 * 1024 * 1024
_CACHE_ENTRY_OVERHEAD_BYTES = 160


def _validate_cutoffs(cutoffs: Sequence[float]) -> tuple[float, ...]:
    resolved = tuple(float(rc) for rc in cutoffs)
    if not resolved:
        raise ValueError("cutoffs must contain at least one positive shell radius.")
    prev = 0.0
    for idx, rc in enumerate(resolved):
        if not math.isfinite(rc) or rc <= 0.0:
            raise ValueError(f"Shell cutoff at index {idx} must be finite and positive, got {rc}.")
        if rc <= prev:
            raise ValueError(f"cutoffs must be strictly increasing, got {resolved}.")
        prev = rc
    return resolved


def _extract_shell_dists(atoms: Atoms, r_search: float, sub_id: np.ndarray | None) -> np.ndarray:
    if sub_id is None:
        dists = np.sort(neighbor_list("d", atoms, float(r_search)))
    else:
        idx_i, idx_j, raw_d = neighbor_list("ijd", atoms, float(r_search))
        keep = (sub_id[idx_i] >= 0) & (sub_id[idx_i] == sub_id[idx_j])
        dists = np.sort(raw_d[keep])
    return dists[dists > _MIN_NEIGHBOR_DIST]


def _check_detected_shells(
    shells: list[tuple[float, float]],
    n_shells: int,
    shell_tol: float,
    r_search: float,
    is_periodic: bool,  # noqa: FBT001
) -> None:
    if len(shells) < n_shells:
        raise ValueError(
            f"Found only {len(shells)} coordination shell(s) within {r_search:.2f} A, "
            f"fewer than requested n_shells={n_shells}. Pass explicit cutoffs instead."
        )
    if len(shells) == n_shells and (is_periodic or shells[-1][1] + shell_tol >= r_search):
        raise ValueError(
            f"Could not confirm upper boundary of coordination shell {n_shells} within {r_search:.2f} A; "
            "pass explicit cutoffs instead."
        )
    for s_idx in range(n_shells):
        d_min, d_max = shells[s_idx]
        if (d_max - d_min) > max(_BROAD_SHELL_TOL_FACTOR * shell_tol, _BROAD_SHELL_REL_SPAN * d_min):
            raise ValueError(
                f"Auto-detected coordination shell {s_idx + 1} spans [{d_min:.3f}, {d_max:.3f}] A "
                "(broadened radial distribution may merge adjacent shells); pass explicit cutoffs for "
                "pre-relaxed or thermally rattled structures."
            )


def _auto_detect_cutoffs(
    atoms: Atoms,
    n_shells: int,
    shell_tol: float,
    sublattices: Sequence[np.ndarray] | None = None,
) -> tuple[float, ...]:
    if n_shells < 1:
        raise ValueError(f"n_shells must be >= 1, got {n_shells}.")
    if not math.isfinite(shell_tol) or shell_tol <= 0.0:
        raise ValueError(f"shell_tol must be finite and positive, got {shell_tol}.")

    sub_id: np.ndarray | None = None
    if sublattices is not None:
        sub_id = np.full(len(atoms), -1, dtype=np.intp)
        for m_idx, sites in enumerate(sublattices):
            sub_id[sites] = m_idx

    raw_vol = float(atoms.get_volume()) if atoms.cell.rank == 3 else 0.0  # noqa: PLR2004
    n_ref = sum(len(s) for s in sublattices) if sublattices else len(atoms)
    vol_per_atom = max(raw_vol, 1.0) / max(n_ref, 1)
    r_search = min(_MAX_AUTO_CUTOFF, max(6.0, 1.8 * (vol_per_atom ** (1.0 / 3.0)) * (n_shells + 1)))
    shells: list[tuple[float, float]] = []

    for _ in range(_SHELL_EXPANSION_TRIES):
        dists = _extract_shell_dists(atoms, r_search, sub_id)
        if dists.size > 0:
            breaks = np.flatnonzero(np.diff(dists) > shell_tol) + 1
            starts, ends = np.concatenate(([0], breaks)), np.concatenate((breaks - 1, [dists.size - 1]))
            shells = [(float(dists[s]), float(dists[e])) for s, e in zip(starts, ends, strict=True)]
        else:
            shells = []
        if len(shells) >= n_shells + 1 or r_search >= _MAX_AUTO_CUTOFF:
            break
        r_search = min(_MAX_AUTO_CUTOFF, r_search * 1.6)

    _check_detected_shells(shells, n_shells, shell_tol, r_search, bool(np.any(atoms.pbc)))
    return tuple(
        0.5 * (shells[s][1] + shells[s + 1][0]) if s + 1 < len(shells) else shells[s][1] + 0.5 * shell_tol
        for s in range(n_shells)
    )


def _build_shell_pairs(atoms: Atoms, cutoffs: tuple[float, ...]) -> list[tuple[np.ndarray, np.ndarray]]:
    # ASE neighbor_list uses strict d < cutoff; pad the search horizon slightly so exact d == cutoffs[-1]
    # pairs are retained and filtered accurately by the right-closed interval (lower, upper].
    idx_i, idx_j, dists = neighbor_list("ijd", atoms, float(cutoffs[-1]) + _CUTOFF_SEARCH_PAD)
    shell_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    lower = 0.0
    for upper in cutoffs:
        mask = (dists > lower) & (dists <= upper)
        shell_pairs.append((idx_i[mask].astype(np.intp), idx_j[mask].astype(np.intp)))
        lower = upper
    return shell_pairs


def _partition_sublattice_shells(
    n_sites: int,
    shell_pairs: list[tuple[np.ndarray, np.ndarray]],
    sublattices: Sequence[tuple[np.ndarray, np.ndarray]],
) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    partitioned: list[list[tuple[np.ndarray, np.ndarray]]] = []
    for sites, _ in sublattices:
        if sites.size == n_sites:
            partitioned.append(shell_pairs)
        else:
            in_sub = np.zeros(n_sites, dtype=bool)
            in_sub[sites] = True
            partitioned.append(
                [(ii[keep], jj[keep]) for ii, jj in shell_pairs if (keep := in_sub[ii] & in_sub[jj]) is not None]
            )
    return partitioned


def _sro_from_types(
    types_arr: np.ndarray,
    n_species: int,
    n_shells: int,
    sublattices: Sequence[tuple[np.ndarray, np.ndarray]],
    sub_shell_pairs: Sequence[Sequence[tuple[np.ndarray, np.ndarray]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    global_concs = np.bincount(types_arr, minlength=n_species).astype(float) / float(len(types_arr))
    sro = np.full((n_shells, n_species, n_species), np.nan, dtype=float)
    coord = np.full((n_shells, n_species), np.nan, dtype=float)

    for (sites, allowed), shells_m in zip(sublattices, sub_shell_pairs, strict=True):
        if sites.size == 0:
            continue
        counts_m = np.bincount(types_arr[sites], minlength=n_species)
        concs_m = counts_m.astype(float) / float(sites.size)
        in_allowed = np.zeros(n_species, dtype=bool)
        in_allowed[allowed] = True
        present = in_allowed & (counts_m > 0)
        targets = np.flatnonzero(present)

        for s_idx, (ii, jj) in enumerate(shells_m):
            if ii.size == 0:
                coord[s_idx, present] = 0.0
                continue
            pair_mat = np.bincount(types_arr[ii] * n_species + types_arr[jj], minlength=n_species * n_species).reshape(
                n_species, n_species
            )
            z_tot = pair_mat.sum(axis=1)
            coord[s_idx, present] = z_tot[present] / counts_m[present]
            for a_idx in np.flatnonzero(present & (z_tot > 0)):
                vals = 1.0 - (pair_mat[a_idx, targets] / float(z_tot[a_idx])) / concs_m[targets]
                vals[np.abs(vals) < _ZERO_SRO_TOL] = 0.0
                sro[s_idx, a_idx, targets] = vals
    return sro, coord, global_concs


def _format_sro_by_shell(sro: np.ndarray, species: tuple[str, ...]) -> list[dict[str, float]]:
    return [
        {f"{a}-{b}": float(sro[s, i, j]) for i, a in enumerate(species) for j, b in enumerate(species)}
        for s in range(sro.shape[0])
    ]


def _build_species_table(
    structure: Structure | Molecule,
    extra_names: Iterable[str] = (),
) -> tuple[bool, dict[str, SpeciesLike], Callable[[SpeciesLike], str], Callable[[str], str]]:
    site_objs = [sp for site in structure for sp in site.species]
    by_sym: dict[str, set[SpeciesLike]] = {}
    for sp in site_objs:
        by_sym.setdefault(sp.symbol, set()).add(sp)
    parsed_extra = {name: get_el_sp(name) for name in extra_names}
    use_oxi = any(len(sps) > 1 for sps in by_sym.values()) or any(str(sp) != sp.symbol for sp in parsed_extra.values())
    if use_oxi:
        for name, sp in parsed_extra.items():
            if str(sp) == sp.symbol and any(str(s) != s.symbol for s in by_sym.get(sp.symbol, ())):
                opts = sorted(str(s) for s in by_sym[sp.symbol])
                raise ValueError(
                    f"Ambiguous bare element {name!r} when oxidation states {opts} are active; "
                    "specify the oxidation state explicitly."
                )

    def label_of(sp: SpeciesLike) -> str:
        return str(sp) if use_oxi else sp.symbol

    label_to_obj: dict[str, SpeciesLike] = {label_of(sp): sp for sp in site_objs}
    for sp in parsed_extra.values():
        label_to_obj.setdefault(label_of(sp), sp)

    def norm_name(name: str) -> str:
        return label_of(parsed_extra.get(name) or get_el_sp(name))

    return use_oxi, label_to_obj, label_of, norm_name


def _check_ordered_default_mixing(sp_objs: Sequence[SpeciesLike]) -> None:
    if len(sp_objs) < _MIN_MUTABLE_SPECIES:
        return
    oxi_vals = [getattr(sp, "oxi_state", None) for sp in sp_objs]
    if any(ox is not None and ox != 0 for ox in oxi_vals) and len(set(oxi_vals)) > 1:
        raise ValueError(
            "Ordered structure contains mixed oxidation states without sublattice_species; "
            "pass sublattice_species explicitly to prevent cation-anion swaps."
        )
    if not all(Element.is_valid_symbol(sp.symbol) and Element(sp.symbol).is_metal for sp in sp_objs):
        raise ValueError(
            "Ordered structure contains non-metallic or metalloid species without sublattice_species; "
            "pass sublattice_species explicitly to define interchangeable sublattices."
        )


def _initialize_disordered(
    structure: Structure,
    rng: np.random.Generator,
    label_of: Callable[[SpeciesLike], str],
    label_to_obj: Mapping[str, SpeciesLike],
) -> tuple[Structure, list[tuple[np.ndarray, tuple[str, ...]]]]:
    groups: dict[frozenset[str], list[int]] = {}
    for idx, site in enumerate(structure):
        occ_sum = float(site.species.num_atoms)
        if abs(occ_sum - 1.0) > _OCCUPANCY_TOL:
            raise ValueError(
                f"Site {idx} has total occupancy {occ_sum:.4f} != 1.0. SROCalc requires fully occupied "
                "substitutional sites; use OrderCalc for vacancy-ordered structures."
            )
        if not site.is_ordered:
            groups.setdefault(frozenset(label_of(sp) for sp in site.species), []).append(idx)

    ordered = structure.copy()
    sublattices: list[tuple[np.ndarray, tuple[str, ...]]] = []
    for labels_set, site_indices in groups.items():
        amounts: dict[str, float] = {}
        for idx in site_indices:
            for sp, occ in structure[idx].species.items():
                lbl = label_of(sp)
                amounts[lbl] = amounts.get(lbl, 0.0) + float(occ)
        tokens: list[str] = []
        for lbl in sorted(labels_set):
            amt = amounts.get(lbl, 0.0)
            rounded = round(amt)
            if abs(amt - rounded) > _OCCUPANCY_TOL:
                raise ValueError(
                    f"Occupancy of {lbl} over its disordered sublattice is {amt:.4f}, which is not commensurate "
                    "with an integer atom count. Pass a commensurate supercell."
                )
            tokens.extend([lbl] * rounded)
        for idx, perm_idx in zip(site_indices, rng.permutation(len(tokens)), strict=True):
            ordered[idx] = label_to_obj[tokens[int(perm_idx)]]
        sublattices.append((np.asarray(site_indices, dtype=np.intp), tuple(sorted(labels_set))))
    return ordered, sublattices


def _make_energy_evaluator(
    template: Structure,
    mutable_sites: np.ndarray,
    sp_objects: tuple[SpeciesLike, ...],
    calculator: Calculator,
) -> Callable[[np.ndarray], float]:
    evaluated: OrderedDict[bytes, float] = OrderedDict()

    def eval_energy(curr_types: np.ndarray) -> float:
        key = curr_types[mutable_sites].tobytes()
        if (cached := evaluated.get(key)) is not None:
            evaluated.move_to_end(key)
            return cached
        struct = template.copy()
        for site_idx in mutable_sites:
            idx = int(site_idx)
            struct[idx] = sp_objects[int(curr_types[idx])]
        val = float(run_pes_calc(struct, calculator).energy)
        if _MAX_CACHE_BYTES > 0:
            entry_bytes = len(key) + _CACHE_ENTRY_OVERHEAD_BYTES
            max_entries = max(1, _MAX_CACHE_BYTES // entry_bytes)
            evaluated[key] = val
            if len(evaluated) > max_entries:
                evaluated.popitem(last=False)
        return val

    return eval_energy


def _check_disordered_sublattice_override(
    disordered_sublattices: list[tuple[np.ndarray, tuple[str, ...]]],
    norm_sub: tuple[tuple[str, ...], ...],
) -> None:
    for _, dis_syms in disordered_sublattices:
        dis_set = set(dis_syms)
        matching = [grp for grp in norm_sub if set(grp) & dis_set]
        if len(matching) != 1 or not (dis_set <= set(matching[0])):
            raise ValueError(
                "sublattice_species must cover the full species set of each disordered sublattice "
                f"(disordered sites hold {list(dis_syms)}, got {[list(g) for g in norm_sub]})."
            )


def _validate_sublattices(
    site_labels: list[str],
    raw_sublattices: list[tuple[np.ndarray, tuple[str, ...]]],
    norm_sub: tuple[tuple[str, ...], ...] | None,
    norm_mu: dict[str, float] | None,
    *,
    is_sgc: bool,
) -> None:
    mutable_set = {int(i) for sites, _ in raw_sublattices for i in sites.tolist()}
    frozen_syms = {lbl for i, lbl in enumerate(site_labels) if i not in mutable_set}
    seen_sub: set[str] = set()
    for _, allowed_syms in raw_sublattices:
        if overlap := (seen_sub | frozen_syms) & set(allowed_syms):
            raise ValueError(
                f"Species {sorted(overlap)} appear in multiple sublattices; "
                "SROCalc requires disjoint species sets across sublattices."
            )
        seen_sub.update(allowed_syms)
    if is_sgc and norm_mu is not None:
        for _, allowed_syms in raw_sublattices:
            if missing_mu := set(allowed_syms) - set(norm_mu):
                raise ValueError(f"chemical_potentials is missing mutable sublattice species {sorted(missing_mu)}.")
        if norm_sub is not None:
            declared_syms = {s for grp in norm_sub for s in grp} | frozen_syms
            if unassigned := set(norm_mu) - declared_syms:
                raise ValueError(
                    f"chemical_potentials contains species {sorted(unassigned)} not assigned to any sublattice."
                )


@due.dcite(Doi("10.1103/PhysRev.77.669"), description="Warren-Cowley chemical short-range order parameters")
@due.dcite(Doi("10.1103/PhysRevB.32.7685"), description="Semi-grand-canonical Monte Carlo for alloys")
class SROCalc(PropCalc):
    r"""Finite-temperature chemical short-range order (CSRO) and rigid-lattice alloy Monte Carlo calculator.

    Samples chemical configurations on the fixed lattice sites of an alloy supercell via Metropolis
    Monte Carlo in either the composition-conserving ``"canonical"`` ensemble (atom swaps within each
    mutable sublattice) or the variable-composition ``"sgc"`` (semi-grand-canonical) ensemble
    (single-site species flips with Boltzmann factor :math:`\exp[-\beta(E - \sum_b \mu_b N_b)]`), and
    evaluates ensemble-averaged multi-shell Warren-Cowley short-range order parameters within each
    mutable sublattice :math:`\mathcal{L}`:

    .. math::

        \alpha_{ab}^{(s)} = 1 - \frac{p_{ab}^{(s)}}{c_b^{(\mathcal{L})}},

    where :math:`p_{ab}^{(s)}` is the conditional fraction of shell-:math:`s` neighbors on sublattice
    :math:`\mathcal{L}` around species :math:`a \in \mathcal{L}` that are of species
    :math:`b \in \mathcal{L}`, and :math:`c_b^{(\mathcal{L})} = N_b / |\mathcal{L}|` is the instantaneous
    site fraction of species :math:`b` on :math:`\mathcal{L}` (frozen spectator species and
    cross-sublattice pairs are reported as ``NaN``; ``coordination_numbers`` counts intra-sublattice
    shell neighbors, whereas ``concentrations`` reports full-cell atomic fractions :math:`N_b / N`).
    On each sampled frame, :math:`\sum_{b \in \mathcal{L}} c_b^{(\mathcal{L})}(t)\,\alpha_{ab}^{(s)}(t) = 0`
    (with finite-size uncorrelated canonical baseline :math:`-1/(|\mathcal{L}| - 1)` for :math:`a \neq b`
    when shell-:math:`s` neighbors exclude periodic self-images of the central site); time-averaged ``sro``
    values skip frames where a species is absent. On ordered inputs without ``sublattice_species``,
    ``"canonical"`` mixes all sites (permitted only for all-metallic alloys without mixed oxidation states),
    whereas ``"sgc"`` mutates sites whose species appear in ``chemical_potentials`` (also required to be
    all-metallic without mixed oxidation states) and freezes unlisted sites.

    Each trial move performs an :math:`O(N)` rigid-lattice single-point PES evaluation via
    ``run_pes_calc`` (with an estimated ~16 MiB per-chain LRU configuration cache), without local atomic
    relaxation during sampling. Pass explicit ``cutoffs`` when sampling pre-relaxed or thermally
    distorted structures (or pre-relax hydrostatic cell volume only), and set
    ``relax_structure=True`` to relax the selected representative ``final_structure``. Note that
    ``energy`` in the returned dictionary reflects ``final_structure`` (overwriting any upstream
    ``energy`` in a :class:`ChainedCalc`), whereas rigid-lattice Monte Carlo ensemble averages are
    stored in ``mean_energy``, ``energy_std``, ``energies``, and ``mean_sgc_energy``.
    """

    def __init__(
        self,
        calculator: Calculator | str,
        *,
        cutoffs: Sequence[float] | None = None,
        n_shells: int = 2,
        shell_tol: float = 0.1,
        ensemble: Literal["canonical", "sgc"] = "canonical",
        temperature: float = 1000.0,
        nsteps: int = 1000,
        equilibration_steps: int = 200,
        sample_interval: int = 1,
        chemical_potentials: Mapping[str, float] | None = None,
        species: Sequence[str] | None = None,
        sublattice_species: Sequence[Sequence[str]] | None = None,
        select_structure: Literal["representative", "last", "lowest_energy"] = "representative",
        n_chains: int = 1,
        n_jobs: int | None = None,
        seed: int | None = None,
        relax_structure: bool = False,
        relax_calc_kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the short-range order Monte Carlo protocol.

        Args:
            calculator: ASE calculator or universal foundation potential name string.
            cutoffs: Strictly increasing upper cutoff radii (Å) defining radial shells
                ``(0, r_1], (r_1, r_2], ...``. ``None`` auto-detects ``n_shells`` shells.
            n_shells: Number of radial coordination shells to auto-detect when ``cutoffs`` is ``None``.
            shell_tol: Minimum distance gap (Å) separating adjacent coordination shells.
            ensemble: ``"canonical"`` for composition-conserving swaps, or ``"sgc"`` for
                semi-grand-canonical single-site species flips.
            temperature: Monte Carlo temperature in K (``>= 0``). At ``0`` K only downhill moves are
                accepted and ``heat_capacity`` is ``NaN``.
            nsteps: Number of production Monte Carlo trial moves per chain (``>= 0``). When ``0``,
                evaluates static PES energy and multi-shell CSRO with ``heat_capacity = NaN``.
            equilibration_steps: Burn-in Monte Carlo moves discarded before production sampling.
            sample_interval: Interval in production steps (``>= 1``) between recorded samples.
            chemical_potentials: Mapping ``{species: mu_eV_per_atom}`` required for ``"sgc"``.
            species: Explicit species order indexing the ``(n_shells, K, K)`` ``sro`` tensor.
            sublattice_species: Optional groups of interchangeable species restricting moves and
                Warren-Cowley normalization to those sublattices while leaving spectator sites intact.
            select_structure: Criterion for ``final_structure``: ``"representative"`` (closest to
                ensemble-averaged ``sro`` and composition), ``"last"``, or ``"lowest_energy"``.
            n_chains: Number of independent Markov chains (``>= 1``) pooled for ensemble statistics.
            n_jobs: Number of ``joblib`` workers when ``n_chains > 1``.
            seed: Base seed expanded via ``numpy.random.SeedSequence.spawn`` for independent chains.
            relax_structure: Relax the selected ``final_structure`` before returning.
            relax_calc_kwargs: Optional keyword arguments forwarded to :class:`RelaxCalc`.
        """
        self._validate_init(
            cutoffs=cutoffs,
            n_shells=n_shells,
            shell_tol=shell_tol,
            ensemble=ensemble,
            temperature=temperature,
            nsteps=nsteps,
            equilibration_steps=equilibration_steps,
            sample_interval=sample_interval,
            n_chains=n_chains,
            select_structure=select_structure,
            chemical_potentials=chemical_potentials,
        )
        self.calculator = calculator  # type: ignore[assignment]
        self.cutoffs = _validate_cutoffs(cutoffs) if cutoffs is not None else None
        self.n_shells = n_shells
        self.shell_tol = shell_tol
        self.ensemble: Literal["canonical", "sgc"] = ensemble
        self.temperature = float(temperature)
        self.nsteps = nsteps
        self.equilibration_steps = equilibration_steps
        self.sample_interval = sample_interval
        self.chemical_potentials = (
            {str(k): float(v) for k, v in chemical_potentials.items()} if chemical_potentials is not None else None
        )
        self.species = tuple(dict.fromkeys(str(s) for s in species)) if species is not None else None
        self.sublattice_species = (
            tuple(tuple(dict.fromkeys(str(s) for s in grp)) for grp in sublattice_species)
            if sublattice_species is not None
            else None
        )
        self.select_structure: Literal["representative", "last", "lowest_energy"] = select_structure
        self.n_chains = n_chains
        self.n_jobs = n_jobs
        self.seed = seed
        self.relax_structure = relax_structure
        self.relax_calc_kwargs = relax_calc_kwargs

    @staticmethod
    def _validate_init(**kw: Any) -> None:
        if kw["ensemble"] not in ("canonical", "sgc"):
            raise ValueError(f"ensemble must be 'canonical' or 'sgc', got {kw['ensemble']!r}.")
        if kw["temperature"] < 0.0 or not math.isfinite(kw["temperature"]):
            raise ValueError(f"temperature must be finite and non-negative, got {kw['temperature']}.")
        if kw["nsteps"] < 0 or kw["equilibration_steps"] < 0:
            raise ValueError("nsteps and equilibration_steps must be non-negative.")
        if kw["sample_interval"] < 1 or kw["n_chains"] < 1:
            raise ValueError("sample_interval and n_chains must be >= 1.")
        if kw["select_structure"] not in ("representative", "last", "lowest_energy"):
            raise ValueError(f"Invalid select_structure {kw['select_structure']!r}.")
        if kw["ensemble"] == "sgc" and not kw["chemical_potentials"]:
            raise ValueError("chemical_potentials must be provided when ensemble='sgc'.")
        if kw["cutoffs"] is None and (kw["n_shells"] < 1 or not math.isfinite(kw["shell_tol"]) or kw["shell_tol"] <= 0):
            raise ValueError("n_shells must be >= 1 and shell_tol must be finite and positive.")

    def __repr__(self) -> str:
        """Concise representation exposing the calculator, ensemble, temperature, and step count."""
        return (
            f"{type(self).__name__}(calculator={type(self.calculator).__name__}, "
            f"ensemble={self.ensemble!r}, temperature={self.temperature}, nsteps={self.nsteps})"
        )

    @staticmethod
    def compute_sro(
        structure: Structure | Atoms | Molecule,
        cutoffs: Sequence[float] | None = None,
        *,
        n_shells: int = 2,
        shell_tol: float = 0.1,
        species: Sequence[str] | None = None,
        sublattice_species: Sequence[Sequence[str]] | None = None,
    ) -> dict[str, Any]:
        """Compute static multi-shell Warren-Cowley short-range order parameters for an ordered structure.

        Args:
            structure: Ordered pymatgen ``Structure`` / ``Molecule`` or ASE ``Atoms`` (including
                non-periodic zero-cell clusters).
            cutoffs: Strictly increasing radial shell upper cutoffs (Å), or ``None`` to auto-detect.
            n_shells: Number of shells to auto-detect when ``cutoffs`` is ``None``.
            shell_tol: Distance gap tolerance (Å) for automatic shell detection.
            species: Optional explicit species list indexing the output arrays.
            sublattice_species: Optional groups of interchangeable species; when set, normalizes
                Warren-Cowley parameters within each sublattice and sets cross-sublattice pairs to ``NaN``.

        Returns:
            Dict with ``species``, ``cutoffs``, ``sro``, ``sro_by_shell``, ``coordination_numbers``
            (intra-sublattice shell neighbor counts; ``NaN`` for unlisted spectator species), and
            ``concentrations`` (full-cell atomic fractions summing to ``1.0``).
        """
        extra = [*(species or ()), *(s for grp in (sublattice_species or ()) for s in grp)]
        if isinstance(structure, Atoms):
            atoms = structure.copy()
            site_labels = list(atoms.get_chemical_symbols())
            norm_species = tuple(dict.fromkeys(str(s) for s in species)) if species is not None else None
            norm_sub = (
                tuple(tuple(dict.fromkeys(str(s) for s in grp)) for grp in sublattice_species)
                if sublattice_species is not None
                else None
            )
        else:
            if not structure.is_ordered:
                raise ValueError("compute_sro requires an ordered structure; run SROCalc.calc on disordered cells.")
            _, _, label_of, norm_name = _build_species_table(structure, extra)
            atoms = to_ase_atoms(structure)
            site_labels = [label_of(site.specie) for site in structure]
            norm_species = tuple(dict.fromkeys(norm_name(s) for s in species)) if species is not None else None
            norm_sub = (
                tuple(tuple(dict.fromkeys(norm_name(s) for s in grp)) for grp in sublattice_species)
                if sublattice_species is not None
                else None
            )

        present_set = set(site_labels)
        active_set = set(present_set)
        if norm_sub is not None:
            seen: set[str] = set()
            for grp in norm_sub:
                if overlap := seen & set(grp):
                    raise ValueError(f"Species {sorted(overlap)} appear in multiple sublattice_species groups.")
                seen.update(grp)
                active_set.update(grp)
        resolved_species = tuple(sorted(active_set)) if norm_species is None else norm_species
        if missing := active_set - set(resolved_species):
            raise ValueError(f"species {resolved_species} omits element(s) {sorted(missing)} in structure.")

        sp_to_idx = {sp: idx for idx, sp in enumerate(resolved_species)}
        types_arr = np.array([sp_to_idx[lbl] for lbl in site_labels], dtype=np.intp)
        if norm_sub is None:
            sub_encoded = [
                (np.arange(len(site_labels), dtype=np.intp), np.arange(len(resolved_species), dtype=np.intp))
            ]
            auto_sub: list[np.ndarray] | None = None
        else:
            sub_encoded = [
                (
                    np.array([i for i, lbl in enumerate(site_labels) if lbl in set(grp)], dtype=np.intp),
                    np.array([sp_to_idx[s] for s in grp], dtype=np.intp),
                )
                for grp in norm_sub
            ]
            auto_sub = [sites for sites, _ in sub_encoded if sites.size > 0]

        resolved_cutoffs = (
            _validate_cutoffs(cutoffs)
            if cutoffs is not None
            else _auto_detect_cutoffs(atoms, n_shells, shell_tol, sublattices=auto_sub)
        )
        shell_pairs = _build_shell_pairs(atoms, resolved_cutoffs)
        sub_shells = _partition_sublattice_shells(len(site_labels), shell_pairs, sub_encoded)
        sro, coord, concs = _sro_from_types(
            types_arr, len(resolved_species), len(resolved_cutoffs), sub_encoded, sub_shells
        )
        return {
            "species": resolved_species,
            "cutoffs": resolved_cutoffs,
            "sro": sro,
            "sro_by_shell": _format_sro_by_shell(sro, resolved_species),
            "coordination_numbers": coord,
            "concentrations": {sp: float(concs[idx]) for idx, sp in enumerate(resolved_species)},
        }

    def _collect_extra_names(self) -> list[str]:
        names: list[str] = []
        if self.species is not None:
            names.extend(self.species)
        if self.sublattice_species is not None:
            for grp in self.sublattice_species:
                names.extend(grp)
        if self.chemical_potentials is not None:
            names.extend(self.chemical_potentials)
        return names

    def _resolve_active_species(
        self,
        site_labels: list[str],
        norm_sub: tuple[tuple[str, ...], ...] | None,
        norm_mu: dict[str, float] | None,
        norm_species: tuple[str, ...] | None,
    ) -> tuple[str, ...]:
        active = set(site_labels)
        if norm_sub is not None:
            seen: set[str] = set()
            for grp in norm_sub:
                if overlap := seen & set(grp):
                    raise ValueError(f"Species {sorted(overlap)} appear in multiple sublattice_species groups.")
                seen.update(grp)
                active.update(grp)
        if norm_mu is not None:
            active.update(norm_mu)
        if norm_species is None:
            return tuple(sorted(active))
        if missing := active - set(norm_species):
            raise ValueError(f"species {norm_species} omits active element(s) {sorted(missing)}.")
        return norm_species

    def _build_raw_sublattices(
        self,
        site_labels: list[str],
        disordered_sublattices: list[tuple[np.ndarray, tuple[str, ...]]] | None,
        norm_sub: tuple[tuple[str, ...], ...] | None,
        norm_mu: dict[str, float] | None,
        label_to_obj: Mapping[str, SpeciesLike],
    ) -> list[tuple[np.ndarray, tuple[str, ...]]]:
        if norm_sub is not None:
            if disordered_sublattices is not None:
                _check_disordered_sublattice_override(disordered_sublattices, norm_sub)
            return [
                (idx, grp)
                for grp in norm_sub
                if (idx := np.array([i for i, s in enumerate(site_labels) if s in set(grp)], dtype=np.intp)).size > 0
            ]
        if disordered_sublattices is not None:
            if self.ensemble == "sgc" and norm_mu is not None:
                assigned_sites = {int(i) for sites, _ in disordered_sublattices for i in sites.tolist()}
                frozen = {lbl for i, lbl in enumerate(site_labels) if i not in assigned_sites}
                allowed_union = {s for _, grp in disordered_sublattices for s in grp}
                extra = [s for s in norm_mu if s not in frozen and s not in allowed_union]
                if len(disordered_sublattices) == 1:
                    sites, allowed = disordered_sublattices[0]
                    return [(sites, tuple(sorted((*allowed, *extra))))]
                if extra:
                    raise ValueError(
                        f"Ambiguous dopant species {sorted(extra)} in chemical_potentials with multiple disordered "
                        "sublattices; pass sublattice_species explicitly to assign dopants."
                    )
            return disordered_sublattices
        if self.ensemble == "sgc" and norm_mu is not None:
            mu_syms = tuple(norm_mu)
            _check_ordered_default_mixing([label_to_obj[s] for s in mu_syms])
            indices = np.array([i for i, lbl in enumerate(site_labels) if lbl in set(mu_syms)], dtype=np.intp)
            return [(indices, mu_syms)] if indices.size > 0 else []
        unique_syms = tuple(sorted(set(site_labels)))
        _check_ordered_default_mixing([label_to_obj[s] for s in unique_syms])
        return [(np.arange(len(site_labels), dtype=np.intp), unique_syms)]

    def _resolve_problem(
        self,
        template: Structure,
        disordered_sublattices: list[tuple[np.ndarray, tuple[str, ...]]] | None,
        label_of: Callable[[SpeciesLike], str],
        norm_name: Callable[[str], str],
        label_to_obj: Mapping[str, SpeciesLike],
    ) -> tuple[
        tuple[str, ...],
        tuple[SpeciesLike, ...],
        list[tuple[np.ndarray, np.ndarray]],
        tuple[tuple[str, ...], ...],
        np.ndarray,
        dict[str, float] | None,
    ]:
        site_labels = [label_of(site.specie) for site in template]
        norm_species = tuple(dict.fromkeys(norm_name(s) for s in self.species)) if self.species is not None else None
        norm_sub = (
            tuple(tuple(dict.fromkeys(norm_name(s) for s in grp)) for grp in self.sublattice_species)
            if self.sublattice_species is not None
            else None
        )
        norm_mu = (
            {norm_name(k): float(v) for k, v in self.chemical_potentials.items()}
            if self.chemical_potentials is not None
            else None
        )
        species = self._resolve_active_species(site_labels, norm_sub, norm_mu, norm_species)
        raw_sublattices = self._build_raw_sublattices(
            site_labels, disordered_sublattices, norm_sub, norm_mu, label_to_obj
        )
        _validate_sublattices(site_labels, raw_sublattices, norm_sub, norm_mu, is_sgc=self.ensemble == "sgc")

        sp_to_idx = {sp: idx for idx, sp in enumerate(species)}
        encoded = [
            (sites, np.array([sp_to_idx[s] for s in allowed], dtype=np.intp)) for sites, allowed in raw_sublattices
        ]
        mutable_sites = (
            np.unique(np.concatenate([sites for sites, _ in encoded])) if encoded else np.empty(0, dtype=np.intp)
        )
        sp_objects = tuple(label_to_obj[sp] for sp in species)
        raw_groups = tuple(allowed for _, allowed in raw_sublattices)
        return species, sp_objects, encoded, raw_groups, mutable_sites, norm_mu

    def _step_mc(
        self,
        types_arr: np.ndarray,
        movable: list[tuple[np.ndarray, np.ndarray]],
        weights: np.ndarray,
        mu_vec: np.ndarray,
        beta: float,
        e_curr: float,
        eval_energy: Callable[[np.ndarray], float],
        rng: np.random.Generator,
    ) -> tuple[bool, float]:
        sub_idx = int(rng.choice(len(movable), p=weights)) if len(movable) > 1 else 0
        sites, allowed = movable[sub_idx]
        site_i = int(sites[int(rng.integers(len(sites)))])
        old_i = int(types_arr[site_i])

        if self.ensemble == "canonical":
            partners = sites[types_arr[sites] != old_i]
            site_j = int(partners[int(rng.integers(len(partners)))])
            old_j = int(types_arr[site_j])
            types_arr[site_i], types_arr[site_j] = old_j, old_i
            e_new = eval_energy(types_arr)
            delta = e_new - e_curr
            if delta <= 0.0 or (self.temperature > 0.0 and float(rng.random()) < math.exp(-beta * delta)):
                return True, e_new
            types_arr[site_i], types_arr[site_j] = old_i, old_j
            return False, e_curr

        choices = allowed[allowed != old_i]
        new_i = int(choices[int(rng.integers(len(choices)))])
        types_arr[site_i] = new_i
        e_new = eval_energy(types_arr)
        delta = (e_new - e_curr) - (mu_vec[new_i] - mu_vec[old_i])
        if delta <= 0.0 or (self.temperature > 0.0 and float(rng.random()) < math.exp(-beta * delta)):
            return True, e_new
        types_arr[site_i] = old_i
        return False, e_curr

    def _run_chain(
        self,
        base_structure: Structure,
        is_disordered_input: bool,  # noqa: FBT001
        species: tuple[str, ...],
        sp_objects: tuple[SpeciesLike, ...],
        label_of: Callable[[SpeciesLike], str],
        label_to_obj: Mapping[str, SpeciesLike],
        sublattices: list[tuple[np.ndarray, np.ndarray]],
        mutable_sites: np.ndarray,
        n_shells: int,
        sub_shell_pairs: list[list[tuple[np.ndarray, np.ndarray]]],
        norm_mu: dict[str, float] | None,
        seed: np.random.SeedSequence | None,
    ) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        sp_to_idx = {sp: idx for idx, sp in enumerate(species)}
        init_struct = (
            _initialize_disordered(base_structure, rng, label_of, label_to_obj)[0]
            if is_disordered_input
            else base_structure.copy()
        )
        types_arr = np.array([sp_to_idx[label_of(site.specie)] for site in init_struct], dtype=np.intp)

        movable = [
            (s, a)
            for s, a in sublattices
            if s.size > 0
            and a.size >= _MIN_MUTABLE_SPECIES
            and (self.ensemble == "sgc" or np.unique(types_arr[s]).size >= _MIN_MUTABLE_SPECIES)
        ]
        if (self.equilibration_steps + self.nsteps) > 0 and not movable:
            raise ValueError(
                f"No valid {self.ensemble} Monte Carlo moves exist: mutable sublattices must contain at least "
                "two distinct species (canonical) or two allowed species with >= 1 mutable site (sgc)."
            )

        mu_vec = np.array([(norm_mu or {}).get(sp, 0.0) for sp in species], dtype=float)
        eval_energy = _make_energy_evaluator(init_struct, mutable_sites, sp_objects, self.calculator)
        weights = np.array([len(s) for s, _ in movable], dtype=float) if movable else np.ones(1, dtype=float)
        weights /= weights.sum()
        e_curr = eval_energy(types_arr)
        beta = 0.0 if self.temperature == 0.0 else 1.0 / (kB * self.temperature)

        for _ in range(self.equilibration_steps):
            _, e_curr = self._step_mc(types_arr, movable, weights, mu_vec, beta, e_curr, eval_energy, rng)

        samples: list[tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        n_accept = 0

        def record() -> None:
            sro_t, coord_t, concs_t = _sro_from_types(types_arr, len(species), n_shells, sublattices, sub_shell_pairs)
            eff_e = (
                e_curr - float(np.dot(mu_vec, np.bincount(types_arr, minlength=len(species))))
                if self.ensemble == "sgc"
                else e_curr
            )
            samples.append((e_curr, eff_e, types_arr.copy(), sro_t, coord_t, concs_t))

        for step in range(1, self.nsteps + 1):
            accepted, e_curr = self._step_mc(types_arr, movable, weights, mu_vec, beta, e_curr, eval_energy, rng)
            n_accept += int(accepted)
            if step % self.sample_interval == 0:
                record()
        if not samples:
            record()
        return {"samples": samples, "acceptance_ratio": n_accept / self.nsteps if self.nsteps > 0 else 0.0}

    def _summarize_chains(
        self,
        chains: list[dict[str, Any]],
        template: Structure,
        mutable_sites: np.ndarray,
        species: tuple[str, ...],
        sp_objects: tuple[SpeciesLike, ...],
        resolved_cutoffs: tuple[float, ...],
    ) -> tuple[dict[str, Any], dict[str, str]]:
        pooled = [sample for ch in chains for sample in ch["samples"]]
        all_energies = [s[0] for s in pooled]
        all_eff = np.array([s[1] for s in pooled], dtype=float)
        all_types = [s[2] for s in pooled]
        all_sro = np.stack([s[3] for s in pooled], axis=0)
        all_coord = np.stack([s[4] for s in pooled], axis=0)
        all_concs = np.stack([s[5] for s in pooled], axis=0)

        mean_energy = float(np.mean(all_energies))
        heat_capacity = (
            float(np.var(all_eff, ddof=1) / (kB * self.temperature**2))
            if self.nsteps > 0 and self.temperature > 0.0 and all_eff.size >= _MIN_VARIANCE_SAMPLES
            else float("nan")
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            mean_sro = np.nanmean(all_sro, axis=0)
            sro_std = np.nanstd(all_sro, axis=0)
            mean_coord = np.nanmean(all_coord, axis=0)
        mean_concs = np.mean(all_concs, axis=0)

        sel_idx = self._select_frame_index(all_energies, all_sro, all_concs, mean_energy, mean_sro, mean_concs)
        chosen_structure = template.copy()
        for site_idx in mutable_sites:
            idx = int(site_idx)
            chosen_structure[idx] = sp_objects[int(all_types[sel_idx][idx])]

        units_dict = {
            "energy": "eV",
            "mean_energy": "eV",
            "energy_std": "eV",
            "energies": "eV",
            "heat_capacity": "eV/K",
            "temperature": "K",
            "cutoffs": "A",
            "sro": "dimensionless",
            "sro_std": "dimensionless",
            "final_sro": "dimensionless",
            "coordination_numbers": "dimensionless",
            "acceptance_ratio": "dimensionless",
        }
        out: dict[str, Any] = {
            "final_structure": chosen_structure,
            "energy": float(all_energies[sel_idx]),
            "mean_energy": mean_energy,
            "energy_std": (float(np.std(all_energies, ddof=1)) if len(all_energies) >= _MIN_VARIANCE_SAMPLES else 0.0),
            "heat_capacity": heat_capacity,
            "temperature": self.temperature,
            "energies": all_energies,
            "acceptance_ratio": float(np.mean([ch["acceptance_ratio"] for ch in chains])),
            "species": species,
            "cutoffs": resolved_cutoffs,
            "sro": mean_sro,
            "sro_std": sro_std,
            "sro_by_shell": _format_sro_by_shell(mean_sro, species),
            "final_sro": all_sro[sel_idx],
            "coordination_numbers": mean_coord,
            "concentrations": {sp: float(mean_concs[idx]) for idx, sp in enumerate(species)},
        }
        if self.ensemble == "sgc":
            out["mean_sgc_energy"] = float(np.mean(all_eff))
            units_dict["mean_sgc_energy"] = "eV"
        return out, units_dict

    def calc(self, structure: Structure | Atoms | dict[str, Any]) -> dict[str, Any]:
        r"""Run finite-temperature Monte Carlo sampling and compute multi-shell CSRO statistics.

        Args:
            structure: Ordered solid-solution supercell, disordered ``Structure`` with fractional site
                occupancies, ASE ``Atoms``, or an upstream result ``dict`` carrying ``final_structure`` /
                ``structure``.

        Returns:
            Result dict updated with ``final_structure``, ``energy`` (eV of ``final_structure``, relaxed
            if ``relax_structure=True``), rigid-lattice ensemble statistics (``mean_energy``,
            ``energy_std``, ``heat_capacity`` in eV/K per simulation cell — constant-composition
            :math:`C_V` in ``"canonical"`` or constant-:math:`\Delta\mu` :math:`C_{\Delta\mu}` in
            ``"sgc"`` — ``energies``, ``acceptance_ratio``), ``species``, ``cutoffs`` (Å), ``sro``,
            ``sro_std``, ``sro_by_shell``, ``final_sro``, ``coordination_numbers`` (intra-sublattice
            shell neighbor counts), ``concentrations`` (full-cell atomic fractions), optional
            ``mean_sgc_energy`` (eV, :math:`\langle E - \sum_b \mu_b N_b \rangle_T`) and
            ``final_cutoffs`` (Å), plus ``_units``.
        """
        result = super().calc(structure)
        struct_in = to_pmg_structure(result["final_structure"]).copy()
        _, label_to_obj, label_of, norm_name = _build_species_table(struct_in, self._collect_extra_names())

        if self.seed is None:
            init_seed: np.random.SeedSequence | None = None
            chain_seeds: list[np.random.SeedSequence | None] = [None] * self.n_chains
        else:
            spawned = np.random.SeedSequence(self.seed).spawn(self.n_chains + 1)
            init_seed = spawned[0]
            chain_seeds = list(spawned[1:])

        is_disordered = not struct_in.is_ordered
        template, disordered_sublattices = (
            _initialize_disordered(struct_in, np.random.default_rng(init_seed), label_of, label_to_obj)
            if is_disordered
            else (struct_in.copy(), None)
        )

        species, sp_objects, sublattices, raw_groups, mutable_sites, norm_mu = self._resolve_problem(
            template, disordered_sublattices, label_of, norm_name, label_to_obj
        )
        atoms_template = to_ase_atoms(template)
        auto_sub = (
            [sites for sites, _ in sublattices if sites.size > 0]
            if (len(sublattices) > 1 or len(mutable_sites) < len(template)) and any(s.size > 0 for s, _ in sublattices)
            else None
        )
        resolved_cutoffs = (
            self.cutoffs
            if self.cutoffs is not None
            else _auto_detect_cutoffs(atoms_template, self.n_shells, self.shell_tol, sublattices=auto_sub)
        )
        shell_pairs = _build_shell_pairs(atoms_template, resolved_cutoffs)
        sub_shells = _partition_sublattice_shells(len(template), shell_pairs, sublattices)

        base_for_chains = struct_in if is_disordered else template
        chain_args = (
            base_for_chains,
            is_disordered,
            species,
            sp_objects,
            label_of,
            label_to_obj,
            sublattices,
            mutable_sites,
            len(resolved_cutoffs),
            sub_shells,
            norm_mu,
        )
        if self.n_chains == 1:
            chains = [self._run_chain(*chain_args, chain_seeds[0])]
        else:
            cap = _worker_thread_cap(self.n_jobs, {})
            with parallel_config(backend="loky", inner_max_num_threads=cap) if cap else nullcontext():
                chains = list(
                    Parallel(n_jobs=self.n_jobs)(delayed(self._run_chain)(*chain_args, s) for s in chain_seeds)
                )

        out, units_dict = self._summarize_chains(chains, template, mutable_sites, species, sp_objects, resolved_cutoffs)
        result.update(out)

        if self.relax_structure:
            pre_relax = result["final_structure"]
            v_init = float(pre_relax.volume)
            result, relaxed_final = self._check_and_prelax(
                pre_relax,
                result,
                **(self.relax_calc_kwargs or {}),
            )
            relaxed_pmg = to_pmg_structure(relaxed_final).copy()
            for idx, site in enumerate(pre_relax):
                relaxed_pmg[idx] = site.specie
            result["final_structure"] = relaxed_pmg
            scale = (float(relaxed_pmg.volume) / v_init) ** (1.0 / 3.0) if self.cutoffs is None and v_init > 0 else 1.0
            final_cutoffs = tuple(rc * scale for rc in resolved_cutoffs)
            sub_kw = raw_groups if (len(sublattices) > 1 or len(mutable_sites) < len(template)) else None
            post_sro = self.compute_sro(
                relaxed_pmg,
                cutoffs=final_cutoffs,
                species=species,
                sublattice_species=sub_kw,
            )
            result["final_sro"] = post_sro["sro"]
            result["final_cutoffs"] = post_sro["cutoffs"]
            units_dict["final_cutoffs"] = "A"
        result["_units"] = self._merge_units(result, units_dict)
        return result

    def _select_frame_index(
        self,
        energies: list[float],
        all_sro: np.ndarray,
        all_concs: np.ndarray,
        mean_energy: float,
        mean_sro: np.ndarray,
        mean_concs: np.ndarray,
    ) -> int:
        if self.select_structure == "last":
            return len(energies) - 1
        if self.select_structure == "lowest_energy":
            return int(np.argmin(energies))

        best_idx = 0
        best_score = (math.inf, math.inf)
        for idx, e_val in enumerate(energies):
            diff = all_sro[idx] - mean_sro
            valid = ~np.isnan(diff)
            sro_dist_sq = float(np.sum(diff[valid] ** 2)) if np.any(valid) else 0.0
            conc_dist_sq = float(np.sum((all_concs[idx] - mean_concs) ** 2))
            score = (sro_dist_sq + conc_dist_sq, abs(e_val - mean_energy))
            if score < best_score:
                best_score = score
                best_idx = idx
        return best_idx
