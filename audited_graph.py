"""Claim preprocessing and typed graph construction for the audited CCHAN."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack


PATIENT = "个人编码"
HOSPITAL = "医院编码"
DIAGNOSIS = "出院诊断病种名称"
LABEL = "欺诈状态"
AMOUNT = "总审批金额"
KEYS = [PATIENT, HOSPITAL, DIAGNOSIS]
COMPONENTS = {"HD": ("H", "D"), "PH": ("P", "H"), "PD": ("P", "D"), "PP": ("P", "P")}
PATH_GROUPS = {
    "direct": (("P", "H", "P"), ("P", "D", "P"), ("P", "HD", "P")),
    "group": (("PP", "H", "PP"), ("PP", "D", "PP"), ("PH", "D", "PH")),
    "enhanced": (("D", "P", "D"), ("D", "PH", "D"), ("H", "P", "H"), ("H", "PD", "H")),
}
PATHS = tuple(path for group in PATH_GROUPS.values() for path in group)


def clean_keys(frame):
    frame = frame.copy()
    for key in KEYS:
        frame[key] = frame[key].astype("string").str.strip().replace("", pd.NA)
    return frame.dropna(subset=KEYS)


def expand_diagnoses(frame, separator=";"):
    expanded = frame.assign(**{DIAGNOSIS: frame[DIAGNOSIS].str.split(separator, regex=True)})
    expanded = expanded.explode(DIAGNOSIS)
    expanded[DIAGNOSIS] = expanded[DIAGNOSIS].str.strip()
    return expanded.dropna(subset=[DIAGNOSIS]).loc[lambda x: x[DIAGNOSIS].ne("")]


def prepare_attributes(source, destination, candidates):
    """Create private graph input files. No labels are used for attribute aggregation."""
    destination.mkdir(parents=True, exist_ok=True)
    chunks = pd.read_csv(source / "df_train.csv", usecols=KEYS + candidates,
                         dtype={key: "string" for key in KEYS}, chunksize=50_000)
    raw_rows = complete_rows = 0
    valid = pd.Series(0, index=candidates)
    minima = pd.Series(np.inf, index=candidates)
    maxima = pd.Series(-np.inf, index=candidates)
    hospitals, diagnoses, keys = [], [], []
    for raw in chunks:
        clean = clean_keys(raw).reset_index(drop=True)
        raw_rows += len(raw)
        if clean.empty:
            continue
        complete_rows += len(clean)
        numeric = clean[candidates].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        valid += numeric.notna().sum()
        numeric = numeric.fillna(0)
        minima = np.minimum(minima, numeric.min())
        maxima = np.maximum(maxima, numeric.max())
        attributes = clean[KEYS].join(numeric)
        hospitals.append(attributes.groupby(HOSPITAL, sort=False)[candidates].sum())
        diagnoses.append(expand_diagnoses(attributes).groupby(DIAGNOSIS, sort=False)[candidates].sum())
        keys.append(clean[KEYS].drop_duplicates())
    if not complete_rows:
        raise ValueError("No claim rows have complete keys")
    coverage = valid / complete_rows
    selected = [col for col in candidates if coverage[col] >= 0.99]
    if not selected:
        raise ValueError("No claim attributes meet the paper's 99% coverage criterion")
    notebook_nonconstant = minima.lt(maxima)
    hospital = pd.concat(hospitals).groupby(level=0, sort=True)[selected].sum()
    diagnosis = pd.concat(diagnoses).groupby(level=0, sort=True)[selected].sum()
    hospital.to_csv(destination / "hospital_attributes.csv")
    diagnosis.to_csv(destination / "disease_attributes.csv")
    pd.concat(keys, ignore_index=True).drop_duplicates().to_csv(destination / "audited_claim_keys.csv.gz", index=False)
    return {
        "raw_rows": raw_rows, "complete_key_rows": complete_rows,
        "dropped_missing_key_rows": raw_rows - complete_rows,
        "hospital_attributes": len(hospital), "disease_attributes": len(diagnosis),
        "paper_coverage_columns": selected,
        "notebook_nonconstant_columns": notebook_nonconstant[notebook_nonconstant].index.tolist(),
        "coverage": coverage.to_dict(),
    }


@dataclass
class Graph:
    features: dict
    edges: dict
    pairs: dict
    audit: dict

    @property
    def sizes(self):
        return {**{k: len(v) for k, v in self.features.items()},
                **{k: len(v) for k, v in self.pairs.items()}}


def pair_rows(frame, columns):
    return frame[list(columns)].drop_duplicates().sort_values(list(columns)).to_numpy(dtype=np.int64)


def incidence(pairs, size):
    return csr_matrix((np.ones(len(pairs), dtype=np.int32), (pairs[:, 0], pairs[:, 1])), shape=size)


def eligible_pairs_count(hospital, disease, block_size=128):
    """Count the union of matching pairs with bounded sparse row blocks."""
    context = hstack((hospital, disease), format="csr")
    transpose = context.T.tocsr()
    directed = diagonal = 0
    for start in range(0, context.shape[0], block_size):
        block = context[start:start + block_size] @ transpose
        directed += block.nnz
        diagonal += np.count_nonzero(block[np.arange(block.shape[0]), start + np.arange(block.shape[0])])
    return (directed - diagonal) // 2


def sample_patient_pairs(memberships, per_member, seed):
    """Sample pair ranks uniformly inside each shared context, without creating its clique."""
    if per_member is not None and per_member < 1:
        raise ValueError("PP budget must be positive")
    rng = np.random.default_rng(seed)
    pieces = []
    for matrix in memberships:
        contexts = matrix.tocsc()
        for index in range(contexts.shape[1]):
            members = np.sort(contexts.indices[contexts.indptr[index]:contexts.indptr[index + 1]])
            size = len(members)
            total = size * (size - 1) // 2
            if total == 0:
                continue
            budget = total if per_member is None else min(total, per_member * size)
            ranks = np.arange(total) if budget == total else rng.choice(total, size=budget, replace=False)
            starts = np.arange(size, dtype=np.int64)
            starts = starts * (2 * size - starts - 1) // 2
            first = np.searchsorted(starts, ranks, side="right") - 1
            second = first + 1 + ranks - starts[first]
            pieces.append(np.column_stack((members[first], members[second])))
    return np.unique(np.concatenate(pieces), axis=0) if pieces else np.empty((0, 2), dtype=np.int64)


def build_graph(patients, claims, hospital, disease, pp_per_member=2, seed=42, count_pp=False, base_only=False):
    """Build paper event coupling, common-neighbor links and bidirectional readout edges."""
    clean = clean_keys(claims)
    expanded = expand_diagnoses(clean)
    indexes = {k: pd.Index(f.index) for k, f in {"P": patients, "H": hospital, "D": disease}.items()}
    if not all(index.is_unique for index in indexes.values()):
        raise ValueError("Non-unique base node IDs")
    mapped = pd.DataFrame({node: indexes[node].get_indexer(expanded[col])
                           for node, col in zip(("P", "H", "D"), KEYS)})
    if mapped[["H", "D"]].lt(0).any().any():
        raise ValueError("Claim hospital or disease is absent from attribute tables")
    events = mapped.loc[mapped["P"].ge(0)].drop_duplicates()
    edges = {}
    pairs = {}

    def connect(left, right, records):
        edge = np.asarray(records, dtype=np.int64).reshape(-1, 2).T.copy()
        edges[left, right] = edge
        edges[right, left] = edge[::-1].copy()

    ph = pair_rows(events, ("P", "H"))
    pd_edges = pair_rows(events, ("P", "D"))
    hd = pair_rows(mapped, ("H", "D"))
    connect("P", "H", ph)
    connect("P", "D", pd_edges)
    connect("H", "D", hd)
    features = {k: f.to_numpy(dtype=np.float32) for k, f in {"P": patients, "H": hospital, "D": disease}.items()}
    if base_only:
        return Graph(features, edges, {}, {"event_triples": len(events)})

    # HD connects only to patients observed with the same hospital and diagnosis.
    # PH/PD follow Eq. (2) and the common-neighbor rule in section 3.1.
    pairs["HD"] = pair_rows(events, ("H", "D"))
    pairs["PH"] = ph
    pairs["PD"] = pd_edges
    for kind, columns, remote in [("HD", ("H", "D"), "P"),
                                  ("PH", ("P", "H"), "D"),
                                  ("PD", ("P", "D"), "H")]:
        lookup = pd.DataFrame(pairs[kind], columns=list(columns)).assign(coupled=np.arange(len(pairs[kind])))
        if kind == "HD":
            joined = lookup.merge(events, on=list(columns))
        elif kind == "PH":
            joined = lookup.merge(pd.DataFrame(pd_edges, columns=["P", "D"]), on="P")
            joined = joined.merge(pd.DataFrame(hd, columns=["H", "D"]), on=["H", "D"])
        else:
            joined = lookup.merge(pd.DataFrame(ph, columns=["P", "H"]), on="P")
            joined = joined.merge(pd.DataFrame(hd, columns=["H", "D"]), on=["H", "D"])
        connect(kind, remote, pair_rows(joined, ("coupled", remote)))
        if kind != "HD":
            connect(kind, "P", np.column_stack((lookup["coupled"], lookup["P"])))

    h_members = incidence(ph, (len(patients), len(hospital)))
    d_members = incidence(pd_edges, (len(patients), len(disease)))
    pairs["PP"] = sample_patient_pairs((h_members, d_members), pp_per_member, seed)
    first, second = pairs["PP"].T
    index = np.arange(len(first), dtype=np.int64)
    connect("PP", "P", np.column_stack((np.repeat(index, 2), pairs["PP"].reshape(-1))))
    for kind, membership in [("H", h_members), ("D", d_members)]:
        shared = membership[first].multiply(membership[second]).tocoo()
        connect("PP", kind, np.column_stack((shared.row, shared.col)))
    h_degree = np.asarray(h_members.getnnz(axis=1))
    d_degree = np.asarray(d_members.getnnz(axis=1))
    audit = {
        "event_triples": len(events), "unmapped_patient_triples": int(mapped["P"].lt(0).sum()),
        "both_separator_diseases": int(expand_diagnoses(clean, r"[;；]")[DIAGNOSIS].nunique()),
        "patients_without_complete_event": int((h_degree == 0).sum()),
        "event_only_ph_to_d_edges": len(events), "event_only_pd_to_h_edges": len(events),
        "notebook_patient_history_hd_nodes": int(h_degree @ d_degree),
        "notebook_ph_to_d_edges": int(h_degree @ d_degree),
        "notebook_pd_to_h_edges": int(h_degree @ d_degree),
        "all_unordered_pp_candidates": len(patients) * (len(patients) - 1) // 2,
        "pp_eligible_before_sampling": eligible_pairs_count(h_members, d_members) if count_pp else None,
        "materialized_pp": len(first), "pp_budget_per_context_member": pp_per_member,
    }
    return Graph(features, edges, pairs, audit)


def load_audited_inputs(root: Path, base_only=False):
    patients = pd.read_csv(root / "finalfeatures.csv", dtype={PATIENT: "string"})
    labels = pd.read_csv(root / "df_train_id3.csv", dtype={PATIENT: "string"})[[PATIENT, LABEL]]
    for frame in (patients, labels):
        frame[PATIENT] = frame[PATIENT].str.strip()
        if frame[PATIENT].isna().any() or frame[PATIENT].eq("").any():
            raise ValueError("Missing patient ID")
    patients = patients.set_index(PATIENT)
    labels = labels.set_index(PATIENT)[LABEL]
    if (not patients.index.is_unique or not labels.index.is_unique
            or not patients.index.sort_values().equals(labels.index.sort_values()) or set(labels) != {0, 1}):
        raise ValueError("Feature and label IDs differ or labels are invalid")
    patients = patients.reindex(labels.index)
    if LABEL in patients and not patients[LABEL].eq(labels).all():
        raise ValueError("Label sources disagree")
    amount = pd.to_numeric(patients[AMOUNT], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(amount).all() or (amount < 0).any() or amount.max() > 1.000001:
        raise ValueError("Expected nonnegative normalized approval amounts in [0, 1]")
    patient_features = patients.drop(columns=LABEL, errors="ignore").apply(pd.to_numeric, errors="raise")
    patient_features = patient_features.replace([np.inf, -np.inf], np.nan).fillna(0)
    hospital = pd.read_csv(root / "hospital_attributes.csv", dtype={HOSPITAL: "string"}).set_index(HOSPITAL)
    disease = pd.read_csv(root / "disease_attributes.csv", dtype={DIAGNOSIS: "string"}).set_index(DIAGNOSIS)
    if not hospital.columns.equals(disease.columns):
        raise ValueError("Hospital and diagnosis attribute schemas differ")
    keys = root / "audited_claim_keys.csv.gz"
    if not keys.exists():
        keys = root / "audited_claim_keys.csv"
    claims = pd.read_csv(keys, dtype="string")
    graph = build_graph(patient_features, claims, hospital, disease, count_pp=not base_only, base_only=base_only)
    return graph, labels.to_numpy(), amount
