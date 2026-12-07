"""Build HW4's two 16-dimensional embedding tables without network access.

Usage: python make_vectors.py --data-dir data --external external.parquet
Requires numpy, pandas and pyarrow. Inputs may live outside the repository.
"""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


FINAL_FREEZE = "2026-03-02"
DIMENSIONS = 16


def load_inputs(data_dir, external_path):
    companies = pd.read_csv(data_dir / "companies.csv", dtype=str).fillna("")
    managers = pd.read_csv(data_dir / "manager_info.csv", dtype=str)
    holdings = pd.read_csv(data_dir / "holdings.csv", dtype=str)
    filings = pd.read_csv(data_dir / "filings.csv", dtype=str)
    external = pd.read_parquet(external_path)
    return companies, managers, holdings, filings, external


def unit_rows(matrix):
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(matrix, lengths, out=np.zeros_like(matrix), where=lengths > 0)


def standardize(values):
    scale = values.std()
    if scale < 1e-12:
        return np.zeros_like(values)
    return (values - values.mean()) / scale


def report_matrices(companies, managers, holdings, filings, cutoff):
    manager_ids = pd.Index(managers.manager_id)
    stock_ids = pd.Index(companies.stock_id)
    reports = filings[filings.filing_date <= cutoff]
    positions = holdings[holdings.filing_date <= cutoff]
    numerator = np.zeros((len(manager_ids), len(stock_ids)))
    exposure = np.zeros_like(numerator)
    last_seen = np.zeros(len(manager_ids), dtype=bool)
    for lag, quarter in enumerate(sorted(reports.quarter_end.unique(), reverse=True)):
        filed = manager_ids.isin(reports.loc[reports.quarter_end == quarter, "manager_id"])
        trading = (companies.listing_date <= quarter).to_numpy()
        report = positions[positions.quarter_end == quarter]
        report = report[report.manager_id.isin(manager_ids[filed])]
        row = manager_ids.get_indexer(report.manager_id)
        col = stock_ids.get_indexer(report.stock_id)
        present = np.zeros_like(numerator)
        present[row, col] = 1.0
        weight = 0.42 ** lag * np.where(last_seen, 1.0, 1.8)
        numerator += present * weight[:, None]
        exposure += (filed * weight)[:, None] * trading[None, :]
        last_seen |= filed
    rates = np.divide(numerator, exposure, out=np.zeros_like(numerator), where=exposure > 0)
    return rates, exposure > 0


def industry_vectors(companies, external, cutoff, as_cold, known, stock_factors, counts, transfer):
    source = companies[["stock_id", "listing_date"]].merge(external, on="stock_id", how="left")
    eligible = np.where(as_cold, source.listing_date, cutoff)
    valid = source[source.filed.notna() & (source.filed < eligible)]
    industry_by_id = (valid.sort_values(["filed", "accession"])
                      .drop_duplicates("stock_id", keep="last").set_index("stock_id").sic)
    sics = companies.stock_id.map(industry_by_id).fillna("").tolist()
    known_codes = np.array(sics)[known]
    has_sic = (known_codes != "") & (known_codes != "0000")
    divisions = np.array([sic_division(sic) for sic in known_codes])
    reliability = counts[known] / (counts[known] + 12)
    known_factors = stock_factors[known]
    estimates = np.zeros_like(stock_factors)
    for stock in np.flatnonzero(~known):
        code = sics[stock]
        if not code:
            continue
        three_digits = np.char.startswith(known_codes, code[:3])
        two_digits = np.char.startswith(known_codes, code[:2])
        weights = reliability * (
            12 * (known_codes == code) + 5 * three_digits + 3 * two_digits
            + .65 * (divisions == sic_division(code)) * has_sic
        )
        estimates[stock] = (weights @ known_factors) / (weights.sum() + transfer)
    return estimates


def sic_division(code):
    first_two = int(code[:2]) if code else 0
    return int(np.searchsorted([9, 14, 17, 39, 49, 51, 59, 67, 89, 99], first_two))


def embed(companies, managers, holdings, filings, external, cutoff,
          cold_ids=(), bias=2.6, ipo_mix=.75, transfer=5.0, industry_weight=1.0, residual=.85):
    rates, observed = report_matrices(companies, managers, holdings, filings, cutoff)
    established = (companies.status == "established").to_numpy()
    cold = companies.stock_id.isin(cold_ids).to_numpy()
    counts = (rates > 0).sum(axis=0)
    known = (counts >= 3) & ~cold
    baseline = rates[:, established].sum(axis=1)
    breadth = standardize(np.log1p(baseline))
    breadth_multiplier = (baseline + 10) / (baseline.mean() + 10)
    average = rates.sum(axis=0) / np.maximum(observed.sum(axis=0), 1)
    expected = np.minimum(breadth_multiplier[:, None] * average, .95)
    centered = np.where(observed, rates - residual * expected, 0.0)
    reliability = np.sqrt(counts[known] / (counts[known] + 8))
    matrix = centered[:, known] * reliability

    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    rank = DIMENSIONS - 2
    # Fix the orientation of each axis by its largest-magnitude stock loading.
    pivots = np.argmax(np.abs(right[:rank]), axis=1)
    signs = np.sign(right[np.arange(rank), pivots])
    spectral_scale = np.sqrt(singular[:rank]) * signs
    manager_factors = left[:, :rank] * spectral_scale
    stock_factors = np.zeros((len(companies), rank))
    stock_factors[known] = unit_rows(right[:rank].T * spectral_scale)

    # Estimate a manager-wide appetite for IPOs from already reported listings.
    previous_ipos = ~established & ~cold & (counts > 0)
    actual = (rates[:, previous_ipos] > 0).sum(axis=1)
    prior_expected = (observed[:, previous_ipos] * (rates[:, previous_ipos] > 0).mean(axis=0)).sum(axis=1)
    if previous_ipos.any():
        ipo_appetite = standardize(np.log((actual + 1) / (prior_expected + 1)))
    else:
        ipo_appetite = np.zeros(len(managers))
    prior = standardize(-.55 * breadth + ipo_mix * ipo_appetite)
    prior = np.clip(prior, -2.5, 2.5)

    estimates = industry_vectors(companies, external, cutoff, cold, known, stock_factors, counts, transfer)
    stock_factors[~known] = industry_weight * estimates[~known]
    rms = np.sqrt(np.mean(np.sum(manager_factors ** 2, axis=1)))
    manager_prior = prior * rms * bias / np.sqrt(rank)
    stock_prior = (~known).astype(float)
    managers_active = np.column_stack([manager_factors, manager_prior])
    radius = np.linalg.norm(managers_active, axis=1).max() * 1.001
    padding = np.sqrt(np.maximum(radius ** 2 - (managers_active ** 2).sum(axis=1), 0))
    manager_vectors = unit_rows(np.column_stack([managers_active, padding]))
    stock_vectors = unit_rows(np.column_stack([stock_factors, stock_prior, np.zeros(len(companies))]))
    return stock_vectors, manager_vectors


def write_table(path, ids, vectors):
    columns = [f"d{index}" for index in range(1, DIMENSIONS + 1)]
    table = pd.DataFrame(vectors, columns=columns)
    table.insert(0, ids.name, ids)
    table.to_csv(path, index=False, float_format="%.10f", lineterminator="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--external", type=Path, default=Path("external.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    inputs = load_inputs(args.data_dir, args.external)
    companies, managers, *_ = inputs
    cold_ids = companies.loc[companies.status == "ipo_2026", "stock_id"]
    stock_vectors, manager_vectors = embed(*inputs, FINAL_FREEZE, cold_ids=cold_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_table(args.output_dir / "stocks.csv", companies.stock_id, stock_vectors)
    write_table(args.output_dir / "managers.csv", managers.manager_id, manager_vectors)


if __name__ == "__main__":
    main()
