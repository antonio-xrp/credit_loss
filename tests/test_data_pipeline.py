"""Pruebas unitarias y de integración para targets, ingesta, splits y CLI."""

from __future__ import annotations

import csv
from pathlib import Path

import polars as pl
import pytest

from credit_loss.cli import main as cli_main
from credit_loss.config import load_config
from credit_loss.data import (
    ALL_RAW_X_COLUMNS,
    MANIFEST_NAME,
    ORIGINATION_COLUMNS,
    ORIGINATION_PARQUET_NAME,
    ROW_ID_COLUMN,
    TARGETS_PARQUET_NAME,
    build_split,
    compute_real_targets,
    prepare_interim_datasets,
    validate_target_invariants,
)


def _sample_raw_row(
    *,
    funded_amnt: int = 10000,
    remaining_princ: float = 0.0,
    paym_rec: float = 4000.0,
    princ_rec: float = 2000.0,
    interest_rec: float = 1000.0,
    late_fees_rec: float = 0.0,
    issue_month: str = "Dec",
    issue_year: int = 2018,
    grade: str = "C2",
) -> dict[str, object]:
    return {
        "funded_amnt": funded_amnt,
        "interest_rate": 13.56,
        "monthly_payment": 339.65,
        "grade": grade,
        "emp_title": "Engineer",
        "emp_length": "5 years",
        "home_ownership_status": "RENT",
        "annual_income": 70000.0,
        "verification_status": "Verified",
        "loan_purpose": "debt_consolidation",
        "addr_state": "NY",
        "dept_paym_income_ratio": 18.5,
        "num_30+_delinq_in_2yrs": 0,
        "num_inq_in_6mths": 1,
        "mths_since_last_delinq": "",
        "num_open_credit_lines": 9,
        "num_derogatory_pub_rec": 0,
        "total_credit_revolving_bal": 8000,
        "used_credit_share": 25.0,
        "tot_num_credit_lines": 20,
        "initial_list_status": "w",
        "remaining_princ_for_tot_amnt_fund": remaining_princ,
        "paym_rec_for_tot_amnt_fund": paym_rec,
        "princ_rec": princ_rec,
        "interest_rec": interest_rec,
        "late_fees_rec": late_fees_rec,
        "num_open_trades_in_6mths": 1,
        "num_installment_acc_op_in_12mths": 1,
        "num_installment_acc_op_in_24mths": 2,
        "mths_since_last_installment_acc_op": 5,
        "num_rev_trades_op_in_12mths": 1,
        "num_rev_trades_op_in_24mths": 3,
        "max_bal_owed": 3000,
        "bal_to_cred_lim": 40,
        "num_inq": 1,
        "num_inq_in_12mths": 2,
        "mths_since_recent_bankcard_delinq": "",
        "mths_since_recent_revol_delinq": "",
        "disbursement_method": "Cash",
        "loan_term_months": 36,
        "issue_date_month": issue_month,
        "issue_date_year": issue_year,
        "region_code": 1,
        "earliest_cr_line_month": "Jan",
        "earliest_cr_line_year": 2008,
    }


def _write_synthetic_dataset(
    root: Path,
    rows: list[dict[str, object]],
    targets: list[int],
) -> tuple[Path, Path, Path]:
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    x_path = raw_dir / "X.csv"
    t_path = raw_dir / "target.csv"
    header = sorted(ALL_RAW_X_COLUMNS)

    with x_path.open("w", encoding="utf-8", newline="") as fx:
        writer = csv.DictWriter(fx, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)

    with t_path.open("w", encoding="utf-8", newline="") as ft:
        writer = csv.writer(ft)
        writer.writerow(["y"])
        for y_val in targets:
            writer.writerow([y_val])

    cfg_path = root / "config.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                "seed: 42",
                "paths:",
                f"  raw_x: {x_path}",
                f"  raw_target: {t_path}",
                f"  interim_dir: {root / 'data' / 'interim'}",
                f"  champion_dir: {root / 'models' / 'champion'}",
                "  mlflow_tracking_uri: sqlite:///mlflow.db",
                "split:",
                "  strategy: stratified",
                "  test_size: 0.25",
                "  sample_size: null",
                "regulatory:",
                "  max_underestimation_rate: 0.10",
                "  require_strict_total_coverage: true",
                "modeling:",
                "  cv_folds: 5",
                "  policy_profile: capital_optimal",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return x_path, t_path, cfg_path


def test_compute_real_targets_option_a_and_edge_cases() -> None:
    df = pl.DataFrame(
        {
            "funded_amnt": [27300.0, 10000.0, 10000.0, 20000.0, 12000.0],
            "issue_date_year": [2018, 2017, 2016, 2018, 2015],
            "issue_date_month": ["Dec", "Jan", "Jun", "Mar", "Oct"],
            "y": [1, 1, 1, 0, 0],
            "remaining_princ_for_tot_amnt_fund": [0.0, 0.0, 0.0, 0.0, 0.0],
            "paym_rec_for_tot_amnt_fund": [6943.35, 11000.0, 12500.0, 23000.0, 13000.0],
            "princ_rec": [1656.38, 10000.0, 1000.0, 20005.0, 12000.0],
            "interest_rec": [1590.99, 1000.0, 500.0, 2995.0, 1000.0],
            "late_fees_rec": [0.0, 0.0, -1e-9, 0.0, 0.0],
        }
    )

    out = compute_real_targets(df)
    validate_target_invariants(out)

    # Caso 0: default con recoveries implícitas (ejemplo real de X.csv).
    assert out["issue_ym"][0] == 201812
    assert out["ead_real"][0] == pytest.approx(25643.62)
    assert out["recoveries_implied"][0] == pytest.approx(3695.98)
    assert out["lgd_real"][0] == pytest.approx((25643.62 - 3695.98) / 25643.62)
    assert out["ecl_real"][0] == pytest.approx(21947.64)

    # Caso 1: y=1 pero EAD == 0 -> sin división por cero.
    assert out["ead_real"][1] == 0.0
    assert out["lgd_real"][1] == 0.0
    assert out["ecl_real"][1] == 0.0

    # Caso 2: y=1 y recoveries > EAD -> LGD acotada a 0.
    assert out["ead_real"][2] == pytest.approx(9000.0)
    assert out["recoveries_implied"][2] == pytest.approx(11000.0)
    assert out["lgd_real"][2] == 0.0
    assert out["ecl_real"][2] == 0.0

    # Caso 3: y=0 y princ_rec > funded_amnt -> EAD acotada a 0 y ECL == 0.
    assert out["ead_real"][3] == 0.0
    assert out["ecl_real"][3] == 0.0

    # Caso 4: y=0 normal -> ECL == 0.
    assert out["ecl_real"][4] == 0.0


def test_prepare_interim_datasets_and_cli_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        _sample_raw_row(
            funded_amnt=10000,
            paym_rec=3500.0,
            princ_rec=1000.0,
            interest_rec=500.0,
            issue_year=2015 + (i % 4),
            issue_month="Jan" if i % 2 == 0 else "Dec",
        )
        for i in range(12)
    ]
    targets = [1 if i < 4 else 0 for i in range(12)]
    _, _, cfg_path = _write_synthetic_dataset(tmp_path, rows, targets)
    config = load_config(cfg_path)

    manifest = prepare_interim_datasets(config, base_dir=tmp_path)
    assert manifest.n_rows == 12
    assert manifest.n_defaults == 4
    # En cada default: EAD=9000, rec=2000 -> ECL=7000; total=28000.
    assert manifest.total_ead_real_defaults == pytest.approx(36000.0)
    assert manifest.total_recoveries_implied_defaults == pytest.approx(8000.0)
    assert manifest.total_ecl_real == pytest.approx(28000.0)

    interim = tmp_path / "data" / "interim"
    orig_df = pl.read_parquet(interim / ORIGINATION_PARQUET_NAME)
    tgt_df = pl.read_parquet(interim / TARGETS_PARQUET_NAME)
    assert orig_df.columns == [ROW_ID_COLUMN, *ORIGINATION_COLUMNS]
    assert orig_df.height == 12
    assert tgt_df.height == 12
    assert (interim / MANIFEST_NAME).is_file()

    # Segunda invocación sin force reutiliza el manifiesto por SHA-256 idéntico.
    cached = prepare_interim_datasets(config, base_dir=tmp_path)
    assert cached == manifest

    # Smoke test del CLI `prepare`.
    cli_main(["prepare", "--config", str(cfg_path)])
    stdout = capsys.readouterr().out
    assert "prepare ok | filas=12 | defaults=4" in stdout
    assert "split (stratified, seed=42)" in stdout


def test_prepare_fails_on_row_count_mismatch(tmp_path: Path) -> None:
    rows = [_sample_raw_row() for _ in range(5)]
    _, _, cfg_path = _write_synthetic_dataset(tmp_path, rows, [0, 1, 0, 1])
    config = load_config(cfg_path)

    with pytest.raises(ValueError, match="Desalineación de filas"):
        prepare_interim_datasets(config, base_dir=tmp_path)


def test_splits_are_deterministic_disjoint_and_respect_strategy() -> None:
    n = 100
    targets = pl.DataFrame(
        {
            ROW_ID_COLUMN: pl.Series(list(range(n)), dtype=pl.UInt32),
            "y": pl.Series([1 if i % 5 == 0 else 0 for i in range(n)], dtype=pl.Int8),
            "issue_ym": pl.Series([201501 + (i // 10) * 100 + (i % 10) for i in range(n)]),
        }
    )

    # 1. Stratified: reproducible con misma seed, cambia con distinta seed y conserva prevalencia.
    s1 = build_split(targets, seed=42, strategy="stratified", test_size=0.2)
    s2 = build_split(targets, seed=42, strategy="stratified", test_size=0.2)
    s3 = build_split(targets, seed=99, strategy="stratified", test_size=0.2)
    assert s1.train_ids.to_list() == s2.train_ids.to_list()
    assert s1.test_ids.to_list() == s2.test_ids.to_list()
    assert s1.test_ids.to_list() != s3.test_ids.to_list()
    assert set(s1.train_ids.to_list()).isdisjoint(set(s1.test_ids.to_list()))
    assert s1.n_train == 80 and s1.n_test == 20

    test_rate = targets.filter(pl.col(ROW_ID_COLUMN).is_in(s1.test_ids.implode()))["y"].mean()
    assert test_rate == pytest.approx(0.20)

    # 2. Random: determinístico y disjunto con sample_size.
    r1 = build_split(targets, seed=7, strategy="random", test_size=0.25, sample_size=40)
    r2 = build_split(targets, seed=7, strategy="random", test_size=0.25, sample_size=40)
    assert r1.train_ids.to_list() == r2.train_ids.to_list()
    assert r1.n_train == 30 and r1.n_test == 10
    assert set(r1.train_ids.to_list()).isdisjoint(set(r1.test_ids.to_list()))

    # 3. Temporal: todo train ocurre antes o en el mismo mes que test.
    t1 = build_split(targets, seed=42, strategy="temporal", test_size=0.2)
    max_train_ym = targets.filter(pl.col(ROW_ID_COLUMN).is_in(t1.train_ids.implode()))[
        "issue_ym"
    ].max()
    min_test_ym = targets.filter(pl.col(ROW_ID_COLUMN).is_in(t1.test_ids.implode()))[
        "issue_ym"
    ].min()
    assert max_train_ym is not None and min_test_ym is not None
    assert max_train_ym <= min_test_ym
    assert t1.n_train == 80 and t1.n_test == 20
