"""Pruebas de contrato HTTP, anti-leakage, seguridad financiera y aislamiento sin MLflow."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from credit_loss.api import ChampionPredictor, create_app
from credit_loss.cli import _build_parser, _run_serve
from credit_loss.config import (
    ApiConfig,
    AppConfig,
    CalibrationConfig,
    HistGBDTModelConfig,
    LinearModelConfig,
    ModelingConfig,
    PathsConfig,
    RegistryConfig,
    RegulatoryConfig,
    SplitConfig,
)
from credit_loss.data.schema import LEAKAGE_COLUMNS, ORIGINATION_COLUMNS, OriginationLoan
from credit_loss.evaluation import evaluate_predictions
from credit_loss.modeling import ECLSystem
from credit_loss.registry.bundle import (
    MANIFEST_FILENAME,
    PD_MODEL_FILENAME,
    BundleIntegrityError,
    build_smoke_origination_loans,
    export_champion_bundle,
    load_champion_bundle,
)


def _api_test_config(tmp_path: Path, *, max_batch_size: int = 10_000) -> AppConfig:
    return AppConfig(
        seed=42,
        paths=PathsConfig(
            raw_x=tmp_path / "X.csv",
            raw_target=tmp_path / "target.csv",
            interim_dir=tmp_path / "interim",
            champion_dir=tmp_path / "models" / "champion",
            mlflow_tracking_uri="sqlite:///mlflow.db",
        ),
        split=SplitConfig(strategy="stratified", test_size=0.25, sample_size=None),
        regulatory=RegulatoryConfig(
            max_underestimation_rate=0.10,
            require_strict_total_coverage=True,
        ),
        modeling=ModelingConfig(
            cv_folds=3,
            policy_profile="capital_optimal",
            model_family="hist_gbdt",
            include_issue_year=True,
            linear=LinearModelConfig(pd_c=1.0, pd_max_iter=150, ridge_alpha=10.0),
            hist_gbdt=HistGBDTModelConfig(
                max_iter=15,
                learning_rate=0.1,
                max_leaf_nodes=15,
                min_samples_leaf=5,
                l2_regularization=1.0,
                early_stopping=False,
            ),
            calibration=CalibrationConfig(
                target_underestimation_rate=0.07,
                min_coverage_ratio=1.05,
                beta_grid=(1.15, 1.35, 1.50),
                smooth_ramp_delta=0.03,
                cap_to_funded_amnt=True,
            ),
        ),
        registry=RegistryConfig(
            experiment_name="test_api_exp",
            registered_model_name="credit_loss_ecl",
            champion_alias="champion",
            artifact_root=tmp_path / "mlruns",
            require_oof_and_test_pass=True,
        ),
        api=ApiConfig(
            host="127.0.0.1",
            port=8000,
            max_batch_size=max_batch_size,
            verify_checksums_on_startup=True,
        ),
    )


@pytest.fixture(scope="module")
def exported_bundle_dir(
    tmp_path_factory: pytest.TempPathFactory,
    synthetic_ecl_dataset_factory: Any,
) -> tuple[Path, AppConfig]:
    """Exporta un único bundle PASS sintético reutilizado por la suite API."""
    root = tmp_path_factory.mktemp("api_bundle")
    config = _api_test_config(root)

    x_df, y_df, _ = synthetic_ecl_dataset_factory(n=260, seed=42)
    x_train, x_test = x_df[:190], x_df[190:]
    y_train, y_test = y_df[:190], y_df[190:]
    system = ECLSystem(seed=config.seed, modeling=config.modeling)
    oof_preds = system.fit_with_oof(x_train, y_train)
    test_preds = system.predict(x_test)
    oof_report = evaluate_predictions(y_train, oof_preds, config.regulatory)
    test_report = evaluate_predictions(y_test, test_preds, config.regulatory)

    bundle_dir = config.paths.champion_dir
    export_champion_bundle(
        system=system,
        config=config,
        oof_report=oof_report,
        test_report=test_report,
        output_dir=bundle_dir,
        mlflow_run_id="run-api-test-001",
        registered_model_name="credit_loss_ecl",
        model_version="7",
        alias="champion",
        sample_frame=x_test,
        base_dir=root,
    )
    return bundle_dir, config


def _smoke_payloads() -> list[dict[str, Any]]:
    return [loan.model_dump(by_alias=True) for loan in build_smoke_origination_loans()]


def test_health_and_model_info_endpoints(exported_bundle_dir: tuple[Path, AppConfig]) -> None:
    bundle_dir, config = exported_bundle_dir
    app = create_app(config, bundle_dir=bundle_dir)

    with TestClient(app) as client:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        health = health_res.json()
        assert health["status"] == "ok"
        assert health["bundle_loaded"] is True
        assert health["gate_status"] == "PASS"
        assert health["registered_model_name"] == "credit_loss_ecl"
        assert health["model_version"] == "7"
        assert health["alias"] == "champion"
        assert health["policy_profile"] == "capital_optimal"
        assert health["model_family"] == "hist_gbdt"

        info_res = client.get("/model/info")
        assert info_res.status_code == 200
        info = info_res.json()
        assert info["gate_status"] == "PASS"
        assert info["mlflow_run_id"] == "run-api-test-001"
        assert info["model_version"] == "7"
        assert info["verified_artifacts"] == 6
        assert info["n_origination_features"] == 39
        assert info["origination_columns"] == list(ORIGINATION_COLUMNS)
        assert set(info["forbidden_columns"]) == set(LEAKAGE_COLUMNS)
        assert info["max_batch_size"] == 10_000
        assert info["financial_bounds"]["ecl_cap_to_funded_amnt"] is True
        assert "ecl_estimated_total" in info["test_metrics"]


def test_predict_single_standard_alias_and_edge_cases_with_exact_parity(
    exported_bundle_dir: tuple[Path, AppConfig],
) -> None:
    bundle_dir, config = exported_bundle_dir
    bundle = load_champion_bundle(bundle_dir, verify_checksums=True)
    standard, unseen = _smoke_payloads()

    decimal_edge = dict(unseen)
    decimal_edge["funded_amnt"] = 15_000.5
    decimal_edge["num_open_credit_lines"] = 40_000  # > Int16 max (32767)

    tiny_decimal = dict(standard)
    tiny_decimal["funded_amnt"] = 0.5  # > 0.0, no debe truncarse a 0

    python_name_payload = dict(standard)
    python_name_payload["num_30_plus_delinq_in_2yrs"] = python_name_payload.pop(
        "num_30+_delinq_in_2yrs"
    )

    test_cases = [standard, unseen, decimal_edge, tiny_decimal]
    expected_loans = [OriginationLoan.model_validate(p) for p in test_cases]
    expected_preds = bundle.predict_loans(expected_loans)

    app = create_app(config, bundle_dir=bundle_dir)
    with TestClient(app) as client:
        for idx, payload in enumerate(test_cases):
            res = client.post("/predict", json=payload)
            assert res.status_code == 200, res.text
            body = res.json()
            funded = float(payload["funded_amnt"])

            assert body["funded_amnt"] == pytest.approx(funded, abs=1e-12)
            assert 0.0 <= body["pd"] <= 1.0
            assert 0.0 <= body["ccf"] <= 1.0
            assert 0.0 <= body["lgd"] <= 1.0
            assert 0.0 <= body["ead"] <= funded + 1e-9
            assert 0.0 <= body["ecl_conservative"] <= funded + 1e-9
            assert body["ecl_raw"] == pytest.approx(
                body["pd"] * body["lgd"] * body["ead"], abs=1e-9
            )

            assert body["pd"] == pytest.approx(float(expected_preds.pd[idx]), abs=1e-12)
            assert body["ccf"] == pytest.approx(float(expected_preds.ccf[idx]), abs=1e-12)
            assert body["ead"] == pytest.approx(float(expected_preds.ead[idx]), abs=1e-12)
            assert body["lgd"] == pytest.approx(float(expected_preds.lgd[idx]), abs=1e-12)
            assert body["ecl_raw"] == pytest.approx(float(expected_preds.ecl_raw[idx]), abs=1e-12)
            assert body["ecl_conservative"] == pytest.approx(
                float(expected_preds.ecl_conservative[idx]), abs=1e-12
            )
            assert body["model_version"] == "7"
            assert body["alias"] == "champion"

        # Verifica que el nombre Python alternativo entrega predicción idéntica al alias CSV.
        res_alias = client.post("/predict", json=standard).json()
        res_py = client.post("/predict", json=python_name_payload).json()
        assert res_py == res_alias


@pytest.mark.parametrize("forbidden_col", sorted(LEAKAGE_COLUMNS))
def test_predict_rejects_every_leakage_column_with_422(
    exported_bundle_dir: tuple[Path, AppConfig],
    forbidden_col: str,
) -> None:
    bundle_dir, config = exported_bundle_dir
    payload = _smoke_payloads()[0]
    payload[forbidden_col] = "B2" if forbidden_col == "grade" else 1.0

    with TestClient(create_app(config, bundle_dir=bundle_dir)) as client:
        res = client.post("/predict", json=payload)
        assert res.status_code == 422


def test_predict_rejects_invalid_domain_extra_missing_and_non_finite(
    exported_bundle_dir: tuple[Path, AppConfig],
) -> None:
    bundle_dir, config = exported_bundle_dir
    base = _smoke_payloads()[0]

    # Valida rechazo de NaN/Inf directamente en el contrato Pydantic.
    for bad_float in (float("nan"), float("inf"), float("-inf")):
        bad_payload = dict(base, dept_paym_income_ratio=bad_float)
        with pytest.raises(ValidationError):
            OriginationLoan.model_validate(bad_payload)

    invalid_cases: list[dict[str, Any]] = [
        {**base, "unexpected_field": 123},
        {**base, "funded_amnt": 0.0},
        {**base, "funded_amnt": -5000.0},
        {**base, "loan_term_months": 0},
        {**base, "issue_date_month": "Smarch"},
        {k: v for k, v in base.items() if k != "funded_amnt"},
    ]

    with TestClient(create_app(config, bundle_dir=bundle_dir)) as client:
        for bad in invalid_cases:
            res = client.post("/predict", json=bad)
            assert res.status_code == 422

        # Rechaza JSON crudo con NaN/Infinity (no estándar pero aceptado por algunos clientes).
        raw_nan = json.dumps(base).replace("16.4", "NaN")
        res_nan = client.post(
            "/predict", content=raw_nan, headers={"Content-Type": "application/json"}
        )
        assert res_nan.status_code == 422


def test_predict_batch_parity_aggregates_and_limits(
    exported_bundle_dir: tuple[Path, AppConfig],
) -> None:
    bundle_dir, config = exported_bundle_dir
    standard, unseen = _smoke_payloads()
    decimal_loan = dict(standard, funded_amnt=12_345.75)
    payloads = [standard, unseen, decimal_loan]

    with TestClient(create_app(config, bundle_dir=bundle_dir)) as client:
        batch_res = client.post("/predict/batch", json={"loans": payloads})
        assert batch_res.status_code == 200, batch_res.text
        batch = batch_res.json()

        assert batch["n_loans"] == 3
        assert len(batch["predictions"]) == 3
        assert batch["portfolio_funded_amnt_total"] == pytest.approx(
            sum(p["funded_amnt"] for p in batch["predictions"]), abs=1e-9
        )
        assert batch["portfolio_ecl_raw_total"] == pytest.approx(
            sum(p["ecl_raw"] for p in batch["predictions"]), abs=1e-9
        )
        assert batch["portfolio_ecl_total"] == pytest.approx(
            sum(p["ecl_conservative"] for p in batch["predictions"]), abs=1e-9
        )

        # Paridad exacta entre /predict/batch y llamadas individuales /predict.
        for idx, loan_payload in enumerate(payloads):
            single = client.post("/predict", json=loan_payload).json()
            item = batch["predictions"][idx]
            for field in ("funded_amnt", "pd", "ccf", "ead", "lgd", "ecl_raw", "ecl_conservative"):
                assert item[field] == pytest.approx(single[field], abs=1e-12)

        # Rechaza lote vacío y lote con columna prohibida embebida.
        assert client.post("/predict/batch", json={"loans": []}).status_code == 422
        poisoned = [standard, {**unseen, "grade": "C"}]
        assert client.post("/predict/batch", json={"loans": poisoned}).status_code == 422

    # Verifica rechazo 422 al exceder api.max_batch_size configurable.
    small_cfg = config.model_copy(
        update={"api": config.api.model_copy(update={"max_batch_size": 2})}
    )
    with TestClient(create_app(small_cfg, bundle_dir=bundle_dir)) as client:
        res_exceed = client.post("/predict/batch", json={"loans": payloads})
        assert res_exceed.status_code == 422
        assert "máximo permitido (2)" in res_exceed.json()["detail"]


def test_fail_fast_startup_on_missing_corrupt_or_disqualified_bundle(
    tmp_path: Path,
    exported_bundle_dir: tuple[Path, AppConfig],
) -> None:
    import shutil

    bundle_dir, config = exported_bundle_dir

    # 1. Directorio inexistente.
    missing_app = create_app(config, bundle_dir=tmp_path / "does_not_exist")
    with pytest.raises(BundleIntegrityError), TestClient(missing_app):
        pass

    # 2. Artefacto corrompido (SHA-256 inválido).
    corrupt_dir = tmp_path / "corrupt_bundle"
    shutil.copytree(bundle_dir, corrupt_dir)
    (corrupt_dir / PD_MODEL_FILENAME).write_bytes(b"corrupted-bytes")
    corrupt_app = create_app(config, bundle_dir=corrupt_dir)
    with pytest.raises(BundleIntegrityError, match="SHA-256"), TestClient(corrupt_app):
        pass

    # 3. Manifiesto alterado a DISQUALIFIED.
    disq_dir = tmp_path / "disqualified_bundle"
    shutil.copytree(bundle_dir, disq_dir)
    manifest_path = disq_dir / MANIFEST_FILENAME
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["gate_status"] = "DISQUALIFIED"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    disq_app = create_app(config, bundle_dir=disq_dir)
    with pytest.raises(BundleIntegrityError, match="Manifiesto inválido"), TestClient(disq_app):
        pass


def test_endpoints_return_503_when_predictor_not_initialized(
    exported_bundle_dir: tuple[Path, AppConfig],
) -> None:
    bundle_dir, config = exported_bundle_dir
    app = create_app(config, bundle_dir=bundle_dir)
    # Sin entrar en el context manager (sin lifespan), app.state.predictor es None.
    client = TestClient(app)
    payload = _smoke_payloads()[0]

    assert client.get("/health").status_code == 503
    assert client.get("/model/info").status_code == 503
    assert client.post("/predict", json=payload).status_code == 503
    assert client.post("/predict/batch", json={"loans": [payload]}).status_code == 503


def test_api_runtime_never_imports_mlflow_in_clean_subprocess(
    exported_bundle_dir: tuple[Path, AppConfig],
) -> None:
    bundle_dir, _ = exported_bundle_dir
    code = "\n".join(
        [
            "import sys",
            "from pathlib import Path",
            "from fastapi.testclient import TestClient",
            "from credit_loss.api import create_app",
            "from credit_loss.registry.bundle import build_smoke_origination_loans",
            f"app = create_app(bundle_dir=Path({str(bundle_dir)!r}))",
            "payloads = [l.model_dump(by_alias=True) for l in build_smoke_origination_loans()]",
            "with TestClient(app) as client:",
            "    assert client.get('/health').status_code == 200",
            "    assert client.get('/model/info').status_code == 200",
            "    assert client.post('/predict', json=payloads[0]).status_code == 200",
            "    assert client.post('/predict/batch', json={'loans': payloads}).status_code == 200",
            "assert 'mlflow' not in sys.modules, 'mlflow fue importado en runtime de la API'",
            "print('CLEAN_API_OK')",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "CLEAN_API_OK" in proc.stdout


def test_cli_serve_parser_and_fail_fast_on_missing_bundle(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = _build_parser()
    args = parser.parse_args(
        ["serve", "--host", "0.0.0.0", "--port", "9001", "--bundle-dir", str(tmp_path / "b")]
    )
    assert args.command == "serve"
    assert args.host == "0.0.0.0"
    assert args.port == 9001
    assert args.bundle_dir == tmp_path / "b"

    cfg = _api_test_config(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        _run_serve(cfg, host=None, port=None, bundle_dir=tmp_path / "missing_bundle")
    assert exc_info.value.code == 2
    assert "ERROR DE INTEGRIDAD DEL BUNDLE" in capsys.readouterr().err


def test_predictor_rejects_invalid_max_batch_size(
    exported_bundle_dir: tuple[Path, AppConfig],
) -> None:
    bundle_dir, _ = exported_bundle_dir
    bundle = load_champion_bundle(bundle_dir, verify_checksums=True)
    with pytest.raises(ValueError, match="max_batch_size"):
        ChampionPredictor(bundle, max_batch_size=0)
