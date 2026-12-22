"""End-to-end test for runner.run_all and CLI entrypoint."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from main import build_parser, main as cli_main
from runner import run_all


def test_end_to_end_run_all_with_optional_blocks(
    synthetic_retailrocket_raw_dir: Path, tmp_path: Path, fast_pipeline_config: dict
) -> None:
    cfg_path = tmp_path / "fast_config.json"
    cfg_path.write_text(json.dumps(fast_pipeline_config), encoding="utf-8")
    processed_root = tmp_path / "processed_e2e"

    result = run_all(
        raw_dir=synthetic_retailrocket_raw_dir,
        processed_root=processed_root,
        run_id="e2e_run",
        config_path=cfg_path,
        device="cpu",
        with_sensitivity=True,
        skip_plot=False,
    )
    reports_dir = Path(result["reports_dir"])
    assert (reports_dir / "report_config.json").is_file()
    assert (reports_dir / "pipeline_execution_log.json").is_file()
    assert (reports_dir / "paired_model_deltas.csv").is_file()
    assert (reports_dir / "ofat_sensitivity_summary.csv").is_file()
    assert len(result["figures"]) >= 10
    assert len(result["tables"]) >= 10


def test_cli_verify_and_plot_help() -> None:
    rc = 0
    try:
        cli_main(["--help"])
    except SystemExit as exc:
        rc = int(exc.code)
    assert rc == 0


def test_ui_only_graph_and_ablation_command_are_not_supported() -> None:
    with pytest.raises(SystemExit) as ablation_error:
        build_parser().parse_args(["category-ablation", "--run-id", "paper_final_test"])
    assert ablation_error.value.code == 2

    with pytest.raises(SystemExit) as graph_error:
        build_parser().parse_args(
            ["rank", "--run-id", "paper_final_test", "--graph-variant", "graph_ui_only"]
        )
    assert graph_error.value.code == 2
