"""End-to-end orchestrator: data -> eda -> embed -> zero_shot -> classify
-> retrieval -> cluster -> report.

Steps whose outputs already exist are skipped unless ``--force`` is given;
``--steps a,b,c`` runs a subset.

    python -m mmfashion.pipeline --config configs/smoke.yaml
"""

from __future__ import annotations

from mmfashion.config import Config, load_config
from mmfashion.utils import get_logger

LOGGER = get_logger(__name__)

STEPS = ("data", "eda", "embed", "zero_shot", "classify", "retrieval", "cluster", "report")


def run_steps(cfg: Config, steps: list[str], force: bool = False) -> None:
    """Run the requested pipeline steps in canonical order."""
    unknown = [s for s in steps if s not in STEPS]
    if unknown:
        msg = f"unknown step(s) {unknown}; available: {list(STEPS)}"
        raise SystemExit(msg)
    for step in [s for s in STEPS if s in steps]:
        LOGGER.info("=== step: %s (run %s) ===", step, cfg.run_name)
        if step == "data":
            from mmfashion.data import run_data_step

            run_data_step(cfg, force=force)
        elif step == "eda":
            from mmfashion.eda import run_eda_step

            run_eda_step(cfg, force=force)
        elif step == "embed":
            from mmfashion.embed import run_embed_step

            run_embed_step(cfg, force=force)
        elif step == "zero_shot":
            from mmfashion.zero_shot import run_zero_shot_step

            run_zero_shot_step(cfg, force=force)
        elif step == "classify":
            from mmfashion.classify import run_classify_step

            run_classify_step(cfg, force=force)
        elif step == "retrieval":
            from mmfashion.retrieval import run_retrieval_step

            run_retrieval_step(cfg, force=force)
        elif step == "cluster":
            from mmfashion.cluster import run_cluster_step

            run_cluster_step(cfg, force=force)
        elif step == "report":
            from mmfashion.report import run_report_step

            run_report_step(cfg)


def push_reports_to_hub(cfg: Config, repo_id: str) -> str:
    """Optionally upload the run's reports directory to a HF dataset repo.

    Requires ``HF_TOKEN`` in the environment; never prompts for a login.
    """
    import os

    token = os.environ.get("HF_TOKEN")
    if not token:
        msg = "HF_TOKEN is not set; cannot push to the Hugging Face Hub"
        raise SystemExit(msg)
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    url = api.upload_folder(
        folder_path=str(cfg.reports_dir), repo_id=repo_id, repo_type="dataset",
        commit_message=f"reports for run {cfg.run_name}",
    )
    LOGGER.info("pushed reports to %s", url)
    return str(url)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point of the orchestrator."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the multimodal fashion pipeline")
    parser.add_argument("--config", required=True, help="path to a YAML config")
    parser.add_argument("--steps", default=",".join(STEPS),
                        help=f"comma-separated subset of {list(STEPS)}")
    parser.add_argument("--force", action="store_true", help="re-run steps with existing outputs")
    parser.add_argument("--push-to-hub", metavar="REPO_ID", default=None,
                        help="optional: upload reports/ to this HF dataset repo (needs HF_TOKEN)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    run_steps(cfg, steps, force=args.force)
    if args.push_to_hub:
        push_reports_to_hub(cfg, args.push_to_hub)
    LOGGER.info("pipeline complete; results in reports/%s/", cfg.run_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
