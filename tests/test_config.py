"""Label prompt formatting + config loading tests."""

from pathlib import Path

import pytest

from mmfashion.config import Config, ConfigError, load_config
from mmfashion.zero_shot import PROMPT_TEMPLATE, format_label_for_prompt, label_prompts

CONFIGS_DIR = Path(__file__).resolve().parent.parent / "configs"


class TestPromptFormatting:
    def test_examples_from_spec(self):
        assert format_label_for_prompt("Casual Shoes") == "casual shoes"
        assert format_label_for_prompt("Tshirts") == "tshirts"

    def test_camel_case_split(self):
        assert format_label_for_prompt("InnerwearVest") == "innerwear vest"
        assert format_label_for_prompt("SportsShoes") == "sports shoes"

    def test_single_word_and_whitespace(self):
        assert format_label_for_prompt("Watches") == "watches"
        assert format_label_for_prompt("  Handbags  ") == "handbags"

    def test_prompt_template(self):
        prompts = label_prompts(["Casual Shoes", "Tshirts"])
        assert prompts == [
            "a photo of a casual shoes, a type of fashion product.",
            "a photo of a tshirts, a type of fashion product.",
        ]
        assert PROMPT_TEMPLATE == "a photo of a {}, a type of fashion product."


class TestConfigLoading:
    def test_every_yaml_loads(self):
        for path in sorted(CONFIGS_DIR.glob("*.yaml")):
            cfg = load_config(path)
            assert isinstance(cfg, Config)
            assert cfg.run_name
            assert cfg.seed >= 0

    def test_expected_values(self):
        smoke = load_config(CONFIGS_DIR / "smoke.yaml")
        assert smoke.run_name == "smoke"
        assert smoke.data.max_samples == 600
        assert smoke.tasks.top_k == 8
        assert smoke.tasks.min_count == 20
        assert smoke.umap.max_points == 500
        assert smoke.embed.batch_size == 32

        local = load_config(CONFIGS_DIR / "local.yaml")
        assert local.run_name == "local-clip-b32"
        assert local.data.max_samples is None
        assert local.tasks.top_k == 20
        assert local.embed.model == "openai/clip-vit-base-patch32"
        assert local.umap.max_points == 8000

        kaggle = load_config(CONFIGS_DIR / "kaggle.yaml")
        assert kaggle.run_name == "kaggle-clip-l14"
        assert kaggle.embed.model == "openai/clip-vit-large-patch14"

    def test_unknown_top_level_key_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("run_name: x\nnot_a_section: 1\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="unknown key"):
            load_config(bad)

    def test_unknown_nested_key_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("run_name: x\nembed:\n  modle: typo\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="unknown key"):
            load_config(bad)

    def test_missing_file_raises(self):
        with pytest.raises(ConfigError, match="not found"):
            load_config(CONFIGS_DIR / "nope.yaml")

    def test_missing_run_name_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("seed: 42\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="run_name"):
            load_config(bad)

    def test_non_mapping_raises(self, tmp_path):
        bad = tmp_path / "bad.yaml"
        bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
        with pytest.raises(ConfigError, match="mapping"):
            load_config(bad)

    def test_defaults_fill_unspecified_sections(self):
        cfg = load_config(CONFIGS_DIR / "smoke.yaml")
        assert cfg.classify.max_iter == 2000
        assert cfg.classify.fusion_dropout == 0.1
        assert cfg.data.test_size == 0.2
        assert cfg.report.report_to == "none"

    def test_model_slug_and_paths(self):
        cfg = load_config(CONFIGS_DIR / "local.yaml")
        assert cfg.model_slug == "clip-vit-base-patch32"
        assert cfg.embeddings_dir == Path("data") / "embeddings" / "clip-vit-base-patch32"
        assert cfg.index_path == Path("data") / "index" / "clip-vit-base-patch32.faiss"
        assert cfg.figures_dir == Path("reports") / "local-clip-b32" / "figures"
