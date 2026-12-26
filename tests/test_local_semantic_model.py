# SPDX-License-Identifier: MIT

"""Exercise local semantic model retrieval without external services."""

from unittest.mock import Mock, patch

import pytest

from mongodb_agent import MongoDBAgent


@pytest.fixture
def agent(tmp_path, monkeypatch):
    """Construct an agent with a temporary model directory and no live graph."""
    monkeypatch.chdir(tmp_path)
    configured = tmp_path / "configured"
    configured.mkdir()
    config = Mock(log_level="INFO", semantic_model_path=str(configured))
    with patch("mongodb_agent.agent.build_graph"):
        return MongoDBAgent(config)


def test_configured_model_returns_yaml_text(agent, tmp_path):
    """Preserve the original YAML, including comments and formatting."""
    text = "# Orders\ncollections:\n  orders: {}\n"
    (tmp_path / "configured" / "orders.yaml").write_text(text, encoding="utf-8")
    assert agent.get_semantic_model("orders.yaml") == text


def test_local_model_lookup_order(agent, tmp_path):
    """Use the selector's explicit path and local directory precedence."""
    local = tmp_path / "semantic_models"
    local.mkdir()
    (local / "orders.yaml").write_text("source: local")
    configured = tmp_path / "configured" / "orders.yaml"
    configured.write_text("source: configured")
    assert agent.get_semantic_model("orders.yaml") == "source: local"
    assert agent.get_semantic_model(str(configured)) == "source: configured"
    (tmp_path / "orders.yaml").write_text("source: direct")
    assert agent.get_semantic_model("orders.yaml") == "source: direct"


def test_missing_model_reports_filename(agent):
    """A missing local model should identify the requested name."""
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        agent.get_semantic_model("missing.yaml")


def test_selector_reads_configured_file(agent, tmp_path, monkeypatch, mock_llm):
    """The selector still parses local YAML before generating a query."""
    from importlib import import_module

    selector = import_module("mongodb_agent.nodes.selector")
    monkeypatch.setattr(selector, "config", agent.config)
    monkeypatch.setattr(selector, "vector_client", None)
    monkeypatch.setattr(selector, "llm", mock_llm)
    mock_llm.invoke.return_value.content = '{"collection_name":"orders","mongodb_query":"[]"}'
    model = tmp_path / "configured" / "orders.yaml"
    model.write_text(
        "collection_info:\n  database: shop\ncollections:\n  orders:\n    fields: {}\n"
    )
    result = selector.selector({"file_name": model.name, "messages": ["List orders"]})
    assert result["content_yaml"]["collection_info"]["database"] == "shop"
    assert result["collection_name"] == "orders"
