# SPDX-License-Identifier: MIT

"""Exercise the handoff between query refinement and direct execution."""

import json
from importlib import import_module
from unittest.mock import Mock

import pytest

from mongodb_agent.services.direct_client import DirectMongoClient


@pytest.mark.parametrize("as_string", [True, False])
def test_refined_pipeline_reaches_collection(monkeypatch, mock_llm, mock_mongodb_client, as_string):
    """A corrected projection should reach the selected collection without parser metadata."""
    refiner = import_module("mongodb_agent.nodes.query_refiner")
    executor = import_module("mongodb_agent.nodes.query_executor")
    pipeline = [{"$project": {"name": 1}}, {"$limit": 100}]
    query = json.dumps(pipeline) if as_string else pipeline
    response = json.dumps({"mongodb_query": query})
    mock_llm.stream.return_value = [Mock(content=f"```json\n{response}\n```")]
    monkeypatch.setattr(refiner, "llm", mock_llm)
    monkeypatch.setattr(DirectMongoClient, "_connect", lambda self: None)
    client = DirectMongoClient(Mock(mongodb_uri="unused", mongodb_database="company"))
    client.db = mock_mongodb_client["company"]
    collection = client.db["employees"]
    collection.aggregate.return_value = [{"name": "Ada"}]
    monkeypatch.setattr(executor, "mongodb_client", client)

    state = {"sql_query": "[]", "error": "retry", "collection_name": "employees"}
    refined = refiner.query_refiner(state)
    result = executor.query_executor({**state, **refined})

    assert result["error"] == ""
    collection.aggregate.assert_called_once_with(pipeline)
    assert result["raw_mongo_result"] == [{"name": "Ada"}]


def test_invalid_refinement_clears_failed_query(monkeypatch, mock_llm):
    """Do not retry the original query or execute a parser fallback on malformed output."""
    refiner = import_module("mongodb_agent.nodes.query_refiner")
    mock_llm.stream.return_value = [Mock(content="```json\n{\n```")]
    monkeypatch.setattr(refiner, "llm", mock_llm)

    refined = refiner.query_refiner({"sql_query": "[]", "error": "retry"})

    assert refined["sql_query"] == ""
    assert refined["error"]
