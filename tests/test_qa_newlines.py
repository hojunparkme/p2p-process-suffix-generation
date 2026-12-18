from pathlib import Path
import importlib.util


def test_qa_field_matches_normalizes_only_query_line_endings():
    path = Path(__file__).resolve().parents[1] / "scripts" / "self_check.py"
    spec = importlib.util.spec_from_file_location("repo_self_check_qa", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    compare = module.qa_field_matches
    assert compare("business_context_query", "A\r\n\r\nB", "A\n\nB")
    assert compare("business_context_query", "A\nB", "A\r\nB")
    assert not compare("business_context_query", "A\r\nC", "A\nB")
    assert not compare("business_context_query", "A\nB ", "A\nB")
    assert not compare("business_context_query", None, "")
    assert not compare("prefix", "A\r\nB", "A\nB")
