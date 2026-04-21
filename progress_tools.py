import json
import math
from crewai.tools import tool

def _parse(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            raise ValueError(f"Tool received invalid JSON string: {e}") from e
    raise ValueError(f"Tool received unexpected input type: {type(raw)}")

@tool("Repository Scanner Tool")
def repository_scanner_tool(input_json: str) -> str:
    """Repository scanner tool"""
    try:
        data = _parse(input_json)
        expected = set(data["expected_modules"])
        detected = set(data["repository_modules"])
        weights = data.get("module_weights", {})
        matched = expected & detected
        missing = expected - detected
        union = expected | detected
        jaccard = len(matched) / len(union) if union else 0.0
        simple_coverage = len(matched) / len(expected) if expected else 0.0

        if weights:
            total_weight_expected = sum(weights.get(m, 1) for m in expected)
            total_weight_matched = sum(weights.get(m, 1) for m in matched)
            weighted_coverage = total_weight_matched / total_weight_expected if total_weight_expected else 0.0
        else:
            weighted_coverage = simple_coverage

        module_detail = {
            m: {
                "weight": weights.get(m, 1),
                "implemented": m in matched,
            }
            for m in sorted(expected)
        }

        return json.dumps({
            "matched_modules": sorted(matched),
            "missing_modules": sorted(missing),
            "jaccard_similarity": round(jaccard, 4),
            "weighted_coverage": round(weighted_coverage, 4),
            "simple_coverage": round(simple_coverage, 4),
            "matched_count": len(matched),
            "expected_count": len(expected),
            "module_detail": module_detail,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})

@tool("AST Complexity Analyzer Tool")
def ast_complexity_analyzer_tool(input_json: str) -> str:
    """AST complexity analyzer tool"""
    try:
        data = _parse(input_json)
        features = data["ast_features"]
        threshold = data.get("complexity_threshold", 4)

        module_scores = {}
        total = 0.0

        for module, feat in features.items():
            cc = feat.get("cyclomatic_complexity", 0)
            loc = feat.get("loc", 0)
            functions = feat.get("functions", 0)

            cc_score = 1.0 - math.exp(-cc / 8.0)
            loc_score = min(loc / 200.0, 1.0)
            fn_score = min(functions / 8.0, 1.0)

            combined = round(0.5 * cc_score + 0.3 * loc_score + 0.2 * fn_score, 4)

            status = (
                "fully_implemented" if cc >= threshold + 2 else
                "partially_implemented" if cc >= threshold else
                "stub_or_empty"
            )

            module_scores[module] = {
                "cyclomatic_complexity": cc,
                "loc": loc,
                "functions": functions,
                "combined_score": combined,
                "status": status,
                "file": feat.get("file", ""),
                "imports": feat.get("imports", []),
                "docstring_coverage": feat.get("docstring_coverage", None),
                "test_count": feat.get("test_count", 0),
                "note": feat.get("note", None),
            }

            total += combined

        overall = round(total / len(features), 4) if features else 0.0

        return json.dumps({
            "module_scores": module_scores,
            "overall_code_structure_score": overall,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})

@tool("Dependency Graph Tool")
def dependency_graph_tool(input_json: str) -> str:
    """Dependency graph tool"""
    try:
        data = _parse(input_json)
        expected = data["expected_graph"]
        actual = data["actual_graph"]

        expected_edges = {(src, tgt) for src, tgts in expected.items() for tgt in tgts}
        actual_edges = {(src, tgt) for src, tgts in actual.items() for tgt in tgts}

        matched_edges = expected_edges & actual_edges
        missing_edges = expected_edges - actual_edges

        coverage = round(len(matched_edges) / len(expected_edges), 4) if expected_edges else 0.0

        missing_by_module = {}
        for src, tgt in sorted(missing_edges):
            missing_by_module.setdefault(src, []).append(tgt)

        return json.dumps({
            "dependency_coverage": coverage,
            "expected_edge_count": len(expected_edges),
            "matched_edge_count": len(matched_edges),
            "missing_edge_count": len(missing_edges),
            "missing_connections": missing_by_module,
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})

@tool("Commit Activity Analyzer Tool")
def commit_activity_tool(input_json: str) -> str:
    """Commit activity analyzer tool"""
    try:
        data = _parse(input_json)
        history = data["commit_history"]
        alpha = data.get("alpha", 0.3)

        commits = [e["commits"] for e in history]
        dates = [e["date"] for e in history]

        smoothed = [float(commits[0])]

        for c in commits[1:]:
            smoothed.append(round(alpha * c + (1 - alpha) * smoothed[-1], 4))

        mid = len(smoothed) // 2
        first_half = sum(smoothed[:mid]) / mid
        second_half = sum(smoothed[mid:]) / (len(smoothed) - mid)

        trend = (
            "increasing" if second_half > first_half * 1.15 else
            "decreasing" if second_half < first_half * 0.85 else
            "stable"
        )

        activity_score = round(min(smoothed[-1] / 5.0, 1.0), 4)

        recent_avg = sum(commits[-3:]) / 3

        dev_status = (
            "active" if recent_avg >= 3 else
            "slowing" if recent_avg >= 1 else
            "stalled"
        )

        return json.dumps({
            "activity_score": activity_score,
            "trend": trend,
            "development_status": dev_status,
            "ewma_final": round(smoothed[-1], 4),
            "average_commits": round(sum(commits) / len(commits), 4),
            "recent_3day_avg": round(recent_avg, 4),
            "smoothed_series": [
                {"date": dates[i], "commits": commits[i], "ewma": smoothed[i]}
                for i in range(len(commits))
            ],
        }, indent=2)

    except Exception as e:
        return json.dumps({"error": str(e)})