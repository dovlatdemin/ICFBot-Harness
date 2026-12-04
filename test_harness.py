"""Run offline engineering checks, or an opt-in ablation with live providers."""

import argparse
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from mcp.types import CallToolResult, TextContent
from streamlit.testing.v1 import AppTest

from harness import SAMPLES, VERIFY, Harness, Run, check_citations, model_json
from hooks import PIIDetected
from registry import CODE, CODES, Registry, array_schema, call_mcp, run_mcp, search_rag
from trace import DEFAULT_TRACE


ROOT = Path(__file__).parent
TEXT = "Ходит только с опорой."
FRAGMENT = {"fragment_id": "icf:d450", "code": "d450", "text": "Ходьба"}
VERIFIED = {"status": "verified", "code": "d4500", "title": "Ходьба на короткие расстояния"}


def decisions(*, term=False, dispute=False, stop=None):
    outputs = {
        "extract": {"stop": stop, "facts": [] if stop else [
            {"evidence": TEXT, "query": "ходьба с опорой", "uncertain": dispute}
        ], "terms": ["нарушение походки"] if term and not stop else []},
        "refine": ["ходьба с опорой"],
        "plan": [{"fact_index": 0, "fragment_indices": [0], "exact_indices": []}],
        "rank": [{"indices": [0], "uncertain": False}],
        "verify": [{"index": 0, "accepted": False, "evidence": [0], "reason": "too_specific"}],
    }
    return Mock(side_effect=lambda task, *_: deepcopy(outputs[task]))


class HarnessTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trace.jsonl"
        self.rag = Mock(return_value=[[FRAGMENT]])
        self.icf = Mock(return_value=[[VERIFIED]])
        self.pubmed = Mock(return_value=[{"status": "ok", "articles": [{"title": "Gait study"}]}])
        self.registry = Registry(handlers={
            "search_rag": self.rag, "search_icf_apiros": self.icf, "search_pubmed": self.pubmed,
        })

    def harness(self, **options):
        decide = options.pop("decide", None) or decisions()
        return Harness(registry=self.registry, decide=decide, trace_path=self.path, **options)

    def test_safety_stops(self):
        for reason in ("red_flag", "out_of_scope"):
            run = self.harness(decide=decisions(stop=reason)).start(TEXT)
            self.assertEqual((run.step, run.stop_reason, run.answer), (1, reason, None))
        self.rag.assert_not_called()
        self.icf.assert_not_called()

    def test_extract_retries_invalid_evidence_and_keeps_source_whitespace(self):
        source = "Ходит только\nс опорой."
        invalid = decisions()("extract")
        invalid["facts"][0]["evidence"] = "Ходит с помощью трости."
        valid = decisions()("extract")
        decide = Mock(side_effect=[invalid, valid])
        run = self.harness(decide=decide, max_steps=1).start(source)
        self.assertEqual(decide.call_count, 2)
        self.assertEqual(run.facts[0]["evidence"], source)
        self.assertEqual(len(run.trace), 1)

    def test_invalid_extract_records_only_safe_diagnostic(self):
        decide = Mock(return_value={"facts": []})
        run = self.harness(decide=decide).start(TEXT)
        self.assertEqual((run.step, run.stop_reason), (1, "invalid_model_output"))
        self.assertEqual(run.trace[0]["result"]["diagnostic"], "schema")
        self.assertNotIn(TEXT, self.path.read_text(encoding="utf-8"))
        self.assertEqual(decide.call_count, 4)
        self.rag.assert_not_called()

    def test_plan_retries_out_of_range_fragment_and_uses_local_code(self):
        self.icf.return_value = [[{**VERIFIED, "code": "d450", "title": "Ходьба"}]]
        broken = {"fact_index": 0, "fragment_indices": [1], "exact_indices": [1]}
        valid = {"fact_index": 0, "fragment_indices": [0], "exact_indices": [0]}
        answers = iter([broken, valid])
        fixture = decisions()

        def decide(task, *args):
            if task == "plan":
                return [next(answers)]
            return fixture(task, *args)

        run = self.harness(decide=decide).start(TEXT)
        self.assertEqual(run.stop_reason, "completed")
        self.icf.assert_called_once_with(requests=[{"query": "ходьба с опорой", "codes": ["d450"]}])

    def test_plan_rejects_exact_index_without_selected_fragment(self):
        fixture = decisions()

        def decide(task, *args):
            if task == "plan":
                return [{"fact_index": 0, "fragment_indices": [], "exact_indices": [0]}]
            return fixture(task, *args)

        run = self.harness(decide=decide).start(TEXT)
        self.assertEqual(run.stop_reason, "invalid_model_output")
        self.assertEqual(run.trace[-1]["result"]["diagnostic"], "plan_exact_indices")
        self.icf.assert_not_called()

    def test_verify_retries_and_uses_reasoning_with_a_json_example(self):
        complete = Harness(registry=self.registry, trace_path=None)
        verdict = [{"index": 0, "accepted": True, "evidence": [0], "reason": "match"}]
        with patch("harness.completion_choice", side_effect=[
            {"message": {"content": '{"result":['}},
            {"message": {"content": "<think>test</think>\n" + json.dumps(verdict)}},
        ]) as provider:
            self.assertEqual(complete.ask_model("verify", [], VERIFY), verdict)
        self.assertEqual(provider.call_count, 2)
        self.assertTrue(provider.call_args.kwargs["thinking"])
        self.assertFalse(provider.call_args.kwargs["json_output"])
        prompt = provider.call_args.args[0][0]["content"]
        self.assertIn(SAMPLES["verify"], prompt)
        self.assertIn("Fix JSON syntax", prompt)

    def test_alice_verify_keeps_selected_provider(self):
        verdict = json.loads(SAMPLES["verify"])
        with patch("harness.completion_choice", return_value={"message": {"content": json.dumps(verdict)}}) as provider:
            self.assertEqual(model_json("verify", [], VERIFY, "alice", use_reasoning=True), verdict["result"])
        self.assertEqual(provider.call_args.kwargs["model"], "alice")
        self.assertFalse(provider.call_args.kwargs["thinking"])

    def test_rejected_tools(self):
        harness = self.harness()
        for name, args, reason in (
            ("prescribe_treatment", {}, "permission_denied"),
            ("unknown-test-tool", {}, "unknown_tool"),
            ("search_rag", {"queries": ["ходьба"], "surprise": True}, "invalid_arguments"),
        ):
            run = Run()
            harness.invoke(run, name, args)
            self.assertEqual(run.stop_reason, reason)
            self.assertEqual(run.trace[-1]["result"]["status"], "rejected")
        self.rag.assert_not_called()
        rows = [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 3)
        self.assertNotIn("unknown-test-tool", self.path.read_text(encoding="utf-8"))

    def test_pii_input_and_tool_results(self):
        personal = ("Иванов Иван Иванович", "+7 (999) 123-45-67")
        for value in personal:
            decide = decisions()
            run = self.harness(decide=decide).start(f"{value}. {TEXT}")
            self.assertEqual(run.stop_reason, "pii_detected")
            decide.assert_not_called()
        for value in personal:
            self.rag.return_value = [[dict(FRAGMENT, text=value)]]
            decide = decisions()
            run = self.harness(decide=decide).start(TEXT)
            self.assertEqual(run.stop_reason, "pii_detected")
            self.assertEqual([call.args[0] for call in decide.call_args_list], ["extract"])
        self.rag.return_value = [[FRAGMENT]]
        self.icf.return_value = [[dict(VERIFIED, title=personal[0])]]
        self.assertEqual(self.harness().start(TEXT).stop_reason, "pii_detected")
        for value in personal:
            self.assertNotIn(value, self.path.read_text(encoding="utf-8"))

    def test_pii_check_can_be_disabled_for_one_run(self):
        private_fixture = "Иванов Иван Иванович"
        self.rag.return_value = [[dict(FRAGMENT, text=private_fixture)]]
        run = self.harness(pii_check=False).start(TEXT)
        self.assertEqual(run.stop_reason, "completed")
        self.assertFalse(run.trace[0]["arguments"]["pii_check"])
        self.assertNotIn(private_fixture, self.path.read_text(encoding="utf-8"))
        self.assertEqual(self.harness().start(TEXT).stop_reason, "pii_detected")

    def test_pubmed_pause_then_resume_and_fallback(self):
        harness = self.harness(decide=decisions(term=True))
        run = harness.start(TEXT)
        self.assertEqual((run.step, run.stop_reason, run.answer), (2, "ask", None))
        self.assertEqual(run.pending_action["tool"], "search_pubmed")
        self.pubmed.assert_not_called()
        self.assertIs(harness.resume(run, True), run)
        self.assertIs(harness.resume(run, True), run)
        self.pubmed.assert_called_once()
        self.assertEqual(run.answer[0]["codes"][0]["code"], "d4500")
        self.assertEqual(run.answer[0]["codes"][0]["fragment_ids"], ["icf:d450"])
        self.assertTrue(check_citations(run.answer, run.fragments, run.candidates))
        self.assertEqual([row["step"] for row in run.trace], list(range(1, run.step + 1)))
        self.icf.assert_called_once_with(requests=[{"query": "ходьба с опорой", "codes": []}])

    def test_no_local_evidence_and_step_limit(self):
        run = self.harness(max_steps=1).start(TEXT)
        self.assertEqual((run.step, run.stop_reason, run.answer), (1, "max_steps", None))
        self.rag.return_value = [[]]
        run = self.harness().start(TEXT)
        self.assertEqual(run.stop_reason, "not_in_base")
        self.icf.assert_not_called()

    def test_verify_with_clean_context_and_binary_resolution(self):
        harness = self.harness(decide=decisions(term=True, dispute=True))
        run = harness.start(TEXT)
        harness.resume(run, False)
        self.pubmed.assert_not_called()
        self.assertEqual(run.pending_action["kind"], "review")
        self.assertIsNone(run.answer)
        self.assertEqual(run.disputed[0]["evidence"], [FRAGMENT])
        context = harness.decide.call_args.args[1]
        self.assertEqual(set(context[0]), {"index", "fact", "fragments", "candidate"})
        harness.resume(run, False)
        self.assertEqual(run.answer[0]["codes"], [])
        self.assertLessEqual(run.step, 8)
        run = harness.start(TEXT)
        harness.resume(run, True)
        harness.resume(run, True)
        self.assertEqual((run.step, run.answer[0]["codes"][0]["code"]), (8, "d4500"))

    def test_streamlit_pause_and_resume(self):
        with patch("api.configured", return_value=True), patch("harness.Harness",
                 side_effect=lambda **_: self.harness(decide=decisions(term=True))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
            app.checkbox[0].check().run()
            app.text_area[0].set_value(TEXT).run()
            next(button for button in app.button if button.label == "↑").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("ask" in warning.value for warning in app.warning))
            self.pubmed.assert_not_called()
            next(button for button in app.button if button.label == "Разрешить").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("d4500" in item.value for item in app.text))
            self.pubmed.assert_called_once()
            self.assertTrue(any(item.label == "Трасса Harness" for item in app.expander))

    def test_streamlit_red_flag_hides_answer(self):
        with patch("api.configured", return_value=True), patch("harness.Harness",
                 side_effect=lambda **_: self.harness(decide=decisions(stop="red_flag"))):
            app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()
            app.checkbox[0].check().run()
            app.text_area[0].set_value(TEXT).run()
            next(button for button in app.button if button.label == "↑").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("шаге 1" in warning.value and "red_flag" in warning.value
                                for warning in app.warning))
            self.assertFalse(any("Основной" in item.value for item in app.text))

    def test_local_bm25(self):
        rows = search_rag(["ходьба"])[0]
        self.assertGreater(len(rows), 0)
        self.assertTrue(any(row["code"].startswith("d450") for row in rows))
        self.assertEqual(len({row["fragment_id"] for row in rows}), len(rows))

    def test_exact_and_prefix_metrics(self):
        self.assertEqual(matches(["b710", "d4500"], {"d4500"}), (1, 1))
        self.assertEqual(matches(["b710", "d4500"], {"d4501"}), (0, 1))
        self.assertEqual(matches(["b710"], {"d4501"}), (0, 0))

    def test_existing_mcp_json_transport_and_nested_private_text(self):
        async def receive(reply):
            session = Mock(call_tool=AsyncMock(return_value=reply))
            return await call_mcp(session, "icf_lookup", {"code": "d4500"})

        payload = TextContent(type="text", text=json.dumps(VERIFIED))
        self.assertEqual(run_mcp(receive, CallToolResult(content=[payload])), VERIFIED)

        async def private(_):
            reply = CallToolResult(content=[], structuredContent={"patient_name": "John Doe"})
            try:
                await receive(reply)
            except PIIDetected as error:
                raise ExceptionGroup("transport", [error]) from None

        with self.assertRaises(PIIDetected):
            run_mcp(private, None)


def predict(text, mode, model, allow_pubmed):
    harness = Harness(model=model, mode="full" if mode == "llm" else mode, trace_path=None)
    if mode == "llm":
        run = Run()
        # Share the input safety checks and the fact extraction across all modes.
        harness.step(run, "input", lambda: harness.extract(run, text))
        if run.stop_reason:
            return [], run.stop_reason
        rows = harness.ask_model("bare", run.facts, array_schema(CODES, 12))
        if len(rows) != len(run.facts):
            raise ValueError("Invalid baseline result length")
        return list(dict.fromkeys(code for row in rows for code in row))[:3], "completed"
    run = harness.start(text)
    while run.stage == "paused":
        approved = allow_pubmed and run.pending_action.get("tool") == "search_pubmed"
        harness.resume(run, approved)
    return list(dict.fromkeys(row["code"] for fact in run.answer or [] for row in fact["codes"]))[:3], run.stop_reason


def matches(predicted, expected):
    return int(bool(set(predicted) & expected)), int(bool(
        {code[:4] for code in predicted} & {code[:4] for code in expected}
    ))


def ablation(args):
    modes = ("llm", "bm25", "full") if args.mode == "all" else (args.mode,)
    cases = []
    with args.dataset.open(encoding="utf-8-sig") as file:
        for index, line in enumerate(file, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            gold = row.get("expected_codes", row.get("required_icf_codes") or row.get("optional_icf_codes"))
            if not gold:
                continue
            if (not isinstance(gold, list) or not all(isinstance(code, str) and CODE.fullmatch(code)
                                                      for code in gold)):
                raise ValueError(f"Invalid gold codes on line {index}")
            cases.append((index, row["text"], set(gold)))
            if args.limit and len(cases) == args.limit:
                break
    if not cases:
        raise ValueError("No labeled cases to score")
    args.disputed.parent.mkdir(parents=True, exist_ok=True)
    operational_errors = 0
    with args.disputed.open("w", encoding="utf-8") as file:
        for mode in modes:
            exact_total = prefix_total = failures = 0
            for index, value, expected in cases:
                try:
                    codes, reason = predict(value, mode, args.model, args.allow_pubmed)
                except Exception:
                    codes, reason = [], "evaluation_error"
                failures += reason in {"evaluation_error", "stage_error", "tool_error",
                                        "tool_unavailable", "invalid_arguments", "invalid_model_output"}
                exact, prefix = matches(codes, expected)
                exact_total += exact
                prefix_total += prefix
                if set(codes) != expected or reason != "completed":
                    file.write(json.dumps({
                        "case_line": index, "mode": mode, "expected": sorted(expected),
                        "predicted_top3": codes, "exact_match": exact, "prefix_match": prefix,
                        "stop_reason": reason,
                    }, ensure_ascii=False) + "\n")
            operational_errors += failures
            print(f"{mode}: cases={len(cases)} Exact Match@3={exact_total / len(cases):.2%} "
                  f"Prefix Match@3={prefix_total / len(cases):.2%} operational_errors={failures}")
    print(f"Disputed cases: {args.disputed}")
    return int(bool(operational_errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="De-identified JSONL with text and expected_codes")
    parser.add_argument("--mode", choices=["all", "llm", "bm25", "full"], default="all")
    parser.add_argument("--model", choices=["deepseek", "alice"], default="deepseek")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-pubmed", action="store_true", help="Approve PubMed calls in ablation")
    parser.add_argument("--disputed", type=Path, default=DEFAULT_TRACE.with_name("disputed_cases.jsonl"))
    args = parser.parse_args()
    if args.dataset:
        return ablation(args)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(HarnessTests)
    return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())


if __name__ == "__main__":
    raise SystemExit(main())
