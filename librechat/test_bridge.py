import json
import time
import unittest
from pathlib import Path
from threading import Thread
from unittest.mock import patch
from urllib.parse import quote
from uuid import uuid4

import requests

from bridge import Handler, ThreadingHTTPServer
from harness import Harness
from harness_runs import HarnessRuns
from registry import Registry


class BridgeTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.bridge_key = "test"
        self.thread = Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.headers = {"Authorization": "Bearer test"}
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def test_harness_pause_is_private_and_resumes_once(self):
        fact = "Ходит только с опорой."
        fragment = {"fragment_id": "icf:d450", "code": "d450", "text": "Ходьба"}
        pubmed_calls = []
        decisions = {
            "extract": {"stop": None, "facts": [
                {"evidence": fact, "query": "ходьба с опорой", "uncertain": False},
            ], "terms": ["атаксия"]},
            "plan": [{"fact_index": 0, "fragment_indices": [0], "exact_indices": []}],
            "rank": [{"indices": [0], "uncertain": False}],
        }

        def search_pubmed(queries):
            pubmed_calls.append(queries)
            return [{"status": "ok", "articles": []}]

        registry = Registry(handlers={
            "search_pubmed": search_pubmed,
            "search_rag": lambda **_: [[fragment]],
            "search_icf_apiros": lambda **_: [[
                {"code": "d4500", "title": "Ходьба на короткие расстояния", "status": "verified"},
            ]],
        })

        service = HarnessRuns(lambda **kwargs: Harness(
            decide=lambda task, *_: decisions[task], registry=registry, trace_path=None, **kwargs,
        ))
        self.addCleanup(service.workers.shutdown)
        url = self.base + "/harness"
        token = {"owner": "account-a", "run_id": uuid4().hex}

        def send(operation, **extra):
            return requests.post(url, json={**token, "operation": operation, **extra},
                                 headers=self.headers, timeout=5)

        def wait_for(operation):
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                status = send("status").json()
                if status["status"] != "running":
                    self.assertEqual(status["status"], operation)
                    return status
                time.sleep(0.05)
            self.fail(f"Harness did not reach {operation}")

        with patch("harness_runs.runs", service), patch("harness_runs.configured", return_value=True):
            self.assertEqual(requests.post(url, json=token, timeout=5).status_code, 401)
            self.assertEqual(send("start", model="deepseek", text=fact).json()["status"], "running")
            paused = wait_for("paused")
            self.assertEqual(paused["step"], 2)
            self.assertEqual(paused["stop_reason"], "ask")
            self.assertNotIn("answer", paused)
            self.assertEqual(send("status", owner="account-b").status_code, 404)
            self.assertEqual(send("resume", owner="account-b", step=2, approved=True).status_code, 404)
            self.assertEqual(send("resume", step=3, approved=True).status_code, 409)
            self.assertEqual(pubmed_calls, [])
            self.assertEqual(send("resume", step=2, approved=True).status_code, 200)
            self.assertEqual(send("resume", step=2, approved=True).status_code, 200)
            result = wait_for("done")
            self.assertEqual(pubmed_calls, [["атаксия"]])
            self.assertEqual(result["answer"][0]["codes"][0]["fragment_ids"], ["icf:d450"])
            self.assertNotIn(fact, json.dumps(result["trace"], ensure_ascii=False))

    def test_harness_blocks_residual_personal_data_before_model(self):
        def factory(**kwargs):
            def unexpected_model(*_):
                self.fail("Model was called for personal data")

            return Harness(decide=unexpected_model, trace_path=None, **kwargs)

        service = HarnessRuns(factory)
        self.addCleanup(service.workers.shutdown)
        token = {"owner": "account-a", "run_id": uuid4().hex}
        url = self.base + "/harness"
        private = "Пациент: Иванов Иван Иванович. Телефон +7 (999) 123-45-67."
        with patch("harness_runs.runs", service), patch("harness_runs.configured", return_value=True):
            requests.post(url, json={**token, "operation": "start", "model": "deepseek", "text": private},
                          headers=self.headers, timeout=5).raise_for_status()
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                reply = requests.post(url, json={**token, "operation": "status"},
                                      headers=self.headers, timeout=5)
                result = reply.json()
                if result["status"] != "running":
                    self.assertEqual((result["status"], result["stop_reason"], result["step"]),
                                     ("stopped", "pii_detected", 1))
                    self.assertNotIn("answer", result)
                    self.assertNotIn("Иванов", json.dumps(result, ensure_ascii=False))
                    return
                time.sleep(0.05)
        self.fail("Harness did not stop for personal data")

    def test_native_harness_turn_and_following_regular_turn(self):
        run = uuid4().hex
        url = self.base + "/v1/chat/completions"
        question = "Ходит только с опорой."
        payload = {"model": "deepseek", "messages": [
            {"role": "user", "content": "Предыдущий вопрос."},
            {"role": "assistant", "content": "Предыдущий ответ."},
            {"role": "user", "content": [{"type": "text", "text": question}]},
        ]}
        headers = {**self.headers, "X-ICFBot-Harness-Owner": "account-a",
                   "X-ICFBot-Harness-Run": run}
        with patch("harness_runs.runs") as service, patch("bridge.configured", return_value=True), patch(
            "bridge.complete", return_value="Обычный ответ",
        ) as complete:
            response = requests.post(url, json=payload, headers=headers, timeout=5)
            self.assertEqual(response.status_code, 200)
            card = response.json()["choices"][0]["message"]["content"]
            self.assertEqual(card, f"```icfharness\n{run}\n```")
            service.request.assert_called_once_with({
                "operation": "start", "run_id": run, "model": "deepseek",
                "owner": "account-a", "text": question,
            })
            complete.assert_not_called()
            payload["messages"].extend([
                {"role": "assistant", "content": card},
                {"role": "user", "content": "Обычное сообщение."},
            ])
            response = requests.post(url, json=payload, headers=self.headers, timeout=5)
            self.assertEqual(response.json()["choices"][0]["message"]["content"], "Обычный ответ")
            service.request.assert_called_once()
            self.assertNotIn(run, json.dumps(complete.call_args.args[0]))

    def test_native_harness_does_not_reuse_an_old_question_for_an_image(self):
        response = requests.post(self.base + "/v1/chat/completions", json={
            "model": "deepseek", "messages": [
                {"role": "user", "content": "Предыдущий вопрос."},
                {"role": "user", "content": [{"type": "image_url", "image_url": {}}]},
            ],
        }, headers={**self.headers, "X-ICFBot-Harness-Owner": "account-a",
                    "X-ICFBot-Harness-Run": uuid4().hex}, timeout=5)
        self.assertEqual(response.status_code, 400)

    def test_manual_search_is_authenticated_and_does_not_call_a_model(self):
        with (
            patch("research_tools.search_catalog", return_value={"status": "ok"}) as search,
            patch("bridge.complete") as model,
            patch("bridge.completion_choice") as model_with_tools,
        ):
            url = self.base + "/research"
            payload = {"source": "icf", "query": "d450"}
            self.assertEqual(requests.post(url, json=payload, timeout=5).status_code, 401)
            response = requests.post(url, json=payload, headers=self.headers, timeout=5)
            self.assertEqual(response.json(), {"status": "ok"})
            search.assert_called_once_with("icf", "d450")
            model.assert_not_called()
            model_with_tools.assert_not_called()

    def test_document_review_and_provider_payload(self):
        demo = Path(__file__).resolve().parents[1] / "demo"
        for path in sorted(demo.glob("case_*")):
            with self.subTest(file=path.name):
                response = requests.post(self.base + "/prepare", data=path.read_bytes(), headers={
                    **self.headers, "X-ICFBot-Filename": quote(path.name),
                }, timeout=60)
                self.assertEqual(response.status_code, 200)
                reviewed = response.json()["text"]
                self.assertRegex(reviewed.lower(), r"\bmrs\s*3\b")
                self.assertNotIn("Миронов", reviewed)
                self.assertNotIn("Рассвет", reviewed)
                response = requests.post(self.base + "/redact", json={"text": reviewed},
                                         headers=self.headers, timeout=30)
                self.assertEqual(response.json()["text"], reviewed)
                edited = reviewed + "\nПациент: Соколова Мария"
                response = requests.post(self.base + "/redact", json={"text": edited},
                                         headers=self.headers, timeout=30)
                self.assertEqual(response.status_code, 200)
                self.assertNotIn("Соколова", response.json()["text"])
                with patch("bridge.configured", return_value=True), patch(
                    "bridge.complete", return_value="Ответ проверки",
                ) as provider:
                    for model in ("deepseek", "alice"):
                        response = requests.post(self.base + "/v1/chat/completions", json={
                            "model": model, "stream": True,
                            "messages": [{"role": "user", "content": [
                                {"type": "text", "text": edited},
                            ]}],
                        }, headers=self.headers, timeout=30)
                        self.assertEqual(response.status_code, 200)
                        self.assertIn("data: [DONE]", response.text)
                        event = json.loads(response.text.splitlines()[0][6:])
                        self.assertEqual(event["choices"][0]["delta"]["content"], "Ответ проверки")
                        args, kwargs = provider.call_args
                        self.assertEqual(kwargs["model"], model)
                        self.assertNotIn("Соколова", args[0][0]["content"])
                        self.assertNotIn(path.name, args[0][0]["content"])

    def test_bad_document_and_unauthorized_request(self):
        self.assertEqual(requests.get(self.base + "/v1/models", timeout=5).status_code, 401)
        response = requests.post(self.base + "/prepare", data=b"{bad", headers={
            **self.headers, "X-ICFBot-Filename": "bad.json",
        }, timeout=5)
        self.assertEqual(response.status_code, 400)
        response = requests.post(self.base + "/v1/chat/completions", json={
            "model": "deepseek",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}],
        }, headers=self.headers, timeout=5)
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
