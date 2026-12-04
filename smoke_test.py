"""Drive the Streamlit UI and capture its requests at a local HTTP server."""
import json
import os
import re
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import requests
from streamlit.testing.v1 import AppTest


def test_chat():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, json.loads(body)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"choices":[{"message":{"content":"Test response"}}]}')

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    actual_post = requests.post

    def redirect_to_fixture(url, **kwargs):
        provider = "alice" if "yandex" in url else "deepseek"
        return actual_post(f"http://127.0.0.1:{server.server_port}/{provider}", **kwargs)

    def send_button(app):
        return next(button for button in app.button if button.label == "↑")

    try:
        env = {"DEEPSEEK_API_KEY": "test", "DEEPSEEK_MODEL": "deepseek-flash",
               "YANDEX_API_KEY": "test", "YANDEX_FOLDER_ID": "test-folder"}
        with (
            patch.dict(os.environ, env),
            patch("api.dotenv_values", return_value={}),
            patch("api.requests.post", side_effect=redirect_to_fixture),
        ):
            app = AppTest.from_file("app.py", default_timeout=30).run()
            for index, name in enumerate(["case_json.json", "case_scan.pdf", "case_text.txt", "case_screenshot.png"]):
                path = Path("demo") / name
                app.file_uploader[0].upload(name, path.read_bytes()).run()
                assert not app.error and not app.exception, list(app.error) + list(app.exception)
                assert len(received) == index
                reviewed = app.text_area[0].value
                assert "Миронов" not in reviewed and "Рассвет" not in reviewed, reviewed
                send_button(app).click().run()
                assert len(received) == index + 1 and not app.exception
                route, payload = received[-1]
                assert route == "/deepseek" and payload["model"] == "deepseek-flash"
                message = payload["messages"][-1]["content"]
                assert message == reviewed and re.search(r"\bmrs\s*3\b", message, re.I), message
                serialized = json.dumps(payload, ensure_ascii=False)
                for forbidden in ("Миронов", "Соколова", "Рассвет", name, "hidden-source.pdf", "image_url", "base64"):
                    assert forbidden not in serialized, forbidden

            app.file_uploader[0].upload("bad.png", b"broken").run()
            assert app.error and len(app.text_area) == 1 and len(received) == 4
            app.file_uploader[0].upload("bad.json", b"{broken").run()
            assert app.error and len(app.text_area) == 1 and len(received) == 4

            next(b for b in app.button if b.label=="Новый диалог").click().run()
            app.text_area[0].set_value("Пациент: Миронов Антон\nmRS 3").run()
            preview = app.text_area[0].value
            app.selectbox[0].set_value("alice").run()
            assert app.text_area[0].value == preview
            app.text_area[0].set_value("Пациент: Соколова Мария\nmRS 3").run()
            send_button(app).click().run()
            assert len(received) == 4 and "Соколова" not in app.text_area[0].value
            send_button(app).click().run()
            route, payload = received[-1]
            assert len(received) == 5 and route == "/alice"
            assert payload["model"] == "gpt://test-folder/aliceai-llm"
            assert len(payload["messages"]) == 2 and "Соколова" not in payload["messages"][-1]["content"]
            assert not app.error and not app.exception
            print("PASS: 4 file types, preview gate, broken files, edited draft and both providers")
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    test_chat()

