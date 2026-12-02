"""The local web demo: page renders, API returns the CLI's JSON, user text is escaped."""
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from vemsvarar import data
from vemsvarar.__main__ import best_model
from vemsvarar.web import make_handler


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        model = best_model().fit(*data.load())
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(model, 0.5))
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path):
        with urlopen(self.base + path, timeout=5) as r:
            return r.status, r.headers.get("Content-Type"), r.read().decode("utf-8")

    def test_empty_page(self):
        status, ctype, body = self.get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertNotIn("Troligast", body)

    def test_page_with_question(self):
        _, _, body = self.get("/?q=" + quote("Hur ansöker jag om studiemedel?"))
        self.assertIn("<strong>CSN</strong>", body)

    def test_page_abstains(self):
        _, _, body = self.get("/?q=xyzzy+plugh")
        self.assertIn("Osäker", body)

    def test_user_text_is_escaped(self):
        _, _, body = self.get("/?q=" + quote("<script>alert(1)</script> studielån"))
        self.assertNotIn("<script>alert(1)</script>", body)
        self.assertIn("&lt;script&gt;", body)

    def test_api_matches_cli_json_shape(self):
        _, ctype, body = self.get("/api/route?q=" + quote("Jag vill överklaga mitt utvisningsbeslut"))
        self.assertIn("application/json", ctype)
        payload = json.loads(body)
        self.assertEqual(payload["authority"], "Migrationsverket")
        self.assertEqual(set(payload), {"question", "authority", "abstained", "confidence", "ranked", "reasons"})

    def test_api_requires_a_question_and_unknown_paths_404(self):
        for path, code in (("/api/route", 400), ("/nope", 404)):
            with self.assertRaises(HTTPError) as ctx:
                self.get(path)
            self.assertEqual(ctx.exception.code, code)


if __name__ == "__main__":
    unittest.main()
