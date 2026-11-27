import json
import threading
import unittest
import urllib.error
import urllib.request

import app


class TestDashboardApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = app.create_server("127.0.0.1", 0)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=2)

    def test_allow_reuse_address_enabled(self):
        self.assertTrue(self.server.allow_reuse_address)

    def test_get_dashboard_html(self):
        with urllib.request.urlopen(f"{self.base_url}/") as resp:
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers.get("Content-Type", ""))
            html = resp.read().decode("utf-8")
            self.assertIn("Offline RAG Evaluator", html)
            self.assertIn("/api/evaluate", html)
            self.assertIn("/api/query", html)

    def test_get_api_evaluate(self):
        with urllib.request.urlopen(f"{self.base_url}/api/evaluate") as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertIn("summary", data)
        self.assertIn("results", data)
        self.assertEqual(len(data["results"]), 4)
        self.assertEqual(data["summary"]["Total Questions"], 4)
        self.assertEqual(data["summary"]["Average Cost"], 0.0)
        for key in (
            "Hit Rate at K",
            "MRR",
            "Groundedness",
            "Correctness",
            "Refusal Rate",
            "Average Cost",
            "Average Delay (seconds)",
        ):
            self.assertIn(key, data["summary"])

    def test_post_api_query_valid(self):
        payload = json.dumps(
            {
                "question": "What do mitochondria produce during cellular respiration?",
                "relevant_doc_ids": ["doc1"],
                "reference_answer": "Mitochondria produce ATP energy through cellular respiration.",
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/query",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode("utf-8"))

        self.assertEqual(data["hit_rate_at_k"], 1)
        self.assertEqual(data["mrr"], 1.0)
        self.assertEqual(data["groundedness"], 1.0)
        self.assertGreater(data["correctness"], 0.8)
        self.assertEqual(data["refusal"], 0)
        self.assertEqual(data["cost"], 0.0)
        self.assertGreaterEqual(data["delay_seconds"], 0.0)
        self.assertTrue(len(data["retrieved_docs"]) > 0)
        self.assertIn("mitochondria", data["answer"].lower())

    def test_post_api_query_invalid_missing_question(self):
        payload = json.dumps({"question": "   "}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/query",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
