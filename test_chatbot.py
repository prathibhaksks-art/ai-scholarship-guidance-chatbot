"""Unit and integration tests for the AI Scholarship Guidance Chatbot."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from app import create_server
from chatbot.engine import ScholarshipChatbot
from chatbot.nlu import IntentClassifier, StudentProfile, extract_profile_updates
from chatbot.recommender import ScholarshipRecommender


class TestNLU(unittest.TestCase):
    def setUp(self) -> None:
        self.classifier = IntentClassifier()

    def test_profile_extraction_origin_destination_and_cgpa(self) -> None:
        updates = extract_profile_updates(
            "I am from India with 8.5 CGPA looking for fully funded AI Masters in Germany"
        )
        self.assertEqual(updates.get("nationality"), "india")
        self.assertEqual(updates.get("country"), "germany")
        self.assertEqual(updates.get("degree"), "masters")
        self.assertEqual(updates.get("field"), "artificial intelligence")
        self.assertEqual(updates.get("funding_preference"), "full")
        self.assertEqual(updates.get("gpa"), 3.4)

    def test_profile_extraction_percentage_and_women(self) -> None:
        updates = extract_profile_updates("Female B.Tech computer science student with 85% in India")
        self.assertEqual(updates.get("degree"), "bachelors")
        self.assertEqual(updates.get("field"), "computer science")
        self.assertEqual(updates.get("focus_group"), "women")
        self.assertAlmostEqual(float(updates["gpa"]), 3.4, places=2)

    def test_intent_classification(self) -> None:
        self.assertEqual(self.classifier.predict("hello")[0], "greeting")
        self.assertEqual(self.classifier.predict("How to write a strong SOP?")[0], "guidance")
        self.assertEqual(self.classifier.predict("Compare Chevening and Fulbright")[0], "compare_scholarships")
        self.assertEqual(self.classifier.predict("Tell me about Erasmus Mundus")[0], "scholarship_details")
        self.assertEqual(self.classifier.predict("Reset my profile")[0], "reset_profile")
        self.assertEqual(
            self.classifier.predict("Find PhD scholarships in machine learning in Canada")[0],
            "find_scholarships",
        )


class TestRecommenderAndChatbot(unittest.TestCase):
    def setUp(self) -> None:
        self.recommender = ScholarshipRecommender()
        self.bot = ScholarshipChatbot(use_llm=False)

    def test_recommender_filters_phd_and_canada(self) -> None:
        profile = StudentProfile(degree="phd", field="artificial intelligence", country="canada", gpa=3.8)
        matches = self.recommender.recommend("PhD AI fellowship in Canada", profile=profile, top_k=5)
        self.assertTrue(len(matches) > 0)
        top_ids = [m.scholarship["id"] for m in matches[:3]]
        self.assertIn("vanier-cgs-canada", top_ids)
        for m in matches:
            self.assertIn("phd", m.scholarship["degrees"])

    def test_recommender_europe_germany_masters(self) -> None:
        profile = StudentProfile(degree="masters", field="artificial intelligence", country="germany", funding_preference="full")
        matches = self.recommender.recommend("Masters in AI Germany", profile=profile, top_k=5)
        top_ids = [m.scholarship["id"] for m in matches[:3]]
        self.assertIn("daad-epos-stem", top_ids)
        self.assertIn("erasmus-mundus", top_ids)

    def test_multi_turn_chatbot_conversation(self) -> None:
        r1 = self.bot.reply("Hi")
        self.assertEqual(r1.intent, "greeting")

        r2 = self.bot.reply("I am from India with 3.8 GPA looking for AI Masters in Europe")
        self.assertEqual(r2.intent, "find_scholarships")
        self.assertEqual(r2.profile["degree"], "masters")
        self.assertEqual(r2.profile["country"], "europe")
        self.assertTrue(len(r2.scholarships) > 0)

        r3 = self.bot.reply("How do I write a strong SOP?")
        self.assertEqual(r3.intent, "guidance")
        self.assertIn("Statement of Purpose", r3.reply)

        r4 = self.bot.reply("Compare Chevening and Fulbright")
        self.assertEqual(r4.intent, "compare_scholarships")
        self.assertIn("Chevening", r4.reply)
        self.assertIn("Fulbright", r4.reply)

        r5 = self.bot.reply("Reset my profile")
        self.assertEqual(r5.intent, "reset_profile")
        self.assertIsNone(r5.profile["degree"])


class TestWebServerAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = create_server("127.0.0.1", 0)
        cls.port = cls.server.server_port
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path: str) -> tuple[int, bytes]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=5) as resp:
            return resp.status, resp.read()

    def _post_json(self, path: str, payload: dict) -> tuple[int, dict]:
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_index_and_health(self) -> None:
        status, html = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"ScholarAI", html)

        h_status, h_body = self._get("/api/health")
        self.assertEqual(h_status, 200)
        health = json.loads(h_body.decode("utf-8"))
        self.assertEqual(health["status"], "ok")
        self.assertGreaterEqual(health["scholarship_count"], 20)

    def test_chat_profile_and_reset_endpoints(self) -> None:
        status, chat_resp = self._post_json(
            "/api/chat",
            {"session_id": "test-sess", "message": "Find fully funded PhD AI scholarships in USA"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(chat_resp["intent"], "find_scholarships")
        self.assertEqual(chat_resp["profile"]["degree"], "phd")
        self.assertTrue(len(chat_resp["scholarships"]) > 0)

        p_status, p_resp = self._post_json(
            "/api/profile",
            {"session_id": "test-sess", "profile": {"gpa": 3.9, "nationality": "india"}},
        )
        self.assertEqual(p_status, 200)
        self.assertEqual(p_resp["profile"]["gpa"], 3.9)
        self.assertEqual(p_resp["profile"]["nationality"], "india")

        r_status, r_resp = self._post_json("/api/reset", {"session_id": "test-sess"})
        self.assertEqual(r_status, 200)
        self.assertIsNone(r_resp["profile"]["degree"])

    def test_static_path_traversal_blocked(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/static/../app.py")
        code = ctx.exception.code
        ctx.exception.close()
        self.assertIn(code, (403, 404))


if __name__ == "__main__":
    unittest.main()
