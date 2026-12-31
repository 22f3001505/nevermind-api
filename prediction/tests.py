"""Quiz validation, public response fields and persistence checks."""
from unittest.mock import patch

from django.test import SimpleTestCase, TestCase

from .models import QuizAttempt

from .serializers import QuizSubmissionSerializer


class QuizSubmissionTests(SimpleTestCase):
    @staticmethod
    def payload(size=20):
        return {"answers": [
            {"question_id": i + 1, "selected_option": i % 4}
            for i in range(size)
        ]}

    def test_minimum_and_full_quizzes_are_accepted(self):
        for size in (10, 20):
            with self.subTest(size=size):
                quiz = QuizSubmissionSerializer(data=self.payload(size))
                self.assertTrue(quiz.is_valid(), quiz.errors)
                self.assertEqual(len(quiz.validated_data["answers"]), size)

    def test_duplicate_cannot_count_towards_minimum(self):
        payload = self.payload(10)
        payload["answers"][-1]["question_id"] = 1
        quiz = QuizSubmissionSerializer(data=payload)
        self.assertFalse(quiz.is_valid())
        self.assertIn("Duplicate question IDs", str(quiz.errors["answers"]))

    def test_short_quiz_is_rejected(self):
        quiz = QuizSubmissionSerializer(data=self.payload(9))
        self.assertFalse(quiz.is_valid())
        self.assertIn("At least 10", str(quiz.errors["answers"]))

    def test_bounds_are_checked_on_individual_answers(self):
        for field, value in (("question_id", 0), ("question_id", 21),
                             ("selected_option", -1), ("selected_option", 4)):
            with self.subTest(field=field, value=value):
                payload = self.payload()
                payload["answers"][0][field] = value
                quiz = QuizSubmissionSerializer(data=payload)
                self.assertFalse(quiz.is_valid())
                self.assertIn(field, quiz.errors["answers"][0])


class QuizEndpointTests(TestCase):
    def test_questions_expose_choices_without_scoring_weights(self):
        response = self.client.get("/api/quiz/questions/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["total"], 20)
        self.assertCountEqual([q["id"] for q in data["questions"]], range(1, 21))
        for question in data["questions"]:
            self.assertEqual([item["index"] for item in question["options"]], list(range(4)))
            for option in question["options"]:
                self.assertEqual(set(option), {"index", "label"})

    @patch("prediction.views.calculate_skills")
    def test_duplicate_stops_before_scoring_and_storage(self, score):
        payload = QuizSubmissionTests.payload(10)
        payload["answers"][-1]["question_id"] = 1
        response = self.client.post("/api/quiz/submit/", payload, content_type="application/json")
        self.assertEqual(response.status_code, 400)
        self.assertIn("Duplicate question IDs", str(response.json()["answers"]))
        score.assert_not_called()
        self.assertFalse(QuizAttempt.objects.exists())

    @patch("prediction.views.predict_all_careers")
    @patch("prediction.views.predict_careers")
    def test_saved_scores_and_roadmap_match_response(self, predict, predict_all):
        # Keep model training out of the request and database contract test.
        predict.return_value = [
            {"career": "Frontend Developer", "confidence": 0.85, "rank": 1},
            {"career": "Backend Developer", "confidence": 0.1, "rank": 2},
            {"career": "Data Analyst", "confidence": 0.05, "rank": 3},
        ]
        predict_all.return_value = [item.copy() for item in predict.return_value]
        payload = QuizSubmissionTests.payload()
        response = self.client.post("/api/quiz/submit/", payload, content_type="application/json")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        attempt = QuizAttempt.objects.get(pk=data["quiz_id"])
        self.assertEqual(attempt.answers, payload["answers"])
        self.assertEqual(len(data["skills"]), 10)
        self.assertTrue(all(0 <= value <= 1 for value in data["skills"].values()))
        self.assertEqual(attempt.skill_profile.to_dict(), data["skills"])
        self.assertEqual(attempt.career_result.results, data["top_careers"])
        self.assertEqual(data["roadmap"]["career"], attempt.career_result.top_career)
        self.assertTrue(data["roadmap"]["roadmap"])
