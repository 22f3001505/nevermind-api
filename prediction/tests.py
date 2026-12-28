"""Regression checks for quiz validation before inference or persistence."""
from django.test import SimpleTestCase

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
