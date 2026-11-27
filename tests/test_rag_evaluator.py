import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import rag_evaluator


class TestRefusalDetection(unittest.TestCase):
    def test_detect_refusal_case_insensitive(self):
        self.assertTrue(rag_evaluator.detect_refusal("Sorry, I CANNOT ANSWER that question."))
        self.assertTrue(rag_evaluator.detect_refusal("This detail is Not Mentioned In The Document."))
        self.assertTrue(rag_evaluator.detect_refusal("I'm Unable To Answer based on the context."))

    def test_detect_refusal_normal_answer(self):
        self.assertFalse(rag_evaluator.detect_refusal("Photosynthesis converts light energy into chemical energy."))


class TestLLMJudge(unittest.TestCase):
    def test_llm_judge_strips_markdown_fences_and_parses_json(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text='```json\n{"groundedness": 0.9, "correctness": null, "reason": "Supported by context."}\n```'
        )

        with patch.object(rag_evaluator, "client", mock_client):
            result = rag_evaluator.llm_judge(
                question="What is RAG?",
                context="RAG stands for Retrieval-Augmented Generation.",
                answer="RAG stands for Retrieval-Augmented Generation.",
                reference_answer=None,
            )

        self.assertEqual(
            result,
            {"groundedness": 0.9, "correctness": None, "reason": "Supported by context."},
        )
        call_kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(call_kwargs["model"], rag_evaluator.MODEL)
        self.assertIn("Not provided", call_kwargs["contents"])

    def test_llm_judge_plain_fences(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = SimpleNamespace(
            text='```\n{"groundedness": 1.0, "correctness": 1.0, "reason": "Exact match."}\n```'
        )

        with patch.object(rag_evaluator, "client", mock_client):
            result = rag_evaluator.llm_judge(
                question="Capital of France?",
                context="Paris is the capital of France.",
                answer="Paris.",
                reference_answer="Paris",
            )

        self.assertEqual(result["groundedness"], 1.0)
        self.assertEqual(result["correctness"], 1.0)


class TestEndToEndEvaluation(unittest.TestCase):
    def test_evaluate_question_calculate_summary_and_display(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            SimpleNamespace(
                text='```json\n{"groundedness": 1.0, "correctness": 1.0, "reason": "Fully grounded and accurate."}\n```'
            ),
            SimpleNamespace(
                text='{"groundedness": 1.0, "correctness": null, "reason": "Proper refusal."}'
            ),
        ]

        docs_q1 = [
            {"id": "doc1", "text": "Mitochondria are the powerhouse of the cell."},
            {"id": "doc2", "text": "Cells contain organelles."},
        ]
        docs_q2 = [
            {"id": "doc3", "text": "Unrelated topic."},
        ]

        with patch.object(rag_evaluator, "client", mock_client):
            r1 = rag_evaluator.evaluate_question(
                question="What is the powerhouse of the cell?",
                retrieved_docs=docs_q1,
                answer="Mitochondria are the powerhouse of the cell.",
                relevant_doc_ids=["doc1"],
                reference_answer="Mitochondria",
                k=5,
                cost=0.001,
                delay=0.5,
            )
            r2 = rag_evaluator.evaluate_question(
                question="Who won the 1990 World Cup?",
                retrieved_docs=docs_q2,
                answer="I cannot answer based on the provided text.",
                relevant_doc_ids=["doc9"],
                reference_answer=None,
                k=5,
                cost=0.002,
                delay=1.5,
            )

        self.assertEqual(
            set(r1.keys()),
            {
                "question",
                "hit_rate_at_k",
                "mrr",
                "groundedness",
                "correctness",
                "refusal",
                "cost",
                "delay_seconds",
                "judge_reason",
            },
        )
        self.assertEqual(r1["hit_rate_at_k"], 1)
        self.assertEqual(r1["mrr"], 1.0)
        self.assertEqual(r1["refusal"], 0)
        self.assertIs(type(r1["refusal"]), int)

        self.assertEqual(r2["hit_rate_at_k"], 0)
        self.assertEqual(r2["mrr"], 0.0)
        self.assertEqual(r2["refusal"], 1)
        self.assertIsNone(r2["correctness"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            summary = rag_evaluator.display_results([r1, r2])
        output = buf.getvalue()

        self.assertIn("========== RAG EVALUATION ==========", output)
        self.assertIn("========== FINAL SUMMARY ==========", output)
        self.assertEqual(summary["Hit Rate at K"], 0.5)
        self.assertEqual(summary["MRR"], 0.5)
        self.assertEqual(summary["Groundedness"], 1.0)
        self.assertEqual(summary["Correctness"], 1.0)
        self.assertEqual(summary["Refusal Rate"], 0.5)
        self.assertAlmostEqual(summary["Average Cost"], 0.0015)
        self.assertAlmostEqual(summary["Average Delay (seconds)"], 1.0)
        self.assertEqual(summary["Total Questions"], 2)

    def test_calculate_summary_all_none_metric(self):
        results = [
            {
                "question": "Q1",
                "hit_rate_at_k": 1,
                "mrr": 1.0,
                "groundedness": 0.8,
                "correctness": None,
                "refusal": 0,
                "cost": 0.0,
                "delay_seconds": 0.2,
                "judge_reason": "ok",
            }
        ]
        summary = rag_evaluator.calculate_summary(results)
        self.assertIsNone(summary["Correctness"])
        self.assertEqual(summary["Total Questions"], 1)


if __name__ == "__main__":
    unittest.main()
