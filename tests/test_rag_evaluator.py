import io
import unittest
from contextlib import redirect_stdout

import rag_evaluator


SAMPLE_KB = [
    {
        "id": "doc1",
        "text": "Mitochondria produce ATP energy through cellular respiration in eukaryotic cells.",
    },
    {
        "id": "doc2",
        "text": "Photosynthesis occurs in chloroplasts and converts sunlight into glucose.",
    },
    {
        "id": "doc3",
        "text": "Python lists are mutable sequences, while Python tuples are immutable.",
    },
]


class TestOfflineLocalRAG(unittest.TestCase):
    def test_retrieve_top_k_ranks_relevant_document_first(self):
        docs = rag_evaluator.retrieve_top_k(
            "How do mitochondria produce ATP energy?", SAMPLE_KB, k=2
        )
        self.assertEqual(len(docs), 2)
        self.assertEqual(docs[0]["id"], "doc1")

    def test_local_rag_pipeline_answers_from_context(self):
        result = rag_evaluator.local_rag_pipeline(
            "What happens during photosynthesis in chloroplasts?", SAMPLE_KB, k=2
        )
        self.assertIn("chloroplasts", result["answer"].lower())
        self.assertFalse(rag_evaluator.detect_refusal(result["answer"]))

    def test_local_rag_pipeline_refuses_when_overlap_below_threshold(self):
        result = rag_evaluator.local_rag_pipeline(
            "Who won the 2026 FIFA World Cup?", SAMPLE_KB, k=2, min_overlap=0.15
        )
        self.assertEqual(result["answer"], rag_evaluator.REFUSAL_ANSWER)
        self.assertTrue(rag_evaluator.detect_refusal(result["answer"]))


class TestRefusalDetection(unittest.TestCase):
    def test_detect_refusal_case_insensitive(self):
        self.assertTrue(
            rag_evaluator.detect_refusal("Sorry, I CANNOT ANSWER that question.")
        )
        self.assertTrue(
            rag_evaluator.detect_refusal("This detail is Not Mentioned In The Document.")
        )
        self.assertTrue(
            rag_evaluator.detect_refusal("I'm Unable To Answer based on the context.")
        )

    def test_detect_refusal_normal_answer(self):
        self.assertFalse(
            rag_evaluator.detect_refusal(
                "Photosynthesis converts light energy into chemical energy."
            )
        )


class TestOfflineJudge(unittest.TestCase):
    def test_offline_judge_grounded_with_reference(self):
        result = rag_evaluator.offline_judge(
            question="What do mitochondria produce?",
            context="Mitochondria produce ATP energy through cellular respiration.",
            answer="Mitochondria produce ATP energy.",
            reference_answer="Mitochondria produce ATP energy.",
        )
        self.assertEqual(result["groundedness"], 1.0)
        self.assertEqual(result["correctness"], 1.0)
        self.assertIsInstance(result["reason"], str)

    def test_offline_judge_hallucinated_and_no_reference(self):
        result = rag_evaluator.offline_judge(
            question="What is RAG?",
            context="Mitochondria produce ATP energy.",
            answer="Quantum rockets orbit Jupiter.",
            reference_answer=None,
        )
        self.assertEqual(result["groundedness"], 0.0)
        self.assertIsNone(result["correctness"])

    def test_offline_judge_refusal_returns_full_groundedness(self):
        result = rag_evaluator.offline_judge(
            question="Who won the World Cup?",
            context="Mitochondria produce ATP energy.",
            answer=rag_evaluator.REFUSAL_ANSWER,
            reference_answer=None,
        )
        self.assertEqual(result["groundedness"], 1.0)
        self.assertIsNone(result["correctness"])


class TestEndToEndEvaluation(unittest.TestCase):
    def test_evaluate_question_calculate_summary_and_display(self):
        r1 = rag_evaluator.evaluate_question(
            question="What do mitochondria produce during cellular respiration?",
            knowledge_base=SAMPLE_KB,
            relevant_doc_ids=["doc1"],
            reference_answer="Mitochondria produce ATP energy through cellular respiration.",
            k=2,
        )
        r2 = rag_evaluator.evaluate_question(
            question="Who won the 2026 FIFA World Cup?",
            knowledge_base=SAMPLE_KB,
            relevant_doc_ids=["doc99"],
            reference_answer=None,
            k=2,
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
        self.assertEqual(r1["groundedness"], 1.0)
        self.assertGreater(r1["correctness"], 0.8)
        self.assertEqual(r1["refusal"], 0)
        self.assertIs(type(r1["refusal"]), int)
        self.assertEqual(r1["cost"], 0.0)
        self.assertGreaterEqual(r1["delay_seconds"], 0.0)

        self.assertEqual(r2["hit_rate_at_k"], 0)
        self.assertEqual(r2["mrr"], 0.0)
        self.assertEqual(r2["groundedness"], 1.0)
        self.assertIsNone(r2["correctness"])
        self.assertEqual(r2["refusal"], 1)
        self.assertEqual(r2["cost"], 0.0)

        buf = io.StringIO()
        with redirect_stdout(buf):
            summary = rag_evaluator.display_results([r1, r2])
        output = buf.getvalue()

        self.assertIn("========== RAG EVALUATION ==========", output)
        self.assertIn("========== FINAL SUMMARY ==========", output)
        self.assertIn("Average Cost: 0.0", output)
        self.assertIn("Average Delay (seconds):", output)
        self.assertEqual(summary["Hit Rate at K"], 0.5)
        self.assertEqual(summary["MRR"], 0.5)
        self.assertEqual(summary["Groundedness"], 1.0)
        self.assertGreater(summary["Correctness"], 0.8)
        self.assertEqual(summary["Refusal Rate"], 0.5)
        self.assertEqual(summary["Average Cost"], 0.0)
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
                "delay_seconds": 0.0002,
                "judge_reason": "ok",
            }
        ]
        summary = rag_evaluator.calculate_summary(results)
        self.assertIsNone(summary["Correctness"])
        self.assertEqual(summary["Total Questions"], 1)


if __name__ == "__main__":
    unittest.main()
