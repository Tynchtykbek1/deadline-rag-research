import unittest

from progressive_answer_poc import extractive_candidate, question_intent


def evidence(*texts):
    return [{"doc_id": f"d{i}", "text": text} for i, text in enumerate(texts, 1)]


class ProgressiveExtractorTests(unittest.TestCase):
    def test_detects_four_intents(self):
        self.assertEqual(question_intent("What is this condition?"), "definition")
        self.assertEqual(question_intent("What causes this condition?"), "cause")
        self.assertEqual(question_intent("What are the symptoms of this condition?"), "symptoms")
        self.assertEqual(question_intent("How is this condition inherited?"), "inheritance")

    def test_definition_prefers_definition_over_prevalence(self):
        result = extractive_candidate(
            "What is this condition?",
            evidence(
                "The prevalence of this condition is unknown.",
                "This condition is a genetic disorder that affects development.",
            ),
        )
        self.assertEqual(result["text"], "This condition is a genetic disorder that affects development.")
        self.assertEqual(result["source_id"], "d2")
        self.assertEqual(result["intent"], "definition")

    def test_scores_cause_symptom_and_inheritance_sentences(self):
        cases = (
            ("What causes this condition?", "Mutations in the FGD1 gene cause this condition.", "cause"),
            (
                "What are the symptoms of this condition?",
                "Common symptoms of this condition include seizures and weakness.",
                "symptoms",
            ),
            ("How is this condition inherited?", "This condition is inherited in an autosomal recessive pattern.", "inheritance"),
        )
        for query, sentence, intent in cases:
            with self.subTest(intent=intent):
                result = extractive_candidate(query, evidence(sentence))
                self.assertEqual(result["text"], sentence)
                self.assertEqual(result["intent"], intent)
                self.assertEqual(result["source_id"], "d1")

    def test_rejects_titles_resources_and_abstains(self):
        result = extractive_candidate(
            "What is this condition?",
            evidence(
                "This condition",
                "Resources: visit https://example.test for more information.",
                "The condition may be discussed in several settings.",
            ),
        )
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
