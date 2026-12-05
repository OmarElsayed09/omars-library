import unittest

from rag.generation.quality import quality_issue


class CitationQualityTests(unittest.TestCase):
    def test_unretrieved_reference_is_rejected(self):
        self.assertTrue(quality_issue("An unsupported claim [1].", "en", 0, "Explain gravity"))

    def test_valid_reference_and_uncited_general_answer_pass(self):
        self.assertEqual(quality_issue("The workshop is upstairs [1].", "en", 1, "Where is it?"), "")
        self.assertEqual(quality_issue("Gravity attracts masses.", "en", 0, "Explain gravity"), "")
