import unittest
from context_only_eval import evaluate, occurs_once, parse_prediction, v1


def score(rows, prediction):
    return evaluate(v1.bio_sentence(rows), parse_prediction(prediction))


class ScoringRegressionTests(unittest.TestCase):
    def test_apostrophe_tokenization_does_not_destroy_correct_entity(self):
        r=score([('Addison','B-Disease'),("'",'I-Disease'),('s','I-Disease'),('disease','I-Disease'),('.','O')],"<Disease>Addison's disease</Disease>.")
        self.assertEqual((r['gold'],r['predicted'],r['tp']),(1,1,1))

    def test_missing_trailing_gold_is_false_negative(self):
        r=score([('The','O'),('patient','O'),('has','O'),('diabetes','B-Disease'),('and','O'),('hypertension','B-Disease'),('.','O')],
                'The patient has <Disease>diabetes</Disease> and')
        self.assertEqual((r['gold'],r['predicted'],r['tp'],r['fn']),(2,1,1,1))

    def test_wrong_context_cannot_relocate_to_unannotated_output_occurrence(self):
        r=score([('Abdomen:','O'),('soft','O'),('Extremities:','O'),('warm','B-Disease')],
                'Body <Disease>warm</Disease> Extremities: warm')
        self.assertEqual((r['gold'],r['predicted'],r['tp']),(1,1,0))

    def test_bare_entity_in_unrelated_rewrite_is_not_relocated(self):
        r=score([('The','O'),('patient','O'),('has','O'),('pain','B-Disease'),('.','O')],
                '<Disease>pain</Disease>less unrelated output')
        self.assertEqual(r['tp'],0)

    def test_overlapping_matches_are_not_unique(self):
        self.assertFalse(occurs_once('aaa','aa'))
        self.assertFalse(occurs_once('aaaaaaaaaaaaaaaaa','aaaaaaaaaaaaaaaa'))

    def test_empty_prediction_retains_complete_gold(self):
        r=score([('pain','B-Disease')],'')
        self.assertEqual((r['gold'],r['predicted'],r['tp'],r['fn']),(1,0,0,1))

    def test_hallucinated_entity_counts_as_fp(self):
        r=score([('normal','O')],'<Disease>pain</Disease>')
        self.assertEqual((r['gold'],r['predicted'],r['tp'],r['fp']),(0,1,0,1))

    def test_wrong_boundary_cannot_match(self):
        r=score([('TIBC','B-Disease'),('low','I-Disease'),('.','O')],'TIBC <Disease>low</Disease>.')
        self.assertEqual((r['tp'],r['fp'],r['fn']),(0,1,1))

    def test_wrong_type_cannot_match(self):
        r=score([('pain','B-Disease')],'<Treatment>pain</Treatment>')
        self.assertEqual(r['tp'],0)

    def test_literal_less_than_does_not_consume_later_entity(self):
        r=score([('value','O'),('<','O'),('0.1','O'),(';','O'),('pain','B-Disease')],
                'value < 0.1; <Disease>pain</Disease>')
        self.assertEqual(r['tp'],1)

    def test_nested_tags_do_not_become_true_positive(self):
        r=score([('pain','B-Disease')],'<Disease><Disease>pain</Disease></Disease>')
        self.assertEqual((r['gold'],r['predicted'],r['tp']),(1,2,0))

    def test_mismatched_closing_tag_invalidates_its_entity(self):
        r=score([('pain','B-Disease')],'<Disease>pain</Treatment></Disease>')
        self.assertEqual((r['predicted'],r['tp']),(1,0))

    def test_malformed_neighbor_does_not_cancel_valid_entity(self):
        r=score([('pain','B-Disease'),('fever','B-Disease')],'<Disease>pain</Treatment></Disease> <Disease>fever</Disease>')
        self.assertEqual((r['predicted'],r['tp']),(2,1))

    def test_repetition_does_not_create_extra_true_positives(self):
        r=score([('The','O'),('patient','O'),('has','O'),('pain','B-Disease'),('.','O')],
                'The patient has <Disease>pain</Disease>. <Disease>pain</Disease>')
        self.assertEqual((r['gold'],r['predicted'],r['tp']),(1,2,1))


if __name__=='__main__':
    unittest.main()
