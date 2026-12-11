"""Independently check fraction arithmetic, item rules, and content separation."""

from collections import Counter
from fractions import Fraction
from math import gcd, lcm
import operator
import re
import unittest

from config import DIFFICULTIES, TOPICS
from question_bank import FractionQuestionBank
from tutoring import Question


EXPRESSION = re.compile(r"Compute \((\d+/\d+)\) ([+*/-]) \((\d+/\d+)\)\.")
OPERATIONS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}


class FractionQuestionBankTests(unittest.TestCase):
    def unpack(self, question):
        match = EXPRESSION.fullmatch(question.text)
        self.assertIsNotNone(match, question.text)
        first, operation, second = match.groups()
        left, right = Fraction(first), Fraction(second)
        for written, value in ((first, left), (second, right)):
            numerator, denominator = map(int, written.split("/"))
            self.assertGreater(value, 0)
            self.assertLess(value, 1)
            self.assertEqual(gcd(numerator, denominator), 1)
        return left, operation, right

    def content_key(self, question):
        left, operation, right = self.unpack(question)
        if operation in ("+", "*"):
            left, right = sorted((left, right))
        return operation, left, right

    def assert_question_rule(self, question):
        left, operation, right = self.unpack(question)
        # Recompute with Fraction directly, without using the bank's solver/checker.
        expected = OPERATIONS[operation](left, right)
        self.assertGreater(expected, 0)
        self.assertEqual(Fraction(question.reference_answer), expected)
        self.assertEqual(question.reference_answer, str(expected))

        difficulty = question.difficulty
        if question.topic == "fraction_add_subtract":
            self.assertIn(operation, ("+", "-"))
            first, second = left.denominator, right.denominator
            if difficulty == "easy":
                self.assertEqual(first, second)
            elif difficulty == "medium":
                self.assertNotEqual(first, second)
                self.assertTrue(first % second == 0 or second % first == 0)
                self.assertLessEqual(max(first, second), 12)
            else:
                self.assertNotEqual(first % second, 0)
                self.assertNotEqual(second % first, 0)
                self.assertGreaterEqual(lcm(first, second), 24)
        elif question.topic == "fraction_multiply":
            self.assertEqual(operation, "*")
            cancellation = (
                gcd(left.numerator, right.denominator),
                gcd(right.numerator, left.denominator),
            )
            if difficulty == "easy":
                self.assertEqual((left.numerator, right.numerator), (1, 1))
            elif difficulty == "medium":
                self.assertTrue(left.numerator > 1 or right.numerator > 1)
                self.assertIn(1, cancellation)
            else:
                self.assertTrue(all(factor > 1 for factor in cancellation))
        elif question.topic == "fraction_divide":
            self.assertEqual(operation, "/")
            self.assertNotEqual(left, right)
            cancellation = (
                gcd(left.numerator, right.numerator),
                gcd(right.denominator, left.denominator),
            )
            if difficulty == "easy":
                self.assertEqual((left.numerator, right.numerator), (1, 1))
            elif difficulty == "medium":
                self.assertTrue(left.numerator > 1 or right.numerator > 1)
                self.assertIn(1, cancellation)
            else:
                self.assertTrue(all(factor > 1 for factor in cancellation))
                self.assertNotEqual(left.numerator, right.numerator)
                self.assertNotEqual(left.denominator, right.denominator)
                self.assertNotEqual(expected.denominator, 1)
        else:
            self.fail(f"Unexpected skill: {question.topic}")

    def reserve_forms(self, bank):
        return (
            bank.assessment("pretest", items_per_action=12),
            bank.assessment("training-posttest", items_per_action=12),
            bank.assessment("evaluation-posttest", items_per_action=12),
            bank.assessment("training-probe", items_per_action=1),
        )

    def test_all_nine_item_classes_have_correct_exact_answers_and_rule_coverage(self):
        bank = FractionQuestionBank()
        expected_actions = {(topic, level) for topic in TOPICS for level in DIFFICULTIES}
        self.assertEqual(set(bank.actions), expected_actions)
        questions = bank.assessment("arithmetic-audit", items_per_action=12)
        self.assertEqual(len(questions), 108)
        self.assertEqual(len({question.id for question in questions}), 108)
        counts = Counter((question.topic, question.difficulty) for question in questions)
        self.assertEqual(counts, Counter({action: 12 for action in expected_actions}))
        operations_by_level = {level: Counter() for level in DIFFICULTIES}
        for question in questions:
            with self.subTest(question=question.text, action=(question.topic, question.difficulty)):
                self.assert_question_rule(question)
                if question.topic == "fraction_add_subtract":
                    operations_by_level[question.difficulty][self.unpack(question)[1]] += 1
        for counts in operations_by_level.values():
            self.assertEqual(counts, Counter({"+": 6, "-": 6}))

    def test_assessments_and_practice_are_disjoint_by_actual_expression(self):
        bank = FractionQuestionBank()
        forms = self.reserve_forms(bank)
        all_reserved = set()
        all_ids = set()
        for form in forms:
            contents = {self.content_key(question) for question in form}
            self.assertEqual(len(contents), len(form))
            self.assertTrue(all_reserved.isdisjoint(contents))
            self.assertTrue(all_ids.isdisjoint(question.id for question in form))
            all_reserved.update(contents)
            all_ids.update(question.id for question in form)
        bank.reset(493)
        practice_ids = set()
        for action in bank.actions:
            # A policy may allocate the complete largest budget to one action.
            questions = [bank.get_question(*action) for _ in range(27)]
            contents = {self.content_key(question) for question in questions}
            self.assertEqual(len(contents), 27)
            self.assertTrue(contents.isdisjoint(all_reserved))
            for question in questions:
                self.assertNotIn(question.id, all_ids | practice_ids)
                practice_ids.add(question.id)
                self.assert_question_rule(question)
            if action[0] == "fraction_add_subtract":
                operations = [self.unpack(question)[1] for question in questions]
                self.assertTrue(all(first != second for first, second in zip(operations, operations[1:])))
                self.assertEqual(sorted(Counter(operations).values()), [13, 14])

    def test_seed_replay_and_cached_assessment_do_not_change_practice(self):
        bank = FractionQuestionBank()
        original_form = bank.assessment("pretest", items_per_action=12)
        self.assertEqual(original_form, bank.assessment("pretest", items_per_action=12))
        actions = (*bank.actions, *reversed(bank.actions), *bank.actions)
        bank.reset(173)
        first = [bank.get_question(*action) for action in actions]
        bank.reset(173)
        self.assertEqual(original_form, bank.assessment("pretest", items_per_action=12))
        replay = [bank.get_question(*action) for action in actions]
        self.assertEqual(first, replay)
        bank.reset(174)
        other = [bank.get_question(*action) for action in actions]
        self.assertNotEqual([question.text for question in first], [question.text for question in other])
        # Late additions must fail explicitly rather than silently overlap practice.
        with self.assertRaises(ValueError):
            bank.assessment("late-form", items_per_action=12)
        self.assertEqual(original_form, bank.assessment("pretest", items_per_action=12))

    def test_bank_seed_reproduces_forms_independently_of_practice_reset_seed(self):
        first = FractionQuestionBank(seed=42)
        second = FractionQuestionBank(seed=42)
        different = FractionQuestionBank(seed=43)
        first.reset(101)
        second.reset(202)
        different.reset(101)
        first_forms = self.reserve_forms(first)
        second_forms = self.reserve_forms(second)
        different_forms = self.reserve_forms(different)
        self.assertEqual(first_forms, second_forms)
        self.assertNotEqual(
            [[question.text for question in form] for form in first_forms],
            [[question.text for question in form] for form in different_forms],
        )

    def test_answer_checker_accepts_equivalence_and_rejects_bad_inputs(self):
        bank = FractionQuestionBank()
        for question in bank.assessment("grading-audit", items_per_action=2):
            left, operation, right = self.unpack(question)
            expected = OPERATIONS[operation](left, right)
            self.assertTrue(bank.check_answer(question, expected))
            self.assertTrue(bank.check_answer(question, str(expected)))
            self.assertTrue(bank.check_answer(
                question, f"{expected.numerator * 7}/{expected.denominator * 7}",
            ))
            self.assertFalse(bank.check_answer(question, expected + 1))
            self.assertFalse(bank.check_answer(question, True))
            self.assertFalse(bank.check_answer(question, False))
            self.assertFalse(bank.check_answer(question, float(expected)))
            for invalid in ("", "1/0", "nan", "inf", "1/2/3", "wrong", None):
                self.assertFalse(bank.check_answer(question, invalid))
        decimal = Question(
            "decimal-fixture", "fraction_add_subtract", "medium",
            "Compute (1/2) + (1/4).", "3/4",
        )
        self.assertTrue(bank.check_answer(decimal, "0.75"))
        self.assertTrue(bank.check_answer(decimal, "6/8"))
        self.assertFalse(bank.check_answer(decimal, "0.7501"))
        integer = Question(
            "integer-fixture", "fraction_divide", "easy",
            "Compute (1/2) / (1/4).", "2",
        )
        self.assertTrue(bank.check_answer(integer, 2))
        self.assertFalse(bank.check_answer(integer, 3))

    def test_invalid_requests_do_not_silently_change_the_requested_scope(self):
        bank = FractionQuestionBank()
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count), self.assertRaises((ValueError, TypeError)):
                bank.assessment("invalid-size", items_per_action=count)
        with self.assertRaises((ValueError, TypeError)):
            bank.assessment("", items_per_action=12)
        before = bank.assessment("fixed-form", items_per_action=12)
        with self.assertRaises(ValueError):
            bank.assessment("fixed-form", items_per_action=10)
        self.assertEqual(before, bank.assessment("fixed-form", items_per_action=12))
        bank.reset(50)
        with self.assertRaises(ValueError):
            bank.get_question("unknown-skill", "easy")
        with self.assertRaises(ValueError):
            bank.get_question(TOPICS[0], "unknown-level")


if __name__ == "__main__":
    unittest.main()
