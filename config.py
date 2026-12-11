"""Shared starting settings for the three-skill tutoring experiments.

These defaults define an experiment candidate, not a validated educational model.
Check simulator learning curves and training convergence before final evaluation.
"""

# The student simulator tracks these fraction skills independently. This is a
# simplifying assumption: prerequisites and transfer between skills are omitted.
# FractionQuestionBank supplies rule-generated mathematical items for these skills.
TOPICS = ("fraction_add_subtract", "fraction_multiply", "fraction_divide")
TOPIC_LABELS = {
    "fraction_add_subtract": "Fraction addition and subtraction",
    "fraction_multiply": "Fraction multiplication",
    "fraction_divide": "Fraction division",
}
DIFFICULTIES = ("easy", "medium", "hard")
PRACTICE_BUDGET = 18
PRACTICE_BUDGETS = (9, 18, 27)
TRAINING_EPISODES = 15_000
EVALUATION_STUDENTS = 250
TRAINING_RUNS = 5
FIRST_SEED = 42
