"""Checkpoint choice, repetition and citation rules. No model needed."""
import numpy as np

from src.compare_results import cited_articles, is_looping, permutation_test
from src.dev_check import choose


def result(step, bad):
    return {"adapter": f"run/checkpoint-{step}" if step > 0 else "sft", "step": step, "loop_or_cut": bad}


def test_best_judge_score_among_checkpoints_that_do_not_repeat_more_than_sft():
    results = [result(-1, 3), result(10, 3), result(20, 1), result(30, 4)]
    scores = {"run/checkpoint-10": 4.2, "run/checkpoint-20": 4.4, "run/checkpoint-30": 4.9}
    assert choose(results, scores)["step"] == 20


def test_ties_go_to_the_earlier_checkpoint():
    results = [result(-1, 3), result(10, 0), result(20, 0)]
    assert choose(results, {"run/checkpoint-10": 4.0, "run/checkpoint-20": 4.0})["step"] == 10


def test_fewest_bad_answers_when_no_checkpoint_is_eligible():
    assert choose([result(-1, 0), result(10, 5), result(20, 2), result(30, 2)], {})["step"] == 20


def test_looping_ignores_numbers():
    assert is_looping(" ".join(f"under Article 82({i}) of the GDPR," for i in range(133, 145)))
    assert not is_looping("Article 5 sets out the principles. Article 6 lists the lawful bases for processing.")


def test_cited_articles():
    assert cited_articles("Article 6(1)(f), Art. 9 and Articles 12, 13 and 14") == {6, 9, 12, 13, 14}


def test_permutation_test():
    rng = np.random.default_rng(0)
    assert permutation_test([0, 0, 0], 1000, rng) == 1.0
    assert permutation_test([1] * 20, 1000, rng) < 0.01
