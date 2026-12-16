"""The Streamlit page with a stand-in for the model."""
import os
import weakref

import pytest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


class FakeModel:
    alive = weakref.WeakSet()
    fail = False
    long = False
    calls = []

    def __init__(self, model_path="final"):
        if FakeModel.fail:
            raise MemoryError("not enough memory")
        self.model_path = model_path
        FakeModel.alive.add(self)
        FakeModel.calls.append(("load", model_path, len(FakeModel.alive)))  # models in memory

    def reset_cache(self):
        FakeModel.calls.append(("reset",))

    def generate_with_stats(self, prompt, max_new_tokens=512):
        FakeModel.calls.append(("generate", prompt, max_new_tokens))
        return {"text": "Article 33: 72 hours.", "new_tokens": 8, "hit_limit": FakeModel.long}


@pytest.fixture
def page(monkeypatch):
    pytest.importorskip("streamlit")
    import streamlit
    from streamlit.testing.v1 import AppTest

    from src import inference

    monkeypatch.setattr(inference, "GDPRInference", FakeModel)
    streamlit.cache_resource.clear()
    FakeModel.fail = FakeModel.long = False
    FakeModel.calls, FakeModel.alive = [], weakref.WeakSet()
    yield AppTest.from_file(APP, default_timeout=60)
    streamlit.cache_resource.clear()


def test_answers_use_the_evaluation_limit(page):
    page.run()
    assert FakeModel.calls == [("load", "final", 1)]
    page.chat_input[0].set_value("Deadline for a breach?").run()
    assert FakeModel.calls[1:] == [("reset",), ("generate", "Deadline for a breach?", 1536)]
    assert [m.markdown[0].value for m in page.chat_message] == ["Deadline for a breach?", "Article 33: 72 hours."]


def test_an_answer_that_was_cut_off_says_so(page):
    FakeModel.long = True
    page.run().chat_input[0].set_value("Q?").run()
    assert "1,536" in page.chat_message[1].markdown[0].value


def test_a_failed_load_is_shown_and_tried_again(page):
    FakeModel.fail = True
    page.run()
    assert "MemoryError" in page.error[0].value and not page.exception
    FakeModel.fail = False
    page.run()
    assert not page.error and FakeModel.calls == [("load", "final", 1)]


def test_only_one_model_is_in_memory(page):
    page.run()
    page.selectbox[0].select("Base (기본 모델)").run()
    assert [c[1:] for c in FakeModel.calls if c[0] == "load"] == [("final", 1), ("base", 1)]
