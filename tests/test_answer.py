from labellens.answer import Answerer, StubLLM, verify, Chunk, build_messages, ABSTAIN_TEXT
from labellens.answer.chunks import to_chunk

CHUNKS = [
    {"chunk_id": "w:1:34073-7:0", "set_id": "fx-warfarin", "version": "1", "section": "Drug Interactions",
     "score": 0.9, "text": "Fluconazole inhibits CYP2C9 and may increase warfarin exposure. Monitor INR closely."},
    {"chunk_id": "m:2:34068-7:0", "set_id": "fx-metformin", "version": "2", "section": "Dosage and Administration",
     "score": 0.4, "text": "Do not exceed 2000 mg per day when eGFR is between 30 and 45 mL/min."},
]


def fake_retrieve(q, k=8, filters=None):
    return CHUNKS


class FixedLLM:
    name = "fixed"
    def __init__(self, text): self.text = text
    def stream(self, messages, chunks):
        yield from self.text.split(" ")[:1]
        for w in self.text.split(" ")[1:]:
            yield " " + w


def test_prompt_forces_citations():
    msgs = build_messages("q?", [to_chunk(c) for c in CHUNKS])
    assert "[n]" in msgs[-1]["content"] or "[1]" in msgs[-1]["content"]
    assert "MUST end with one or more citations" in msgs[0]["content"]


def test_to_chunk_accepts_objects_and_metadata():
    c = to_chunk({"text": "x", "metadata": {"set_id": "s", "version": "3", "section": "Boxed"}, "rerank_score": 2})
    assert (c.set_id, c.version, c.section, c.score) == ("s", "3", "Boxed", 2.0)


def test_verifier_drops_unsupported_and_wrong_numbers():
    chunks = [to_chunk(c) for c in CHUNKS]
    vr = verify("Fluconazole may increase warfarin exposure [1]. The max dose is 3000 mg per day [2]. "
                "Warfarin cures headaches [1].", chunks)
    assert [s.supported for s in vr.sentences] == [True, False, False]


def test_stub_answers_with_citations():
    a = Answerer(llm=StubLLM(), retrieve_fn=fake_retrieve)
    r = a.ask("Does warfarin interact with fluconazole?")
    assert set(r) >= {"answer", "citations", "abstained", "latency_ms", "tokens"}
    assert not r["abstained"] and "[1]" in r["answer"]
    c = r["citations"][0]
    assert c["n"] == 1 and c["set_id"] == "fx-warfarin" and "Fluconazole" in c["span"]


def test_abstain_no_chunks():
    r = Answerer(llm=StubLLM(), retrieve_fn=lambda q, **k: []).ask("anything")
    assert r["abstained"] and r["answer"] == ABSTAIN_TEXT and r["citations"] == []


def test_abstain_low_score():
    r = Answerer(llm=StubLLM(), retrieve_fn=fake_retrieve, min_score=5.0).ask("warfarin fluconazole")
    assert r["abstained"] and r["abstain_reason"] == "low_retrieval_score"


def test_abstain_when_most_sentences_unsupported():
    llm = FixedLLM("Warfarin treats cancer [1]. Metformin is a vitamin [2]. Fluconazole may increase warfarin exposure [1].")
    r = Answerer(llm=llm, retrieve_fn=fake_retrieve).ask("q")
    assert r["abstained"] and r["abstain_reason"] == "unsupported_citations"


def test_drops_minority_unsupported_sentence():
    llm = FixedLLM("Fluconazole may increase warfarin exposure [1]. Monitor INR closely [1]. Warfarin cures colds [2].")
    r = Answerer(llm=llm, retrieve_fn=fake_retrieve).ask("q")
    assert not r["abstained"] and "colds" not in r["answer"] and r["dropped_sentences"]
    assert [c["n"] for c in r["citations"]] == [1]


def test_model_not_found_abstains():
    r = Answerer(llm=FixedLLM("NOT_FOUND"), retrieve_fn=fake_retrieve).ask("q")
    assert r["abstained"] and r["abstain_reason"] == "model_not_found"


def test_stream_yields_tokens_then_final():
    kinds = [k for k, _ in Answerer(llm=StubLLM(), retrieve_fn=fake_retrieve).stream("warfarin fluconazole")]
    assert kinds[-1] == "final" and kinds.count("token") >= 2
