from labellens.answer.chunks import Chunk
from labellens.answer.verify import verify
from labellens.retrieve import core


def _c(t, d="a"):
    return Chunk(chunk_id=d, set_id=d, version="1", section="x", text=t, drug_names=[d], score=1.0)


def test_gap_sentence_not_counted_as_drop():
    ch = [_c("Metformin causes lactic acidosis in renal impairment.", "metformin")]
    r = verify("Metformin causes lactic acidosis in renal impairment [1]. Lisinopril: not mentioned in the sources.", ch)
    assert len(r.kept) == 1 and r.drop_rate == 0.0


def test_gap_only_answer_has_nothing_kept():
    r = verify("Lisinopril: not mentioned in the sources.", [_c("x y z")])
    assert not r.kept


def test_fanout_cap_is_six():
    assert core.FANOUT_MAX_DRUGS == 6 and core.DRUG_BOOST_MAX == 4
