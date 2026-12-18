# SPDX-License-Identifier: Apache-2.0
import hashlib

import pytest

from idemcore_reproducibility_eval.analysis import (
    PassRecord,
    analyse_sample,
    classify_receipts,
    divergence_offset,
    extract_receipt,
    sha256_text,
)


def recs(texts, receipts=None):
    out = []
    for i, t in enumerate(texts):
        r = PassRecord(index=i, completion=t, digest=sha256_text(t))
        if receipts is not None:
            r.receipt = receipts[i]
            r.receipt_id = (receipts[i] or {}).get("receipt_id")
        out.append(r)
    return out


def test_sha256_is_exact_utf8_no_normalisation():
    assert sha256_text("abc") == hashlib.sha256(b"abc").hexdigest()
    assert sha256_text("abc ") != sha256_text("abc")
    assert sha256_text("\u00e9") != sha256_text("e\u0301")


def test_divergence_offset():
    assert divergence_offset(b"abcd", b"abXd") == 2
    assert divergence_offset(b"abc", b"abcd") == 3
    assert divergence_offset(b"abc", b"abc") == 3


def test_all_identical_is_bit_exact():
    res = analyse_sample(recs(["same"] * 5), "not_applicable")
    assert res["bit_exact"] is True
    assert res["distinct_digests"] == 1
    assert res["divergences"] == []
    assert len(res["digest_table"]) == 5
    assert res["receipts_all_verified"] is None


@pytest.mark.parametrize("variant", ["same!", "sam", "Same", "same ", "sAme"])
def test_small_divergence_detected(variant):
    res = analyse_sample(recs(["same", "same", variant, "same"]), "not_applicable")
    assert res["bit_exact"] is False
    assert res["distinct_digests"] == 2
    assert [d["pass"] for d in res["divergences"]] == [2]


def test_single_bit_flip_detected():
    a = "answer"
    flipped = bytes([ord("a") ^ 0x01]) + b"nswer"  # 'a' -> backtick: one bit differs
    b = flipped.decode("ascii")
    assert sum((x ^ y).bit_count() for x, y in zip(a.encode(), flipped)) == 1
    res = analyse_sample(recs([a, b]), "not_applicable")
    assert res["bit_exact"] is False
    assert res["divergences"][0]["diff_byte_offset"] == 0


def test_needs_two_passes():
    with pytest.raises(ValueError):
        analyse_sample(recs(["x"]), "not_applicable")


def test_extract_receipt_shapes():
    assert extract_receipt(None) == (None, None, None)
    assert extract_receipt({"other": 1}) == (None, None, None)
    r, rid, d = extract_receipt({"idemcore": {"receipt": {"receipt_id": "r1"}, "receipt_id": "r1", "disclosure": {"salt": "s"}}})
    assert r == {"receipt_id": "r1"} and rid == "r1" and d == {"salt": "s"}


def ok_verifier(record):
    return record["receipt"].get("good", False), ([] if record["receipt"].get("good") else ["bad signature"])


def test_receipts_all_verified():
    rs = recs(["a"] * 3, [{"receipt_id": f"r{i}", "good": True} for i in range(3)])
    mode = classify_receipts(rs, policy="auto", verifier=ok_verifier)
    assert mode == "checked"
    res = analyse_sample(rs, mode)
    assert res["receipts_all_verified"] is True
    assert res["receipt_status_counts"] == {"verified": 3}


def test_missing_receipt_counts_when_others_present():
    rs = recs(["a"] * 3, [{"receipt_id": "r0", "good": True}, None, {"receipt_id": "r2", "good": True}])
    mode = classify_receipts(rs, policy="auto", verifier=ok_verifier)
    res = analyse_sample(rs, mode)
    assert mode == "checked" and res["receipts_all_verified"] is False
    assert res["receipt_status_counts"] == {"missing": 1, "verified": 2}


def test_missing_receipt_required_policy():
    rs = recs(["a"] * 3)
    mode = classify_receipts(rs, policy="required", verifier=ok_verifier)
    res = analyse_sample(rs, mode)
    assert mode == "checked" and res["receipts_all_verified"] is False
    assert res["receipt_status_counts"] == {"missing": 3}


def test_no_receipts_auto_is_not_applicable():
    rs = recs(["a"] * 3)
    mode = classify_receipts(rs, policy="auto", verifier=ok_verifier)
    assert mode == "not_applicable"
    assert analyse_sample(rs, mode)["receipts_all_verified"] is None


def test_invalid_receipt_detected():
    rs = recs(["a"] * 2, [{"receipt_id": "r0", "good": True}, {"receipt_id": "r1", "good": False}])
    mode = classify_receipts(rs, policy="auto", verifier=ok_verifier)
    res = analyse_sample(rs, mode)
    assert res["receipts_all_verified"] is False
    assert rs[1].receipt_errors == ["bad signature"]


def test_verifier_exception_is_invalid_not_crash():
    def boom(record):
        raise RuntimeError("malformed")
    rs = recs(["a"] * 2, [{"receipt_id": "r0"}, {"receipt_id": "r1"}])
    classify_receipts(rs, policy="auto", verifier=boom)
    assert [r.receipt_status for r in rs] == ["invalid", "invalid"]


def test_no_verifier_installed_is_unverifiable():
    rs = recs(["a"] * 2, [{"receipt_id": "r0"}, {"receipt_id": "r1"}])
    mode = classify_receipts(rs, policy="auto", verifier=None)
    assert analyse_sample(rs, mode)["receipts_all_verified"] is False
    assert all(r.receipt_status == "unverifiable" for r in rs)


def test_policy_off_and_bad_policy():
    rs = recs(["a"] * 2, [{"receipt_id": "r0"}, None])
    assert classify_receipts(rs, policy="off", verifier=ok_verifier) == "not_applicable"
    with pytest.raises(ValueError):
        classify_receipts(rs, policy="maybe")
