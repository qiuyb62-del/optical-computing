import hashlib

from check_presentation import model_hash_matches


def test_history_model_checksum_accepts_only_line_ending_variants():
    lf = b'{\n  "weight": 1.0\n}\n'
    crlf = lf.replace(b"\n", b"\r\n")
    expected = hashlib.sha256(crlf).hexdigest()
    assert model_hash_matches(lf, expected)
    assert model_hash_matches(crlf, expected)
    assert not model_hash_matches(lf.replace(b"1.0", b"2.0"), expected)
