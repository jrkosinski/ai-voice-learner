"""The pair log on disk: pairs.jsonl, appended to and read back."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from voice_learner.adapters.pair_file import JsonlPairLog
from voice_learner.core.pairs import Channel, Pair, PairFormatError, pair_to_line
from voice_learner.ports.pairs import PairLog

WHEN = datetime(2026, 12, 5, 9, 30, tzinfo=UTC)


def pair(before: str, after: str, *, when: datetime = WHEN) -> Pair:
    return Pair(before=before, after=after, channel=Channel.BEFORE_AFTER, recorded_at=when)


def line(before: str, after: str) -> bytes:
    return (pair_to_line(pair(before, after)) + "\n").encode()


def test_it_is_a_pair_log(tmp_path: Path) -> None:
    log: PairLog = JsonlPairLog(tmp_path / "pairs.jsonl")
    assert log.read() == []


def test_a_missing_file_reads_as_no_pairs(tmp_path: Path) -> None:
    assert JsonlPairLog(tmp_path / "pairs.jsonl").read() == []


def test_appending_creates_the_file_and_reads_back_in_order(tmp_path: Path) -> None:
    log = JsonlPairLog(tmp_path / "voice" / "pairs.jsonl")
    first, second = pair("a", "b"), pair("c", "d")
    assert log.append([first, second]) == 2
    assert log.read() == [first, second]


def test_each_pair_is_one_line(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    JsonlPairLog(path).append([pair("one\ntwo", "one"), pair("c", "d")])
    assert len(path.read_bytes().split(b"\n")) == 3


def test_a_pair_already_in_the_log_isnt_written_again(tmp_path: Path) -> None:
    log = JsonlPairLog(tmp_path / "pairs.jsonl")
    log.append([pair("a", "b")])
    assert log.append([pair("a", "b"), pair("c", "d"), pair("c", "d")]) == 1
    assert log.read() == [pair("a", "b"), pair("c", "d")]


def test_the_same_correction_seen_again_later_keeps_its_first_time(tmp_path: Path) -> None:
    log = JsonlPairLog(tmp_path / "pairs.jsonl")
    log.append([pair("a", "b")])
    assert log.append([pair("a", "b", when=WHEN + timedelta(days=1))]) == 0
    assert log.read()[0].recorded_at == WHEN


def test_appending_nothing_writes_nothing(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    assert JsonlPairLog(path).append([]) == 0
    assert not path.exists()


def test_blank_lines_are_skipped(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(b"\n" + line("a", "b") + b"\n\n")
    assert JsonlPairLog(path).read() == [pair("a", "b")]


def test_a_line_that_appears_twice_reads_as_one_pair(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(line("a", "b") + line("c", "d") + line("a", "b"))
    assert JsonlPairLog(path).read() == [pair("a", "b"), pair("c", "d")]


def test_a_bad_line_is_refused_with_its_number(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(line("a", "b") + b"not json\n")
    with pytest.raises(PairFormatError, match=r"pairs\.jsonl, line 2"):
        JsonlPairLog(path).read()


def test_a_line_that_isnt_utf8_is_refused_with_its_number(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(line("a", "b") + b'{"before": "\xff"}\n')
    with pytest.raises(PairFormatError, match=r"line 2: not valid UTF-8"):
        JsonlPairLog(path).read()


@pytest.mark.parametrize(
    "bad",
    [b"[" * 100_000, b"[1, 2]", b'{"id": 7}'],
    ids=["too deep", "a list", "an id that isn't text"],
)
def test_a_bad_line_doesnt_stop_an_append(tmp_path: Path, bad: bytes) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(bad + b"\n")
    assert JsonlPairLog(path).append([pair("a", "b")]) == 1
    with pytest.raises(PairFormatError, match="line 1"):
        JsonlPairLog(path).read()


# A write cut short.


TORN_IN_A_PAIR = line("it\u2019s", "it is")[: line("it\u2019s", "it is").index(b"\xe2") + 1]


@pytest.mark.parametrize(
    "torn",
    [line("c", "d")[:20], "it\u2019s".encode()[:4], TORN_IN_A_PAIR],
    ids=["mid-line", "mid-character", "mid-character in a pair"],
)
def test_a_write_cut_short_is_skipped_by_read_and_removed_by_append(
    tmp_path: Path, torn: bytes
) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(line("a", "b") + torn)
    log = JsonlPairLog(path)
    assert log.read() == [pair("a", "b")]
    assert log.append([pair("e", "f")]) == 1
    assert path.read_bytes() == line("a", "b") + line("e", "f")
    assert log.read() == [pair("a", "b"), pair("e", "f")]


def test_a_whole_last_line_missing_only_its_newline_is_kept(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_bytes(line("a", "b") + line("c", "d").rstrip(b"\n"))
    log = JsonlPairLog(path)
    assert log.read() == [pair("a", "b"), pair("c", "d")]
    assert log.append([pair("e", "f")]) == 1
    assert log.read() == [pair("a", "b"), pair("c", "d"), pair("e", "f")]


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85", "\r", "\x0b", "\x1c"])
def test_characters_python_counts_as_line_breaks_stay_inside_their_pair(
    tmp_path: Path, separator: str
) -> None:
    log = JsonlPairLog(tmp_path / "pairs.jsonl")
    kept = pair(f"one{separator}two", "one two")
    log.append([kept, pair("c", "d")])
    assert log.read() == [kept, pair("c", "d")]
