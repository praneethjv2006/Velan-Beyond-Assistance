"""Unit tests for velan.main CLI parsing and helper predicates."""

from velan.main import _is_affirmative, _is_exit_command, parse_args


def test_parse_args_defaults_and_flags() -> None:
    args_default = parse_args([])
    assert args_default.mode == "voice"
    assert args_default.no_wake_word is False
    assert args_default.no_tts is False
    assert args_default.thread == "velan-main"

    args_text = parse_args(["--mode", "text", "--no-wake-word", "--no-tts", "--thread", "work"])
    assert args_text.mode == "text"
    assert args_text.no_wake_word is True
    assert args_text.no_tts is True
    assert args_text.thread == "work"

    assert parse_args(["--text"]).mode == "text"
    assert parse_args(["--voice"]).mode == "voice"


def test_affirmative_and_exit_helpers() -> None:
    assert _is_affirmative("Yes, go ahead!")
    assert _is_affirmative("confirm")
    assert _is_affirmative("y")
    assert not _is_affirmative("No, cancel that.")
    assert not _is_affirmative("No, do not do it.")
    assert not _is_affirmative("")

    assert _is_exit_command("goodbye")
    assert _is_exit_command("stop listening.")
    assert not _is_exit_command("open youtube")
