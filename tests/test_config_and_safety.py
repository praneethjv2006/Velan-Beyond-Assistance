"""Unit tests for configuration and safety policy."""

from pathlib import Path

import pytest

from velan.config import VelanSettings, get_settings
from velan.tools.safety import (
    PermissionLevel,
    evaluate_tool_call,
    is_protected_path,
    is_protected_process,
    resolve_user_path,
    validate_http_url,
)


def test_settings_paths_exist(tmp_path: Path) -> None:
    settings = VelanSettings(data_dir=tmp_path / "data", logs_dir=tmp_path / "logs")
    settings.ensure_directories()
    assert settings.data_dir.exists()
    assert settings.logs_dir.exists()
    assert settings.ollama_model == "qwen3.5:4b-q4_K_M"
    assert settings.whisper_model_path.name == "ggml-base.en.bin"
    assert settings.vad_model_path.name == "silero_vad.onnx"
    assert settings.piper_model_path.name == "en_US-bryce-medium.onnx"


def test_real_model_binaries_present() -> None:
    settings = get_settings()
    assert settings.whisper_cli_path.exists()
    assert settings.whisper_model_path.exists()
    assert settings.piper_model_path.exists()
    assert settings.piper_config_path.exists()


def test_protected_paths_and_processes() -> None:
    settings = VelanSettings()
    assert is_protected_path(Path(r"C:\Windows\System32\cmd.exe"), settings)
    assert is_protected_path(Path(r"C:\Program Files\SomeApp"), settings)
    assert is_protected_path(Path(r"C:\\"), settings)
    assert not is_protected_path(Path(r"D:\Velan\data\test.txt"), settings)

    assert is_protected_process("svchost", settings)
    assert is_protected_process("explorer.exe", settings)
    assert is_protected_process("ollama.exe", settings)
    assert not is_protected_process("notepad.exe", settings)


def test_url_validation() -> None:
    assert validate_http_url("youtube.com") == "https://youtube.com"
    assert validate_http_url("https://example.com/path") == "https://example.com/path"
    with pytest.raises(ValueError):
        validate_http_url("file:///C:/Windows/win.ini")


def test_safety_decisions() -> None:
    settings = VelanSettings()

    d_safe = evaluate_tool_call("get_system_info", {}, settings)
    assert d_safe.level == PermissionLevel.SAFE
    assert not d_safe.requires_confirmation

    d_mod = evaluate_tool_call("open_application", {"app_name": "notepad"}, settings)
    assert d_mod.level == PermissionLevel.MODERATE
    assert not d_mod.requires_confirmation

    d_close_safe = evaluate_tool_call("close_application", {"app_name": "notepad"}, settings)
    assert d_close_safe.level == PermissionLevel.DESTRUCTIVE
    assert d_close_safe.requires_confirmation

    d_close_sys = evaluate_tool_call("close_application", {"app_name": "lsass.exe"}, settings)
    assert d_close_sys.level == PermissionLevel.BLOCKED

    d_del_sys = evaluate_tool_call("delete_to_recycle_bin", {"path": r"C:\Windows\notepad.exe"}, settings)
    assert d_del_sys.level == PermissionLevel.BLOCKED

    d_del_user = evaluate_tool_call("delete_to_recycle_bin", {"path": r"D:\Velan\data\temp.txt"}, settings)
    assert d_del_user.level == PermissionLevel.DESTRUCTIVE
    assert d_del_user.requires_confirmation

    d_hotkey = evaluate_tool_call("keyboard_action", {"action": "hotkey", "text_or_keys": "alt+f4"}, settings)
    assert d_hotkey.level == PermissionLevel.DESTRUCTIVE
    assert d_hotkey.requires_confirmation


def test_resolve_user_path_shortcuts() -> None:
    docs = resolve_user_path("documents/notes.txt")
    assert docs == (Path.home() / "Documents" / "notes.txt").resolve()
