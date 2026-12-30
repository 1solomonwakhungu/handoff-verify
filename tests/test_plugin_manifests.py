"""Schema and cross-harness consistency checks for Codex and Claude Code plugin manifests."""

from __future__ import annotations

import json
import re
import struct
import tomllib
from pathlib import Path

from handoff_verify import __version__

REPO_ROOT = Path(__file__).resolve().parents[1]

AGENT_PLUGIN_SCHEMA = "https://agent-plugins.org/schemas/1.0.0/plugin.schema.json"
AGENT_PLUGIN_ALLOWED_KEYS = frozenset(
    {
        "$schema",
        "name",
        "version",
        "description",
        "author",
        "homepage",
        "repository",
        "license",
        "keywords",
        "extensions",
    }
)
AGENT_PLUGIN_AUTHOR_KEYS = frozenset({"name", "email", "url"})
AGENT_PLUGIN_NAME_RE = re.compile(r"^(?!.*(?:--|\.\.))[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?$")
HEX_COLOR_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
MAX_DEFAULT_PROMPT_COUNT = 3
MAX_DEFAULT_PROMPT_LEN = 512


def _read_json(rel_path: str) -> dict:
    return json.loads((REPO_ROOT / rel_path).read_text("utf-8"))


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == PNG_MAGIC, f"{path} is not a valid PNG"
    assert len(data) >= 24 and data[12:16] == b"IHDR", f"{path} missing PNG IHDR chunk"
    return struct.unpack(">II", data[16:24])


def test_portable_plugin_manifest_schema_and_parity() -> None:
    portable = _read_json("plugin.json")
    claude = _read_json(".claude-plugin/plugin.json")
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))

    # Keep portable root plugin.json as the single Codex manifest source
    assert not (REPO_ROOT / ".codex-plugin").exists()

    # Strict Agent Plugins 1.0.0 top-level schema validation
    assert portable["$schema"] == AGENT_PLUGIN_SCHEMA
    assert set(portable.keys()) <= AGENT_PLUGIN_ALLOWED_KEYS
    name = portable["name"]
    assert isinstance(name, str) and 1 <= len(name) <= 64
    assert AGENT_PLUGIN_NAME_RE.match(name)

    author = portable["author"]
    assert isinstance(author, dict)
    assert set(author.keys()) <= AGENT_PLUGIN_AUTHOR_KEYS
    for field, val in author.items():
        assert isinstance(val, str) and val.strip(), f"author.{field} must be non-empty string"

    assert portable["version"] == __version__
    assert portable["version"] == pyproject["project"]["version"]
    assert portable["homepage"] == pyproject["project"]["urls"]["Homepage"]
    assert portable["repository"] == pyproject["project"]["urls"]["Repository"]

    assert claude["displayName"] == "handoff-verify"
    assert claude["author"]["name"] == "harlo.dev"

    # Identity parity between portable root plugin.json and .claude-plugin/plugin.json
    for key in (
        "name",
        "version",
        "description",
        "author",
        "homepage",
        "repository",
        "license",
        "keywords",
    ):
        assert portable[key] == claude[key], f"Mismatch for key {key!r}"


def test_codex_openai_extension_interface_and_assets() -> None:
    portable = _read_json("plugin.json")
    extensions = portable["extensions"]
    assert isinstance(extensions, dict)
    openai_ext = extensions["com.openai"]
    assert isinstance(openai_ext, dict)

    # Codex must not opt into Claude-specific hooks/hooks.json
    assert "hooks" not in openai_ext

    iface = openai_ext["interface"]
    assert iface["displayName"] == "handoff-verify"
    assert iface["developerName"] == portable["author"]["name"]
    assert iface["websiteURL"] == portable["homepage"]
    assert iface["category"] == "Developer Tools"
    assert iface["capabilities"] == ["Read"]
    assert iface["shortDescription"].strip()
    assert iface["longDescription"].strip()
    assert HEX_COLOR_RE.match(iface["brandColor"])

    prompts = iface["defaultPrompt"]
    assert isinstance(prompts, list)
    assert 1 <= len(prompts) <= MAX_DEFAULT_PROMPT_COUNT
    for prompt in prompts:
        assert isinstance(prompt, str) and 1 <= len(prompt.strip()) <= MAX_DEFAULT_PROMPT_LEN

    expected_sizes = {
        "composerIcon": (512, 512),
        "logo": (256, 256),
        "logoDark": (256, 256),
    }
    for icon_key, expected_size in expected_sizes.items():
        src = iface[icon_key]
        assert isinstance(src, str) and src.startswith("./"), f"{icon_key} must start with ./"
        asset_path = (REPO_ROOT / src).resolve()
        assert asset_path.is_relative_to(REPO_ROOT), f"{icon_key} escapes repo root"
        assert asset_path.is_file(), f"Missing asset for {icon_key}: {src}"
        assert _png_dimensions(asset_path) == expected_size

    claude = _read_json(".claude-plugin/plugin.json")
    assert claude["icon"] == iface["composerIcon"]


def test_codex_and_claude_marketplaces_resolve_same_checkout() -> None:
    portable = _read_json("plugin.json")
    codex_market = _read_json(".agents/plugins/marketplace.json")
    claude_market = _read_json(".claude-plugin/marketplace.json")
    readme = (REPO_ROOT / "README.md").read_text("utf-8")
    plugin_name = portable["name"]

    assert codex_market["interface"]["displayName"] == "handoff-verify"
    assert claude_market["$schema"] == "https://json.schemastore.org/claude-code-marketplace.json"

    for market in (codex_market, claude_market):
        assert market["name"] == "handoff-verify"
        entries = [p for p in market["plugins"] if p["name"] == plugin_name]
        assert len(entries) == 1
        entry = entries[0]
        assert "version" not in entry

        src = entry["source"]
        if market is codex_market:
            assert src == {"source": "local", "path": "./"}
            assert entry["policy"] == {
                "installation": "AVAILABLE",
                "authentication": "ON_INSTALL",
            }
            assert entry["category"] == "Developer Tools"
            rel_root = src["path"]
        else:
            assert src == "./"
            assert entry["description"].strip()
            rel_root = src

        skill_md = REPO_ROOT / rel_root / "skills" / "handoff-verify" / "SKILL.md"
        assert skill_md.is_file()
        assert "name: handoff-verify" in skill_md.read_text("utf-8").splitlines()

    assert "codex plugin marketplace add 1solomonwakhungu/handoff-verify" in readme
    assert "codex plugin add handoff-verify@handoff-verify" in readme
    assert "claude plugin marketplace add 1solomonwakhungu/handoff-verify" in readme
    assert "claude plugin install handoff-verify@handoff-verify" in readme


def test_plugin_manifests_contain_no_em_or_en_dashes() -> None:
    manifest_paths = (
        "plugin.json",
        ".agents/plugins/marketplace.json",
        ".claude-plugin/plugin.json",
        ".claude-plugin/marketplace.json",
        "hooks/hooks.json",
        "SECURITY.md",
    )
    for rel_path in manifest_paths:
        text = (REPO_ROOT / rel_path).read_text("utf-8")
        assert "\u2014" not in text, f"Found em dash in {rel_path}"
        assert "\u2013" not in text, f"Found en dash in {rel_path}"
