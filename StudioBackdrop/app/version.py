"""Product version shared by the desktop and Lightroom plug-in."""

import re
from pathlib import Path

VERSION = "0.1.0"
BUILD = 38
VERSION_PARTS = tuple(int(part) for part in VERSION.split("."))
DESKTOP_IDENTIFIER = "com.carlsoncreative.lightwork.desktop"
PLUGIN_IDENTIFIER = "com.carlsoncreative.lightwork"
_LUA_VERSION_LINE = re.compile(r"^[ \t]*VERSION\s*=.*$", re.M)


def _lua_version_line() -> str:
    major, minor, revision = VERSION_PARTS
    return (
        f"    VERSION = {{ major = {major}, minor = {minor}, "
        f'revision = {revision}, build = {BUILD}, display = "{VERSION}" }},'
    )


def check_plugin_info(path: Path) -> None:
    """Require the static Lightroom metadata to agree with this version."""
    info = path.read_text(encoding="utf-8")
    if _LUA_VERSION_LINE.findall(info) != [_lua_version_line()]:
        raise ValueError(f"Expected {_lua_version_line().strip()} in {path}.")
    for field, value in (
        ("LrPluginName", "Light Work"),
        ("LrToolkitIdentifier", PLUGIN_IDENTIFIER),
    ):
        if not re.search(rf'^\s*{field}\s*=\s*"{re.escape(value)}",\s*$', info, re.M):
            raise ValueError(f'Expected {field} = "{value}" in {path}.')


def sync_plugin_version(path: Path) -> None:
    """Update the single version line in the source plug-in."""
    info = path.read_text(encoding="utf-8")
    updated, replacements = _LUA_VERSION_LINE.subn(_lua_version_line(), info)
    if replacements != 1:
        raise ValueError(f"Expected one VERSION line in {path}.")
    if updated != info:
        path.write_text(updated, encoding="utf-8")
    check_plugin_info(path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sync-plugin", action="store_true", required=True)
    parser.parse_args()
    sync_plugin_version(Path(__file__).resolve().parents[1] / "Lightwork.lrplugin" / "Info.lua")
