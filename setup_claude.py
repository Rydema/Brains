"""
NeuroLinked - Claude Connection Setup

This script automatically configures Claude Code and Claude Desktop
to connect to your NeuroLinked brain. Run once after installation.

Usage: python setup_claude.py
"""

import os
import json
import sys

def get_brain_dir():
    return os.path.dirname(os.path.abspath(__file__))

def setup_claude_code():
    """Set up Claude Code to auto-connect to the brain."""
    brain_dir = get_brain_dir()

    # Create .claude directory and CLAUDE.md in brain folder
    claude_dir = os.path.join(brain_dir, ".claude")
    os.makedirs(claude_dir, exist_ok=True)

    # The CLAUDE.md is already in the project root - Claude Code reads it automatically
    claude_md = os.path.join(brain_dir, "CLAUDE.md")
    if os.path.exists(claude_md):
        print("[OK] CLAUDE.md found - Claude Code will auto-connect when working in this folder")
    else:
        print("[WARN] CLAUDE.md not found - creating it")
        _create_claude_md(claude_md)

    return True

def setup_claude_desktop():
    """Set up Claude Desktop MCP connection."""
    brain_dir = get_brain_dir()
    python_exe = sys.executable

    # Claude Desktop config location
    appdata = os.environ.get("APPDATA", "")
    claude_config_dir = os.path.join(appdata, "Claude")
    claude_config_file = os.path.join(claude_config_dir, "claude_desktop_config.json")

    if not appdata:
        print("[SKIP] Claude Desktop config not found (APPDATA not set)")
        return False

    # Create MCP server entry for NeuroLinked
    mcp_entry = {
        "command": python_exe,
        "args": [os.path.join(brain_dir, "mcp_server.py")],
        "env": {}
    }

    # Read existing config or create new one
    config = {}
    if os.path.exists(claude_config_file):
        try:
            with open(claude_config_file, "r") as f:
                config = json.load(f)
            print(f"[OK] Found existing Claude Desktop config")
        except Exception:
            config = {}

    # Add or update NeuroLinked MCP server
    if "mcpServers" not in config:
        config["mcpServers"] = {}

    config["mcpServers"]["neurolinked-brain"] = mcp_entry

    # Write config
    os.makedirs(claude_config_dir, exist_ok=True)
    with open(claude_config_file, "w") as f:
        json.dump(config, f, indent=2)

    print(f"[OK] Claude Desktop configured - restart Claude Desktop to connect")
    print(f"     Config: {claude_config_file}")

    return True

def setup_claude_code_global():
    """Add NeuroLinked to Claude Code's global settings."""
    brain_dir = get_brain_dir()
    python_exe = sys.executable

    # Claude Code settings location
    home = os.path.expanduser("~")
    claude_settings = os.path.join(home, ".claude", "settings.json")

    # Create MCP server config for Claude Code
    mcp_config = {
        "command": python_exe,
        "args": [os.path.join(brain_dir, "mcp_server.py")]
    }

    settings = {}
    if os.path.exists(claude_settings):
        try:
            with open(claude_settings, "r") as f:
                settings = json.load(f)
        except Exception:
            pass

    if "mcpServers" not in settings:
        settings["mcpServers"] = {}

    settings["mcpServers"]["neurolinked-brain"] = mcp_config

    os.makedirs(os.path.dirname(claude_settings), exist_ok=True)
    with open(claude_settings, "w") as f:
        json.dump(settings, f, indent=2)

    print(f"[OK] Claude Code global settings updated")
    print(f"     Settings: {claude_settings}")

    return True

def _create_claude_md(path):
    content = """# NeuroLinked Brain - Claude Integration

This project has a neuromorphic brain running at http://localhost:8000.

## Quick API Reference
- GET /api/claude/summary - Read brain state
- POST /api/claude/observe - Send observations (body: {"type":"text","content":"...","source":"claude"})
- GET /api/claude/insights - Get brain insights
- POST /api/brain/save - Save brain state
"""
    with open(path, "w") as f:
        f.write(content)


def main():
    print()
    print("  ==========================================")
    print("  NEUROLINKED - Claude Connection Setup")
    print("  ==========================================")
    print()

    # Step 1: Claude Code (local project)
    print("[1/3] Setting up Claude Code (project-level)...")
    setup_claude_code()
    print()

    # Step 2: Claude Code (global MCP)
    print("[2/3] Setting up Claude Code (global MCP server)...")
    try:
        setup_claude_code_global()
    except Exception as e:
        print(f"[SKIP] Could not set up global Claude Code: {e}")
    print()

    # Step 3: Claude Desktop
    print("[3/3] Setting up Claude Desktop...")
    try:
        setup_claude_desktop()
    except Exception as e:
        print(f"[SKIP] Could not set up Claude Desktop: {e}")
    print()

    print("  ==========================================")
    print("  Claude connection setup complete!")
    print()
    print("  How it works:")
    print("    1. Start the brain:  start.bat")
    print("    2. Open Claude (Code or Desktop)")
    print("    3. Claude auto-connects to your brain")
    print()
    print("  No API key needed - everything runs locally.")
    print("  ==========================================")
    print()


if __name__ == "__main__":
    main()
