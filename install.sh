#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/Alisonpinto/openbag.git"
VENV_DIR="${OPENBAG_INSTALL_DIR:-$HOME/.local/share/openbag/venv}"
BIN_DIR="$HOME/.local/bin"

info() {
    printf "\033[1;36m==>\033[0m %s\n" "$1"
}

warn() {
    printf "\033[1;33mWarning:\033[0m %s\n" "$1" >&2
}

err() {
    printf "\033[1;31mError:\033[0m %s\n" "$1" >&2
}

if ! command -v python3 >/dev/null 2>&1; then
    err "python3 is not installed."
    echo "Install Python 3.10+ first:" >&2
    echo "  Ubuntu/Debian: sudo apt update && sudo apt install -y python3 python3-venv" >&2
    echo "  Fedora/RHEL:   sudo dnf install -y python3" >&2
    echo "  macOS:         brew install python@3.12" >&2
    exit 1
fi

if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    PY_VER="$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
    err "Python 3.10+ is required (found Python $PY_VER)."
    exit 1
fi

if ! command -v git >/dev/null 2>&1; then
    err "git is required to install OpenBag from GitHub."
    echo "Install Git first (e.g., sudo apt install -y git or brew install git)." >&2
    exit 1
fi

if command -v pipx >/dev/null 2>&1; then
    info "Detected pipx — installing OpenBag via pipx..."
    if ! pipx install --force "git+$REPO_URL"; then
        err "pipx failed to install OpenBag. Check your network connection or git access."
        exit 1
    fi
    if ! command -v openbag >/dev/null 2>&1; then
        warn "openbag is not yet on your PATH."
        echo "Run: pipx ensurepath && export PATH=\"\$HOME/.local/bin:\$PATH\""
    fi
else
    info "Creating isolated virtual environment at $VENV_DIR..."
    mkdir -p "$(dirname "$VENV_DIR")" "$BIN_DIR"
    if ! python3 -m venv "$VENV_DIR"; then
        err "Failed to create virtual environment."
        echo "On Debian/Ubuntu, you may need: sudo apt install -y python3-venv" >&2
        exit 1
    fi

    info "Installing OpenBag from GitHub..."
    if ! "$VENV_DIR/bin/pip" install --upgrade pip >/dev/null 2>&1; then
        warn "Could not upgrade pip; continuing with bundled pip."
    fi
    if ! "$VENV_DIR/bin/pip" install --upgrade "git+$REPO_URL"; then
        err "pip install failed. Check your internet connection and git availability."
        exit 1
    fi

    ln -sf "$VENV_DIR/bin/openbag" "$BIN_DIR/openbag"
    info "Linked openbag binary to $BIN_DIR/openbag"

    case ":$PATH:" in
        *":$BIN_DIR:"*) ;;
        *)
            warn "$BIN_DIR is not in your PATH."
            echo "Add it to your current shell with:"
            echo "  export PATH=\"\$HOME/.local/bin:\$PATH\""
            echo "To make it permanent, append that line to ~/.bashrc or ~/.zshrc."
            ;;
    esac
fi

info "OpenBag installed successfully!"
echo "Verify your installation:"
echo "  openbag --help"
echo "  openbag setup"
