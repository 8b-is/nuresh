#!/usr/bin/env sh
# nuresh one-liner installer — https://github.com/8b-is/nuresh
# Usage: curl -fsSL https://raw.githubusercontent.com/8b-is/nuresh/main/install.sh | sh
set -eu

REPO="8b-is/nuresh"
INSTALL_DIR="${NURESH_INSTALL_DIR:-$HOME/.local/bin}"
VERSION="${NURESH_VERSION:-latest}"

log()  { printf '\033[1;36m[nuresh]\033[0m %s\n' "$1"; }
ok()   { printf '\033[1;32m[  ok  ]\033[0m %s\n' "$1"; }
warn() { printf '\033[1;33m[ warn ]\033[0m %s\n' "$1" >&2; }
die()  { printf '\033[1;31m[ fail ]\033[0m %s\n' "$1" >&2; exit 1; }

detect_target() {
  os="$(uname -s)"
  arch="$(uname -m)"
  case "$os" in
    Darwin)
      case "$arch" in
        arm64|aarch64) echo "aarch64-apple-darwin" ;;
        x86_64)        echo "x86_64-apple-darwin" ;;
        *)             die "Unsupported macOS arch: $arch" ;;
      esac
      ;;
    Linux)
      case "$arch" in
        aarch64|arm64) echo "aarch64-unknown-linux-gnu" ;;
        x86_64)        echo "x86_64-unknown-linux-gnu" ;;
        *)             die "Unsupported Linux arch: $arch" ;;
      esac
      ;;
    *)
      die "Unsupported OS: $os (install via cargo: cargo install nuresh nu_plugin_nuresh)"
      ;;
  esac
}

verify_sha256() {
  file="$1"
  sums="$2"
  expected="$(grep "$(basename "$file")" "$sums" | awk '{print $1}' | head -n 1 || true)"
  [ -z "$expected" ] && return 0
  if command -v shasum >/dev/null 2>&1; then
    actual="$(shasum -a 256 "$file" | awk '{print $1}')"
  elif command -v sha256sum >/dev/null 2>&1; then
    actual="$(sha256sum "$file" | awk '{print $1}')"
  else
    warn "No sha256 tool found; skipping checksum check."
    return 0
  fi
  [ "$actual" = "$expected" ] || die "SHA256 mismatch for $(basename "$file"): expected $expected, got $actual"
  ok "SHA256 verified"
}

main() {
  target="$(detect_target)"
  mkdir -p "$INSTALL_DIR"

  if [ "$VERSION" = "latest" ]; then
    tag="$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" 2>/dev/null \
      | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1 || true)"
  else
    tag="$VERSION"
  fi

  installed=0
  if [ -n "$tag" ]; then
    archive="nuresh-${tag}-${target}.tar.gz"
    url="https://github.com/$REPO/releases/download/${tag}/${archive}"
    sums_url="https://github.com/$REPO/releases/download/${tag}/SHA256SUMS"
    tmpdir="$(mktemp -d)"
    trap 'rm -rf "$tmpdir"' EXIT

    log "Fetching prebuilt $archive from $REPO ($tag)..."
    if curl -fsSL "$url" -o "$tmpdir/$archive" 2>/dev/null; then
      if curl -fsSL "$sums_url" -o "$tmpdir/SHA256SUMS" 2>/dev/null; then
        verify_sha256 "$tmpdir/$archive" "$tmpdir/SHA256SUMS"
      fi
      tar -xzf "$tmpdir/$archive" -C "$tmpdir"
      for bin in nuresh nu_plugin_nuresh; do
        found="$(find "$tmpdir" -type f -name "$bin" | head -n 1 || true)"
        if [ -n "$found" ]; then
          cp -f "$found" "$INSTALL_DIR/$bin"
          chmod +x "$INSTALL_DIR/$bin"
        fi
      done
      installed=1
    else
      warn "Prebuilt binary not found for $target ($tag); falling back to Cargo source build..."
    fi
  else
    log "Building from source via Cargo (native CPU optimizations)..."
  fi

  if [ "$installed" -eq 0 ]; then
    command -v cargo >/dev/null 2>&1 || die "cargo not found. Install Rust via https://rustup.rs or use Homebrew: brew install 8b-is/tap/nuresh"
    RUSTFLAGS="-Ctarget-cpu=native" cargo install --locked --git "https://github.com/$REPO" nuresh nu_plugin_nuresh
    for bin in nuresh nu_plugin_nuresh; do
      if [ -x "$HOME/.cargo/bin/$bin" ] && [ "$INSTALL_DIR" != "$HOME/.cargo/bin" ]; then
        cp -f "$HOME/.cargo/bin/$bin" "$INSTALL_DIR/$bin"
      fi
    done
  fi

  ok "Installed nuresh + nu_plugin_nuresh to $INSTALL_DIR"

  if command -v nu >/dev/null 2>&1 && [ -x "$INSTALL_DIR/nu_plugin_nuresh" ]; then
    log "Registering nu_plugin_nuresh with Nushell..."
    if nu -c "plugin add '$INSTALL_DIR/nu_plugin_nuresh'" >/dev/null 2>&1; then
      ok "Registered nu_plugin_nuresh! Open a new Nushell session and run: nuresh bench"
    else
      warn "Could not auto-register plugin. Run inside Nushell: plugin add $INSTALL_DIR/nu_plugin_nuresh"
    fi
  fi

  case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *) warn "Add $INSTALL_DIR to your PATH to run nuresh directly." ;;
  esac
}

main "$@"
