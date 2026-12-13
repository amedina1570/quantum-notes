#!/usr/bin/env bash
# Install the PDF toolchain on macOS / Linux: TinyTeX (user-level) + LaTeX packages.
set -euo pipefail
if ! command -v lualatex >/dev/null && [ ! -x "$HOME/Library/TinyTeX/bin/universal-darwin/lualatex" ] \
   && [ ! -x "$HOME/.TinyTeX/bin/x86_64-linux/lualatex" ]; then
  echo "Installing TinyTeX (official installer from https://yihui.org/tinytex/)..."
  curl -sL "https://yihui.org/tinytex/install-bin-unix.sh" | sh
fi
export PATH="$HOME/Library/TinyTeX/bin/universal-darwin:$HOME/.TinyTeX/bin/x86_64-linux:$HOME/.TinyTeX/bin/aarch64-linux:$PATH"
tlmgr install $(grep -v '^\s*#' "$(dirname "$0")/latex/texlive-packages.txt")
echo "PDF toolchain ready."
