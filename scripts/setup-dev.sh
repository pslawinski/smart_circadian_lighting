#!/bin/bash
# One-time dev setup for the Smart Circadian Lighting rewrite.
# Installs uv + gh, logs you into GitHub, and pushes the legacy backup and docs.
set -euo pipefail

REPO="$HOME/Projects/smart_circadian_lighting"

# Make brew available in this shell, and in future shells if it isn't yet.
eval "$(/opt/homebrew/bin/brew shellenv)"
if ! grep -q 'brew shellenv' "$HOME/.zprofile" 2>/dev/null; then
  echo 'eval "$(/opt/homebrew/bin/brew shellenv)"' >> "$HOME/.zprofile"
  echo "Added Homebrew to ~/.zprofile"
fi

echo "==> Installing uv and gh"
brew install uv gh

echo "==> GitHub login"
if gh auth status >/dev/null 2>&1; then
  echo "Already logged in to GitHub."
else
  echo "Copy the one-time code it shows, press Enter, and paste the code in the browser page."
  echo "If it asks whether to authenticate Git with your GitHub credentials, answer Yes."
  gh auth login --hostname github.com --git-protocol https --web
fi
gh auth setup-git

echo "==> Pushing legacy backup and docs"
cd "$REPO"
git push origin legacy legacy-final main

echo
echo "All set:"
uv --version
gh --version | head -1
gh auth status 2>&1 | grep -i "logged in" || true
