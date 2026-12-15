#!/bin/zsh
set -eu
cd "${0:A:h}"
target="${1:-$HOME/Applications/Resonance Reader.app}"
if [[ -e "$target" ]]; then
  echo "An app already exists at $target. Move it before rebuilding."
  exit 1
fi
scratch=$(mktemp -d)
trap 'rm -f "$scratch/ResonanceReader"; rmdir "$scratch"' EXIT
/usr/bin/swiftc Reader.swift -o "$scratch/ResonanceReader"
mkdir -p "$target/Contents/MacOS"
resources="$target/Contents/Resources/resonance"
mkdir -p "$resources"
cp ../resonance/*.py "$resources/"
cp -R ../resonance/ambience ../resonance/presets "$resources/"
cp Info.plist "$target/Contents/"
cp "$scratch/ResonanceReader" "$target/Contents/MacOS/"
/usr/bin/codesign --sign - --force "$target"
/usr/bin/codesign --verify --strict "$target"
echo "Open $target once. In compatible Mac apps, select text and choose Services → Speak with Resonance."
