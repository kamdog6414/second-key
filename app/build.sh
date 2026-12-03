#!/bin/zsh
# Builds SecondKey.app (v1) into secondkey-v1/SecondKey.app. Offline, no API calls.
set -e
BASE=/Users/yourfirstmemory/lab/secondkey-v1
B="$BASE/SecondKey.app"
mkdir -p "$B/Contents/MacOS" "$B/Contents/Resources/data"
cp "$BASE/app/Info.plist" "$B/Contents/Info.plist"
cp "$BASE/app/Resources/data/"*.txt "$B/Contents/Resources/data/" 2>/dev/null || true
cp "$BASE/app/Resources/data/"*.json "$B/Contents/Resources/data/" 2>/dev/null || true
swiftc "$BASE/app/main.swift" "$BASE/app/PinRule.swift" "$BASE/app/Ledger.swift" "$BASE/app/Overnight.swift" -O -o "$B/Contents/MacOS/SecondKey" \
  -framework AppKit -framework Foundation -framework AVFoundation -framework CryptoKit
codesign --force --deep --sign - "$B" || true
echo "build ok: $B"
