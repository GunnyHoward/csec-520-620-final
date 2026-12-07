#!/usr/bin/env bash
# Download + extract the BinKit 2.0 dataset into $1 (default data/binkit_raw).
# The archive is saved as $DEST/binkit_dataset.7z (BinKit distributes a 7z archive) and extracted next to it.
# The Drive link comes from the BinKit README and may change: https://github.com/SoftSec-KAIST/BinKit
# Check free disk first (~372k binaries; I could not measure the size). Untested here: no Google Drive access.
set -euo pipefail
DEST="${1:-data/binkit_raw}"; mkdir -p "$DEST"; cd "$DEST"
ARCHIVE="binkit_dataset.7z"
if [ ! -f "$ARCHIVE" ]; then
  pip install -q gdown
  # If gdown reports a Drive quota error, download in a browser and save the file here as $DEST/$ARCHIVE
  gdown "https://drive.google.com/uc?id=1TrjFnv6BMpVEXYukVxrhlQ78S0NPKEXa" -O "$ARCHIVE"
fi
echo "Archive type: $(file -b "$ARCHIVE")"
case "$(file -b "$ARCHIVE")" in
  *7-zip*)  if command -v 7z >/dev/null; then 7z x -y "$ARCHIVE"
            elif command -v 7zz >/dev/null; then 7zz x -y "$ARCHIVE"
            else pip install -q py7zr && python -c "import py7zr;py7zr.SevenZipFile('$ARCHIVE').extractall('.')"; fi ;;
  *gzip*)   tar -xzf "$ARCHIVE" ;;
  *Zip*)    unzip -q "$ARCHIVE" ;;
  *XZ*)     tar -xJf "$ARCHIVE" ;;
  *POSIX\ tar*) tar -xf "$ARCHIVE" ;;
  *) echo "Unknown archive type; extract it manually into $DEST"; exit 1 ;;
esac
echo "Extracted into $DEST. Next: python scripts/inspect_dataset.py $DEST"
