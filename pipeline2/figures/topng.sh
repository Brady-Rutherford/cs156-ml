#!/usr/bin/env bash
# PDF -> PNG at 220 dpi with poppler's pdftocairo.   usage: bash topng.sh math_lora [more names, no extension]
set -euo pipefail
for n in "$@"; do
  pdftocairo -png -r 220 -singlefile "$n.pdf" "$n"
  echo "$n.png $(sips -g pixelWidth -g pixelHeight "$n.png" | awk '/pixel/{printf "%s ", $2}')"
done
