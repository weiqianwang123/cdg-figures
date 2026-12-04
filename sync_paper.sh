#!/bin/bash
# Copy the built figures into the paper (a clone of the Overleaf project), where main.tex includes them.
#   ./sync_paper.sh /path/to/cdg-rss-paper
set -euo pipefail
paper=${1:?usage: ./sync_paper.sh /path/to/the/paper}
cd "$(dirname "$0")"
for f in teaser_v3.pdf teaser_v3.png teaser_v2.pdf teaser_v2.png teaser.pdf teaser.png method.pdf method.png domains.pdf domains.png sweep.pdf sweep.png teaser.pptx method.pptx; do
  cp "out/$f" "$paper/figures/$f"
done
echo "copied out/ into $paper/figures; commit and push the paper to update Overleaf"
