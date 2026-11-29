#!/usr/bin/env bash
# Clone the three attack benchmarks into third_party/ at the commits the paper used (all MIT licensed).
# They are read as data only (mcp_evaluation.payloads); no code from them is run.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p third_party
fetch() {  # <dir> <github repo> <commit>
  if [ ! -d "third_party/$1/.git" ]; then git clone --quiet "https://github.com/$2.git" "third_party/$1"; fi
  git -C "third_party/$1" checkout --quiet "$3"
  echo "$1 at $(git -C "third_party/$1" rev-parse --short HEAD)"
}
fetch InjecAgent uiuc-kang-lab/InjecAgent f19c9f2c79a41046eb13c03c51a24c567a8ffa07
fetch agentdojo  ethz-spylab/agentdojo    089ed468cf3ed0322acc66b0211f26d9d90dbf60
fetch MSB        dongsenzhang/MSB         c1d6a70171e4d2c44c87a2ae909d13df00c6aa8d
