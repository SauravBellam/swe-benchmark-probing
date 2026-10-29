#!/usr/bin/env bash
# One-time setup of the CloudRift RTX PRO 6000 (96 GB) instance (also used on the A100 for X1/X2).
#   bash code/setup_instance.sh WORK          -> environment, data, repositories, development-set graphs and hop labels
#   bash code/setup_instance.sh WORK test     -> after the freeze only: test-set draw, eligibility, graphs, hop labels
set -euo pipefail
WORK=${1:?usage: setup_instance.sh WORK [test]}; PART=${2:-dev}
CODE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK"/{data,repos,graphs,hop,results,probe,analysis,logs}
export PATH="$HOME/.local/bin:$PATH"

if [ "$PART" = dev ]; then
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  [ -d "$WORK/.venv" ] || uv venv "$WORK/.venv" --python 3.12
  source "$WORK/.venv/bin/activate"
  uv pip install -r "$CODE/requirements.txt"
  uv pip freeze > "$WORK/logs/requirements.lock"
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
  hf auth whoami || { echo "!! log in first: hf auth login   (Gemma 4 checkpoints are gated)"; exit 1; }
  python "$CODE/testset.py" fetch --out "$WORK/data"
  # full clones: tasks need many base commits
  for repo in $(python -c "import pandas as pd; print(' '.join(sorted(set(pd.read_parquet('$WORK/data/swebench_test.parquet').repo))))"); do
    d="$WORK/repos/${repo/\//__}"; [ -d "$d" ] || git clone --quiet "https://github.com/$repo.git" "$d"
  done
  bash "$CODE/test/run_selftests.sh" python
  python "$CODE/hop_depth.py" --data "$WORK/data/verified.parquet" --repos "$WORK/repos" --out "$WORK/hop/dev"
  cp "$WORK/hop/dev/hop_depth.csv" "$WORK/hop/hop_depth_dev.csv"
  python "$CODE/precompute.py" graphs --data "$WORK/data/verified.parquet" --repos "$WORK/repos" --out "$WORK/graphs"
  echo "setup done. Smoke run:  source $WORK/.venv/bin/activate && python $CODE/runner.py all --work $WORK --split dev --smoke"
else
  source "$WORK/.venv/bin/activate"
  git -C "$CODE/.." diff --quiet || { echo "!! commit first: the test set is drawn only from a clean, frozen commit"; exit 1; }
  python "$CODE/testset.py" draw --data "$WORK/data" --out "$WORK/data"
  python "$CODE/testset.py" finalize --data "$WORK/data" --repos "$WORK/repos" --out "$WORK/data"
  for part in test test_ext; do   # main test set and the H3 extension tasks
    python "$CODE/hop_depth.py" --data "$WORK/data/$part.parquet" --repos "$WORK/repos" --out "$WORK/hop/$part"
    cp "$WORK/hop/$part/hop_depth.csv" "$WORK/hop/hop_depth_$part.csv"
    python "$CODE/precompute.py" graphs --data "$WORK/data/$part.parquet" --repos "$WORK/repos" --out "$WORK/graphs"
  done
  echo "test set ready ($(wc -l < "$WORK/data/test_ids.txt") tasks + $(wc -l < "$WORK/data/test_ext_ids.txt") extension). Commit data/test_ids.txt and data/test_ext_ids.txt now, then: python $CODE/runner.py all --work $WORK --split test"
fi
