#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
source scripts/pins.sh

upstream_head=$(git ls-remote --exit-code "$UPSTREAM_REPO" HEAD | cut -f1)
gb10_head=$(git ls-remote --exit-code "$ENGINE_REPO" HEAD | cut -f1)
[[ $upstream_head =~ ^[a-f0-9]{40}$ && $gb10_head =~ ^[a-f0-9]{40}$ ]]
printf '### Upstream pin check\n\n| Component | Pinned / Base | Upstream HEAD | Status |\n|---|---|---|---|\n'
printf '| Infernix (upstream) | SM 12.0a fork (`%s`) | `%s` | tracked |\n' "${ENGINE_COMMIT:0:12}" "$upstream_head"
printf '| Infernix GB10 fork | SM 12.0a fork (`%s`) | `%s` | tracked |\n' "${ENGINE_COMMIT:0:12}" "$gb10_head"

python3 - "$MODEL_REPO" "$MODEL_REV" "$MODEL_FILE" "$MODEL_SHA256" "$PLE_FILE" "$PLE_SHA256" \
    "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_FILE" "$DRAFT_SHA256" <<'PY'
import json
import sys
from urllib.request import urlopen


def compare(name, repo, revision, expected):
    base = f"https://huggingface.co/api/models/{repo}"
    with urlopen(base, timeout=20) as response:
        head = json.load(response)["sha"]
    with urlopen(f"{base}/tree/{head}", timeout=20) as response:
        actual = {entry["path"]: entry.get("lfs", {}).get("oid") for entry in json.load(response)}
    identical = all(actual.get(file) == digest for file, digest in expected.items())
    status = "artifact bytes unchanged" if identical else "review changed or missing artifact"
    print(f"| {name} | `{revision}` | `{head}` | {status} |")


model_repo, model_rev, model_file, model_sha, ple_file, ple_sha, draft_repo, draft_rev, draft_file, draft_sha = sys.argv[1:]
compare("FastQ and PLE", model_repo, model_rev, {model_file: model_sha, ple_file: ple_sha})
compare("DFlash2 draft", draft_repo, draft_rev, {draft_file: draft_sha})
PY
