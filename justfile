set fallback := true
repo_root := justfile_directory()
python_qc_justfile := env_var_or_default("OPENCODE_PYTHON_QC_JUSTFILE", "/home/dzack/ai/quality-control/justfile")

[private]
default:
    @just test

[private]
install:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{repo_root}}"
    exec uv sync --dev

[private]
_format:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{repo_root}}"
    exec uv run ruff format src tests

[private]
_lint:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{repo_root}}"
    exec uv run ruff check src tests

[private]
_typecheck:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{repo_root}}"
    exec uv run basedpyright

[private]
_quality-control:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{repo_root}}"
    if git remote get-url origin >/dev/null 2>&1; then
        if [[ "$(git rev-parse --is-shallow-repository)" == "true" ]]; then
            git fetch --no-tags --prune --unshallow origin || true
        else
            git fetch --no-tags --prune origin || true
        fi
        git fetch --no-tags origin +refs/heads/main:refs/remotes/origin/main || true
        export DIFF_COVER_BASE="origin/main"
    fi
    just --justfile "{{python_qc_justfile}}" --working-directory "{{repo_root}}" _diff-cover
    just --justfile "{{python_qc_justfile}}" --working-directory "{{repo_root}}" _vulture
    exec just --justfile "{{python_qc_justfile}}" --working-directory "{{repo_root}}" _deptry

[private]
test: _lint _typecheck _quality-control

[private]
check: test

[private]
build:
    uv build --no-sources

[private]
bump:
    uv version --bump minor
    uv lock

[private]
clean:
    #!/usr/bin/env bash
    set -euo pipefail
    cd "{{repo_root}}"
    exec python -c "from pathlib import Path; import shutil; [shutil.rmtree(path, ignore_errors=True) for path in [Path('dist'), Path('build'), Path('.pytest_cache'), Path('.mypy_cache'), Path('.ruff_cache')]]; [shutil.rmtree(path, ignore_errors=True) for path in Path('.').glob('*.egg-info')]"

[private]
bump-patch: check
    uv version --bump patch
    git add pyproject.toml uv.lock
    git commit -m "chore: bump version to v$(uv version | awk '{print $2}')"
    git tag "v$(uv version | awk '{print $2}')"

[private]
bump-minor: check
    uv version --bump minor
    git add pyproject.toml uv.lock
    git commit -m "chore: bump version to v$(uv version | awk '{print $2}')"
    git tag "v$(uv version | awk '{print $2}')"

[private]
release: check
    git push && git push --tags

[doc("Run one test file or an exact case in that file.")]
test-file file case="":
    @ai-test-focus --runner pytest --file {{quote(file)}} {{if case == "" { "" } else { "--case " + quote(case) }}}

[private]
test-commit:
    @ai-review-ci local-check --scope staged

[private]
test-push:
    @ai-review-ci local-check --scope push
