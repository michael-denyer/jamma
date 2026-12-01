#!/bin/sh
uv lock --check || {
    echo "uv.lock is out of sync with pyproject.toml. Run: uv lock"
    exit 1
}
