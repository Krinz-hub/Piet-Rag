#!/usr/bin/env python3
"""Convenience script wrapper for versioned PIET index management."""

from __future__ import annotations

import sys

from piet_rag.cli import main


if __name__ == "__main__":
    # Delegates to `piet-rag index ...` so all config/env handling stays unified.
    sys.argv = [sys.argv[0], "index", *sys.argv[1:]]
    main()
