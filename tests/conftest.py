"""Make source and benchmark modules importable when tests run via pytest."""

try:
    from ._bootstrap import PROJECT_ROOT, SCRIPTS_ROOT, SRC_ROOT  # noqa: F401
except ImportError:
    from _bootstrap import PROJECT_ROOT, SCRIPTS_ROOT, SRC_ROOT  # type: ignore # noqa: F401
