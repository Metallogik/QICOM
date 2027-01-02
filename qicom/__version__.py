"""The single numeric source of QICOM's version.

Between releases `main` carries a `.dev0` version, and that is deliberate: it
names the release being *worked towards*, never the last one. While
[Unreleased] holds entries under "Changes affecting numerical results", any
stable number here would claim a release that describes those changes - and
none does (see packaging/check_release_consistency.py, which enforces exactly
that, and CHANGELOG.md's own preamble for why a numerical-results section is
not optional in a scientific tool).

Bump to the stable number in the release commit, together with
pyproject.toml, CITATION.cff and the changelog section it names.
"""

__version__ = "1.2.0.dev0"
