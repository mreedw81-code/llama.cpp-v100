"""Keep this reference import out of any repository-wide pytest collection.

The imported tools are offline analysis scripts from another project. Several of
them are named ``test_*.py`` and test their own fixtures inside ``tools/``, so a
bare ``pytest`` run from the repository root would try to collect them and fail.
They are reference material and are not part of this repository's test suite.
"""

collect_ignore_glob = ["tools/test_*.py"]
