# Historical Python entry points

The project root provides the DARA entry points `dara_uplift.py` and `dara_clip.py`. The current paper workflow starts at [`script/dara_paper.py`](../../../script/dara_paper.py).

The files here forward the former commands to their counterparts in the DARA tree. From the repository root, a historical command can be run with `python archive/legacy/compat/ludvig_uplift.py --help` after setting up the project's Python environment. When a historical script imports the former module names, prepend `$PWD/archive/legacy/compat` to that invocation's `PYTHONPATH`.
