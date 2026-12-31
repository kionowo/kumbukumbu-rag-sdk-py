# Contributing

Bug reports, documentation fixes and code are welcome. For a large change, open
an issue first.

Python 3.12 or later. These are the commands CI runs:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

ruff check .
mypy src
pytest --ignore=tests/integration
```

Coverage stays at 100 %.

The tests against a real server are run by hand. They delete what their tenant
holds, so use a server made for that:

```bash
export KUMBUKUMBU_RAG_URL=http://localhost:8000 KUMBUKUMBU_RAG_API_KEY=my-key
pytest --no-cov tests/integration
```

Contributions are accepted under the [Apache License 2.0](LICENSE).
