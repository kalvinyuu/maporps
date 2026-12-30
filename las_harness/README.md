# las-harness

Python client and CLI for the **LAS** checked-work harness (MIT).

LAS turns an outcome into checked work: submit a work order, get a verified
diff or an explicit blocked result, then apply explicitly. The harness server
runs locally (`bunx @shopg41/las serve`, default `http://127.0.0.1:8787`).

```sh
pip install las-harness
las-harness executors
las-harness create "implement the missing function" --task code.fill \
  --params '{"file":"path/to/task.ts","symbol":"fnName"}'
las-harness get <work-id>
las-harness log <work-id>
las-harness apply <work-id>
```

Python:

```python
from las_harness import LasClient

client = LasClient()  # or LAS_URL / base_url
work = client.create_work("implement the missing function", "code.fill", {"file": "task.ts", "symbol": "fnName"})
print(client.get_work(work["id"]))
```

MIT licensed, copyright shopG41 contributors. Model weights:
<https://huggingface.co/shopg41/las>.
