# @shopg41/las

Zero-dependency client and CLI for the **LAS** checked-work harness (MIT).

The local harness serves the work-loop API at `http://127.0.0.1:8787`:
submit a work order, read the verified diff or blocked reason, then apply
explicitly.

```sh
npx @shopg41/las executors
npx @shopg41/las create "implement the missing function" --task code.fill \
  --params '{"file":"path/to/task.ts","symbol":"fnName"}'
npx @shopg41/las get <work-id>
npx @shopg41/las log <work-id>
npx @shopg41/las apply <work-id>
```

Or from code:

```js
import { LasClient } from "@shopg41/las"

const client = new LasClient() // LAS_URL or http://127.0.0.1:8787
const work = await client.createWork("implement the missing function", "code.fill", {
  file: "task.ts",
  symbol: "fnName",
})
console.log(await client.getWork(work.id))
```

MIT licensed, copyright shopG41 contributors. Model weights:
<https://huggingface.co/shopg41/las>.
