#!/usr/bin/env node
/** CLI for the LAS checked-work harness (MIT). */
import { LasClient, LasError } from "./index.js"

const USAGE = `Usage: las-harness [--url URL] <command> [args]
Commands:
  executors                      list registered tasks
  list                           list work orders
  create <outcome> [--task code.fill] [--params JSON]
  get <id>                       show a work order
  log <id>                       show the work log
  run <id>                       re-run a work order
  apply <id>                     apply a verified work order`

function parseArgs(argv) {
  let url
  const rest = []
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === "--url") url = argv[++i]
    else rest.push(argv[i])
  }
  return { url, rest }
}

async function main() {
  const { url, rest } = parseArgs(process.argv.slice(2))
  const [command, ...args] = rest
  if (!command || command === "--help" || command === "-h") {
    console.error(USAGE)
    return 2
  }
  const client = new LasClient(url)
  let result
  try {
    if (command === "executors") result = await client.executors()
    else if (command === "list") result = await client.listWork()
    else if (command === "create") {
      if (!args[0]) throw new LasError("create needs an outcome")
      let task = "code.fill"
      let params = {}
      for (let i = 1; i < args.length; i++) {
        if (args[i] === "--task") task = args[++i]
        else if (args[i] === "--params") {
          try {
            params = JSON.parse(args[++i])
          } catch (error) {
            throw new LasError(`invalid --params JSON: ${error.message}`)
          }
        }
      }
      result = await client.createWork(args[0], task, params)
    } else if (command === "get") result = await client.getWork(required(args[0], "get"))
    else if (command === "log") result = await client.log(required(args[0], "log"))
    else if (command === "run") result = await client.runWork(required(args[0], "run"))
    else if (command === "apply") result = await client.applyWork(required(args[0], "apply"))
    else {
      console.error(`unknown command: ${command}\n\n${USAGE}`)
      return 2
    }
  } catch (error) {
    console.error(error instanceof LasError ? error.message : String(error))
    return 1
  }
  if (typeof result === "string") process.stdout.write(result.endsWith("\n") ? result : `${result}\n`)
  else console.log(JSON.stringify(result, null, 2))
  return 0
}

function required(value, command) {
  if (!value) throw new LasError(`${command} needs a work id`)
  return value
}

process.exit(await main())
