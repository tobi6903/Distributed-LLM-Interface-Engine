# Demo video script (2-3 minutes)

*Say it in your own words. The lines are a guide, not something to read out.*

## Before recording
- Close Docker and other heavy apps. Plug in the charger.
- Stop any engine already running (Ctrl-C in its terminal).
- Open three terminals in the project folder, with large text. Run `source .venv/bin/activate` in each.
- Start fresh each time you record, or the prefix step shows no difference (the text is already cached).

## 0. Start (terminal 1)
```bash
python -m gateway.cluster --workers 2 --policy cache-aware --prefix-cache
```
Wait about 30 seconds, then in terminal 2:
```bash
python scripts/demo.py status
```
**Say:** "This is an LLM serving system I built: a router and two workers, each running a full copy of a small model. I wrote the serving layer with AI assistance."

## 1. One reply, streamed (terminal 2)
```bash
python scripts/demo.py ask "Explain how rain forms." --tokens 80
```
**Say:** "The model code is written from scratch in PyTorch, with a KV cache. Words are streamed as they are produced."

## 2. Several requests at once
```bash
python scripts/demo.py many
```
**Say:** "Continuous batching adds new requests between decoding steps, so they don't wait for each other to finish. In my load test it gave about 2.4 times the throughput of serving one at a time."

## 3. Prefix caching
```bash
python scripts/demo.py prefix
```
**Say:** "Both questions start with the same long instructions. The router sends the second to the worker that already read them, so its first word comes much sooner."
*In rehearsal: about 1050 ms, then 310 ms.*

## 4. A worker fails
Start a long reply:
```bash
python scripts/demo.py ask
```
While it is printing, **in a third terminal** (same setup):
```bash
python scripts/demo.py kill
```
Then:
```bash
python scripts/demo.py status
```
**Say:** "I killed the worker that was answering. The router moved the request to the other one, which continued from the words already sent. The reply did not restart."

## 5. Finish
Show the graphs in the README.

**Say:** "I studied how far a router should favour a worker's cached text over balancing load. In simulation, favouring it up to a limit cut slow-request time by 7 to 24 percent against least-connections routing. On two real GPUs it did not help with short openings. With long ones, chosen to favour it, slow-request time fell by about 8 percent at high load."

## If something goes wrong
| Problem | Fix |
|---|---|
| "address already in use" | Another engine is still running: stop it |
| "no worker is busy" | The reply had finished: run `ask` again and kill sooner |
| Prefix times look the same | Restart step 0 |
| To record again after step 4 | Restart step 0, which brings back the killed worker |
