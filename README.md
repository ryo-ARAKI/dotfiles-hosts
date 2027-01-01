# dotfiles-hosts

DGX launch abbreviations select the managed `ollama-coding`, `ollama-research`,
and `ollama-fast` profiles explicitly.
For gpt-oss, use `codex --profile ollama-coding -m gpt-oss:120b`.
Deploy the corresponding private Ollama profiles as well as this host overlay.

The legacy `codex-dgx-refresh` generator is retired and removed from the
manifest, so reinstalling this overlay cannot recreate `ollama-launch`.
During migration, back up the deployed `~/.local/bin/codex-dgx-refresh`,
`~/.codex/ollama-launch.config.toml`, and `~/.codex/model.json`, verify the
backup contents and permissions, then remove them from their active locations.
The installer does not automatically delete targets removed from a manifest.
Keep those backups for rollback; do not run the retired generator again.

## Muse inference for a local Codex workspace

The remote `dgx` manifest installs `bin/dgx-muse` as `~/.local/bin/dgx-muse`.
Install this helper before enabling the local fish launcher from dotfiles-public.
The DGX account needs Python 3.12, Docker with NVIDIA CDI, Ollama on loopback port 11434, `ss`, `ps` and its private `/run/user/<uid>` directory.
Use the same DGX account from every terminal.

- `dgx-muse status` reports NVFP4 readiness and managed usage without starting a model.
- `dgx-muse session bf16` and `dgx-muse session nvfp4` are SSH channels owned by the local launcher.
  The launcher waits for `READY` and keeps stdin open until Codex exits.
  A short exclusive lock serializes decisions. Shared model locks cover startup and the whole session.
- `dgx-muse stop bf16` unloads only `muse-glimmer-1.5:30b-gguf-bf16`.
  `dgx-muse stop nvfp4` stops only the verified container ID.
  Finish managed sessions and check independent clients before stopping.
  Direct Ollama and vLLM requests bypass the session locks.

NVFP4 uses the cached vLLM digest and the two revisions pinned in `bin/dgx-muse`.
Keep `~/llm-benchmark/glimmer-comparison/{nvfp4,nvfp4-assistant}` and their `revision.txt` files intact.
The helper mounts both directories read-only and disables image pulls and online model retrieval.
The `codex-muse-nvfp4` container exposes `glimmer` at `127.0.0.1:18432`, with 262144 context tokens, one sequence, GPU memory utilization 0.48 and 15 DFlash draft tokens.
The reasoning and tool parsers both use `muse_glimmer`.

Cold launches require 36 GiB available for INT4 (`check-int4`), 80 GiB for BF16 and 68 GiB for NVFP4.
These estimates include headroom for the GB10. They cannot reserve memory against other workloads.
Retry after a pending Ollama load completes. The helper refuses a switch while a runner is missing from Ollama's model list.
A server that remains unhealthy for 20 minutes requires inspection.
Follow `docker logs -f codex-muse-nvfp4` during startup. Docker removes this container and its logs on exit.
If identity checks fail, inspect `docker ps -a`, `docker inspect codex-muse-nvfp4` and `ss -ltnp` before retrying.
For rollback, finish all sessions, stop the managed models and disconnect the tunnels before restoring the previous launcher.
Removing a manifest row leaves its deployed file in place.
