# Use the controlled asynchronous harness as the sole runtime core

The clean harness implementation becomes the canonical runtime because it already provides tested SQLite recovery, permissions, SSE replay, isolated workspaces, and bounded tool execution. Domain code from the broader prototype is ported behind these contracts instead of retaining its rule-driven in-memory runtime, avoiding two competing definitions of Run state.

