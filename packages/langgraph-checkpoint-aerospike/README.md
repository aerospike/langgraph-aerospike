# LangGraph Checkpoint Aerospike

Store LangGraph checkpoints in Aerospike using the provided `AerospikeSaver`.

## Installation

Requires Python 3.11+ and Aerospike Server 8.2.0+. The package installs `aerospike-sdk` 1.1.x from PyPI (tested with 1.1.0).

```bash
pip install -U langgraph-checkpoint-aerospike
```

## Usage

1. Bring up Aerospike locally using the prebuilt [Aerospike Docker Image](https://hub.docker.com/_/aerospike):

```bash
docker run -d --name aerospike -p 3000:3000 --ulimit nofile=15000:15000 \
  -e STORAGE_GB=1 aerospike/aerospike-server:8.2.0.2
```

2. Point the saver at your cluster (Default):
   - `AEROSPIKE_HOST=127.0.0.1`
   - `AEROSPIKE_PORT=3000`
   - `AEROSPIKE_NAMESPACE=test`

3. Build a LangGraph graph and compile it with the saver as the checkpointer.
   Passing the same `thread_id` on a later run resumes from the persisted state:

   ```python
   from typing import Annotated, TypedDict

   from aerospike_sdk import Behavior
   from aerospike_sdk.sync import ClusterDefinition
   from langgraph.graph import START, END, StateGraph
   from langgraph.graph.message import add_messages
   from langchain_core.messages import HumanMessage

   from langgraph.checkpoint.aerospike import AerospikeSaver

   # 1. Connect to Aerospike and build the checkpointer.
   cluster = ClusterDefinition("127.0.0.1", 3000).connect()
   session = cluster.create_session(Behavior.DEFAULT)
   checkpointer = AerospikeSaver(session=session, namespace="test")


   # 2. Define a minimal LangGraph graph.
   class State(TypedDict):
       messages: Annotated[list, add_messages]


   def chatbot(state: State) -> State:
       last = state["messages"][-1].content
       return {"messages": [("assistant", f"You said: {last}")]}


   builder = StateGraph(State)
   builder.add_node("chatbot", chatbot)
   builder.add_edge(START, "chatbot")
   builder.add_edge("chatbot", END)

   # 3. Compile with the Aerospike checkpointer.
   graph = builder.compile(checkpointer=checkpointer)

   # 4. Each thread_id is a separate, persisted conversation.
   config = {"configurable": {"thread_id": "demo"}}
   graph.invoke({"messages": [HumanMessage("hello")]}, config)

   # 5. A later call with the same thread_id resumes from the saved state,
   #    even in a brand-new process — the history lives in Aerospike.
   result = graph.invoke({"messages": [HumanMessage("are you still there?")]}, config)
   for message in result["messages"]:
       message.pretty_print()
   ```

You can also inspect persisted checkpoints directly through the saver, e.g.
`checkpointer.get_tuple(config)` for the latest checkpoint or
`checkpointer.list(config)` to walk a thread's history. If checkpoint or metadata
deserialization fails, `list` and `alist` raise `RuntimeError` with the record key
rather than silently omitting that entry. Pending-write deserialization errors
can also stop iteration.

## Checkpoint Retention

Pass `ttl={"default_ttl": 60, "refresh_on_read": True}` to give checkpoints,
pending writes, and latest pointers a 60-minute TTL with read refresh. The
saver uses whole minutes for `default_ttl`. Without a positive whole-minute
TTL, the saver does not set an expiration override: with the default session
behavior, writes use the Aerospike namespace's default TTL (which may expire
records). The Docker image used above defaults to `default-ttl=0`, so those
records do not expire. Without a saver TTL override, `refresh_on_read` has no
effect.

With read refresh enabled, `get_tuple` refreshes the checkpoint it loads, any
associated pending-writes record it reads, and the latest pointer (if present).
`list` and `alist` also refresh the checkpoints and pending writes they visit,
including entries examined but excluded by a metadata filter. They refresh the
latest pointer once when they visit the first checkpoint. Prefetched records
beyond the requested `limit` are not refreshed.
