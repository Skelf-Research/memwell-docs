# Use with LlamaIndex

Use `MemwellRetriever` to retrieve existing memories as LlamaIndex nodes. memwell
embeds the query on the server, so no client embedding model is needed. This is a
retriever, not a LlamaIndex `VectorStore`: manage collections and write memories
with the [Python client](client.md).

## Install

Start a server using the [quick start](quickstart.md) and populate a collection
with the Python client. From a checkout of
[memwell-python](https://github.com/Skelf-Research/memwell-python) that includes
`src/memwell_client/llama_index.py` and the `llama-index` extra, run:

```bash
python -m pip install '.[llama-index]'
```

Use a source checkout until a release containing this integration is available;
do not assume the current PyPI release includes it. The extra installs
`llama-index-core>=0.14,<0.15`. Once such a release is available, install it with
`python -m pip install 'memwell-client[llama-index]'`.

The client connects to `http://127.0.0.1:8000` by default. For another server, set
`MEMWELL_URL`. If it requires an API key, set `MEMWELL_API_KEY` in the client
environment.

## Retrieve existing memories

This example reads an existing `assistant` collection. Keep the client open while
using the retriever.

```python
from memwell_client import MemwellClient
from memwell_client.llama_index import MemwellRetriever

with MemwellClient() as client:
    retriever = MemwellRetriever(client, "assistant", k=3)
    for result in retriever.retrieve("what is the user learning?"):
        print(result.node.text, result.score)
```

Each result is a `NodeWithScore` containing a `TextNode`. Its ID is the server
memory ID converted to a string, and its text is the stored memory text. The node
copies memory metadata and adds authoritative `document_id` and `collection`
values, replacing any same-named metadata keys.

## Search modes and filters

Defaults are `k=10`, `mode="hybrid"`, and no filter. Choose `"vector"`, `"keyword"`,
or `"hybrid"` and pass an exact-match metadata filter:

```python
with MemwellClient() as client:
    retriever = MemwellRetriever(
        client,
        "assistant",
        k=5,
        mode="keyword",
        filter={"kind": "preference"},
    )
    results = retriever.retrieve("answers")
```

Scores are raw server scores without normalization. Hybrid reciprocal rank fusion
scores and vector cosine similarities have different scales. A `QueryBundle` is
also accepted: only its `query_str` is sent; its `embedding` is ignored because
embedding happens on the server.

## Async applications

Supply an `AsyncMemwellClient` for asynchronous HTTP requests. The sync client is
still required by the constructor. Configure both clients for the same server and
credentials; the caller owns and closes both clients.

```python
import asyncio

from memwell_client import AsyncMemwellClient, MemwellClient
from memwell_client.llama_index import MemwellRetriever


async def main():
    with MemwellClient() as client:
        async with AsyncMemwellClient() as async_client:
            retriever = MemwellRetriever(
                client, "assistant", k=3, async_client=async_client
            )
            results = await retriever.aretrieve("what is the user learning?")
            for result in results:
                print(result.node.text, result.score)


asyncio.run(main())
```

Without `async_client`, `aretrieve` runs the supplied sync client in a worker
thread using `asyncio.to_thread`. The retriever never closes either client.

## Optional answer generation

To generate an answer from retrieved memories, configure a LlamaIndex-compatible
LLM separately and pass it explicitly to `RetrieverQueryEngine.from_args`. In this
snippet, `llm` is your configured LLM instance:

```python
from llama_index.core.query_engine import RetrieverQueryEngine

with MemwellClient() as client:
    retriever = MemwellRetriever(client, "assistant", k=3)
    query_engine = RetrieverQueryEngine.from_args(retriever, llm=llm)
    response = query_engine.query("what is the user learning?")
    print(response)
```

Answer generation may contact the configured model provider and incur its charges.
The memwell extra does not include a configured LLM or model-provider credentials.
Plain `retrieve` and `aretrieve` do not need this answer-generation step.
