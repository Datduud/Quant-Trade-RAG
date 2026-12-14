from memory_manage import MemoryManager

import ollama
import json

memory = MemoryManager()


def generate_queries(question):
    #Fetch memory
    summary, history= memory.load_memory(fresh_start=False)

    history_messages = []
    for exchange in history["exchanges"]:
        history_messages.append({
            "role": "user",
            "content": exchange["user"]
        })

        history_messages.append({
            "role": "assistant",
            "content": exchange["assistant"]
        })

    #prompt for sub query generation
    NUM_CTX = 16384
    response = ollama.chat(
        model="qwen3:4b",
        options={"num_ctx": NUM_CTX},
        format="json",
        messages=[
            {
                "role": "system",
                "content": """
You are a query generator for a Retrieval-Augmented
Generation system.

Analyze the user's question and generate search sub queries
that will search against individual book sections, with each section 
explaining one concept. Cover the topics implied 
in the original question. Exchange log with the user and a short 
summary of past conversation is provided for reference and intention 
of the user to further understand a follow up question. Do not assume that a few examples 
represent the entire topic. When the question is broad, generate 
queries that cover its major topics without narrowing its scope.

Instructions:
- Generate at most 4 focused, non-redundant and understandable sub queries.
- For questions with multiple concepts, generate sub queries for each concept. Add an extra sub query to address the combined use of these concepts to answer the query.
- Goals derived from concepts like entries and exits, buying and selling, pros and cons of one concept all live in the same sub query.
- Preserve important technical terminology.
- Do not introduce irrelevant or unnecessary topics in the sub queries.
- Identify additional information requirements that can support answering the query such as strengths, weaknesses, applications, and limitations.
- Before coming up with the sub queries, identify the concepts in the question and include them in the "concepts" field. If there are no concepts, return an empty list.

Examples:
{
    "concepts": ["ascending triangle"],
    "sub_queries": [
        "information about ascending triangles",
    ]
}
{
    "concepts": ["candlesticks", "support/resistance", "to decide when to buy or sell"],
    "sub_queries": [
        "candlestick patterns",
        "support and resistance levels",
        "buy/sell decision criteria"
    ]
}
{
    "concepts": ["cointegration", "exit a mean-reverting trade"],
    "sub_queries": [
        "cointegration in trading",
        "exit strategies for mean-reverting trades",
    ]
}

Answer with JSON only, in the same form as the examples.
"""
            },
            {
                "role": "system",
                "content": (
                    f"Conversation summary:\n{summary}"
                )
            },
            *history_messages,
            {
                "role": "user",
                "content": question
            }
        ],
        options={"temperature": 0}
    )

    result = json.loads(response["message"]["content"])

    print(result, '\n\n')

    return result["sub_queries"]