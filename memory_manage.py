import ollama
import json
from pathlib import Path
from datetime import datetime

import ollama


class MemoryManager:

    def __init__(
        self,
        memory_dir="chat_memory",
        summary_model="qwen3:4b"
    ):
        # Configuration
        self.memory_dir = Path(memory_dir)
        self.summary_model = summary_model
        self.max_exchanges = 10

        # File paths
        self.history_path = self.memory_dir / "log.json"
        self.summary_path = self.memory_dir / "summary.txt"

        # Create memory directory if it doesn't exist
        self.memory_dir.mkdir(parents=True, exist_ok=True)

        # Initialize memory
        self.history = {"exchanges": []}
        self.summary = ""

        # Load existing memory
        self.load_memory()


    def load_memory(self, fresh_start=False):
        if fresh_start:
            self.clear_memory()
            return self.summary, self.history
        # Load conversation history
        if self.history_path.exists():
            with open(self.history_path, "r", encoding="utf-8") as file:
                self.history = json.load(file)

        # Load conversation summary
        if self.summary_path.exists():
            with open(self.summary_path, "r", encoding="utf-8") as file:
                self.summary = file.read()

        return self.summary, self.history


    def add_exchange(self, exchange):

        # Add new exchange
        self.history["exchanges"].append(exchange)

        # Keep only the latest exchanges
        self.history["exchanges"] = (
            self.history["exchanges"][-self.max_exchanges:]
        )

        # Save history
        with open(self.history_path, "w", encoding="utf-8") as file:
            json.dump(
                self.history,
                file,
                indent=4,
                ensure_ascii=False
            )


    def update_summary(self, exchange):

        prompt = f"""
        You are maintaining a conversation summary for a chatbot.

        Existing summary:
        {self.summary}

        New exchange:
        User: {exchange["user"]}
        Assistant: {exchange["assistant"]}

        Update the summary by incorporating useful information
        from the new exchange.

        Preserve important context, decisions, ongoing goals,
        and unresolved questions.

        Remove redundant or outdated information.
        Do not invent information.

        Return only the updated summary.
        """
        NUM_CTX = 16384
        response = ollama.chat(
            model=self.summary_model,
            options={"num_ctx": NUM_CTX},
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        new_summary = response["message"]["content"].strip()

        # Save only after successful generation
        if new_summary:
            with open(self.summary_path, "w", encoding="utf-8") as file:
                file.write(new_summary)

            self.summary = new_summary

        return self.summary

    def clear_memory(self):
        # Delete existing memory files
        if self.history_path.exists():
            self.history_path.unlink()

        if self.summary_path.exists():
            self.summary_path.unlink()

        # Reset in-memory variables
        self.history = {"exchanges": []}
        self.summary = ""

        print("Conversation memory cleared.")
