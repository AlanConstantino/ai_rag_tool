"""RAG response generator using OpenAI."""
from __future__ import annotations

from openai import OpenAI

from config import config


SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

Instructions:
1. Answer the question using ONLY the information from the provided context
2. If the context doesn't contain enough information to answer, say so clearly
3. When citing information, reference the source number (e.g., [Source 1])
4. Be concise but thorough in your response
5. If multiple sources provide relevant information, synthesize them
6. Do not make up information that isn't in the context"""


class Generator:
    """Generates responses using retrieved context and OpenAI."""

    def __init__(
        self,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.7,
    ):
        """
        Initialize the generator.

        Args:
            model: OpenAI model to use
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature
        """
        self.model = model or config.openai.llm_model
        self.max_tokens = max_tokens or config.openai.llm_max_tokens
        self.temperature = temperature

        self.client = OpenAI(api_key=config.openai.api_key)

    def generate(
        self,
        query: str,
        context: str,
        system_prompt: str | None = None,
        conversation_history: list[dict] | None = None,
    ) -> str:
        """
        Generate a response based on query and context.

        Args:
            query: User's question
            context: Retrieved context from RAG
            system_prompt: Optional custom system prompt
            conversation_history: Optional previous messages for multi-turn

        Returns:
            Generated response string
        """
        messages = []

        # System message
        messages.append({
            "role": "system",
            "content": system_prompt or SYSTEM_PROMPT,
        })

        # Add conversation history if provided
        if conversation_history:
            messages.extend(conversation_history)

        # User message with context
        user_message = f"""Context:
{context}

Question: {query}

Please answer the question based on the context provided above."""

        messages.append({
            "role": "user",
            "content": user_message,
        })

        # Generate response
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )

        return response.choices[0].message.content

    def generate_with_sources(
        self,
        query: str,
        results: list[dict],
        system_prompt: str | None = None,
    ) -> dict:
        """
        Generate a response with source citations.

        Args:
            query: User's question
            results: Retrieved search results
            system_prompt: Optional custom system prompt

        Returns:
            Dict with 'answer' and 'sources' keys
        """
        # Format context with source numbers
        context_parts = []
        sources = []

        for i, result in enumerate(results, 1):
            content = result["content"]
            source = result.get("source", "Unknown")
            title = result.get("title", "Untitled")

            context_parts.append(f"[Source {i}]\n{content}")
            sources.append({
                "number": i,
                "title": title,
                "url": source,
                "doc_type": result.get("doc_type", "unknown"),
            })

        context = "\n\n".join(context_parts)

        answer = self.generate(query, context, system_prompt)

        return {
            "answer": answer,
            "sources": sources,
        }
