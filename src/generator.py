"""Generator module for creating answers using LLM or Local Mode"""

from typing import Dict, Any, Optional, List
try:
    from openai import OpenAI  # type: ignore
except Exception:
    OpenAI = None  # type: ignore
from .config import settings


class Generator:
    """Generates answers using OpenAI GPT models or a local heuristic"""
    
    def __init__(self, api_key: Optional[str] = None, use_local: Optional[bool] = None):
        self.use_local = settings.use_local_mode if use_local is None else use_local
        if self.use_local:
            self.api_key = None
            self.model = "local-keyword-generator"
            self.temperature = settings.temperature
            self.max_tokens = settings.max_tokens
            self.client = None
        else:
            self.api_key = api_key or settings.openai_api_key
            self.model = settings.model_name
            self.temperature = settings.temperature
            self.max_tokens = settings.max_tokens
            if OpenAI is None:
                raise RuntimeError("OpenAI client not available; set USE_LOCAL_MODE=true or install openai")
            self.client = OpenAI(api_key=self.api_key)
    
    def generate_answer(
        self,
        query: str,
        context: str,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """
        Generate answer based on query and retrieved context
        
        Args:
            query: User's question
            context: Retrieved document context
            conversation_history: Optional chat history
            
        Returns:
            Dictionary containing answer and metadata
        """
        if self.use_local:
            answer = self._local_generate(query, context)
            confidence = self._calculate_confidence(context, answer)
            return {
                "answer": answer,
                "confidence": confidence,
                "model": self.model,
                "tokens_used": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
            }
        else:
            system_prompt = self._create_system_prompt()
            user_prompt = self._create_user_prompt(query, context)
            messages = [{"role": "system", "content": system_prompt}]
            if conversation_history:
                messages.extend(conversation_history)
            messages.append({"role": "user", "content": user_prompt})
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            answer = response.choices[0].message.content
            confidence = self._calculate_confidence(context, answer)
            return {
                "answer": answer,
                "confidence": confidence,
                "model": self.model,
                "tokens_used": response.usage.total_tokens,
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens
            }
    
    def generate_streaming_answer(
        self,
        query: str,
        context: str
    ):
        """
        Generate answer with streaming response
        
        Args:
            query: User's question
            context: Retrieved document context
            
        Yields:
            Chunks of the generated answer
        """
        if self.use_local:
            # Simple streaming: yield characters of the local answer
            answer = self._local_generate(query, context)
            for ch in answer:
                yield ch
        else:
            system_prompt = self._create_system_prompt()
            user_prompt = self._create_user_prompt(query, context)
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=True
            )
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
    
    def _create_system_prompt(self) -> str:
        """Create system prompt for the LLM"""
        return """You are a helpful AI assistant that answers questions based on provided document context.

Your responsibilities:
1. Answer questions accurately using ONLY the information from the provided context
2. If the context doesn't contain enough information to answer fully, say so
3. Cite sources when referencing specific information
4. Be concise but comprehensive
5. If you're uncertain, express that uncertainty
6. Do not make up information or use knowledge outside the provided context

Format your answers clearly with:
- Direct answer to the question
- Supporting details from the context
- Source citations in brackets like [Source 1]
"""
    
    def _create_user_prompt(self, query: str, context: str) -> str:
        """Create user prompt with query and context"""
        return f"""Based on the following context from documents, please answer the question.

CONTEXT:
{context}

QUESTION: {query}

Please provide a clear, accurate answer based solely on the context provided above. If the context doesn't contain sufficient information to answer the question, please state that explicitly."""
    
    def _calculate_confidence(self, context: str, answer: str) -> float:
        """
        Calculate confidence score for the answer
        
        This is a simple heuristic based on:
        - Length of context
        - Presence of uncertainty phrases in answer
        
        Returns:
            Confidence score between 0 and 1
        """
        confidence = 0.7  # Base confidence
        
        # Reduce confidence if answer contains uncertainty phrases
        uncertainty_phrases = [
            "i don't know",
            "not sure",
            "unclear",
            "cannot determine",
            "insufficient information",
            "not mentioned",
            "doesn't say"
        ]
        
        answer_lower = answer.lower()
        for phrase in uncertainty_phrases:
            if phrase in answer_lower:
                confidence -= 0.2
                break
        
        # Adjust based on context length
        if len(context) < 200:
            confidence -= 0.1
        elif len(context) > 2000:
            confidence += 0.1
        
        # Ensure confidence is between 0 and 1
        return max(0.0, min(1.0, confidence))

    def _local_generate(self, query: str, context: str) -> str:
        """Local heuristic answer: select sentences in context matching query keywords."""
        import re
        q_tokens = [w for w in query.lower().split() if len(w) > 3]
        if not context.strip():
            return "I couldn't find relevant information in the documents."
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", context) if s.strip()]
        scored = []
        for s in sentences:
            score = sum(1 for w in q_tokens if w in s.lower())
            if score > 0:
                scored.append((score, s))
        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [s for _, s in scored[:3]] or sentences[:2]
        return " ".join(selected)
    
    def generate_summary(self, text: str, max_length: int = 200) -> str:
        """
        Generate a summary of the given text
        
        Args:
            text: Text to summarize
            max_length: Maximum length of summary
            
        Returns:
            Summary string
        """
        messages = [
            {
                "role": "system",
                "content": "You are a helpful assistant that creates concise summaries."
            },
            {
                "role": "user",
                "content": f"Please summarize the following text in {max_length} words or less:\n\n{text}"
            }
        ]
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.3,
            max_tokens=max_length * 2
        )
        
        return response.choices[0].message.content
