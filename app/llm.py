from langchain_litellm import ChatLiteLLM

def get_llm():
    return ChatLiteLLM(
        model="groq/llama-3.1-8b-instant",  # ✅ REQUIRED
        temperature=0
    )
