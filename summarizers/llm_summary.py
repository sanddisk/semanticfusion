# Complete Fixed summarizers/llm_summary.py
from apis.gemini_api import query_gemini

def summarize_with_gemini(text: str) -> str:
    """
    Generate intelligent summary using Gemini LLM.
    Handles multiple model answers and identifies conflicts or consensus.
    """
    try:
        if not text or not text.strip():
            return "[Error: No text to summarize]"
        
        # Enhanced prompt for better summarization
        prompt = f"""You are an expert research assistant tasked with summarizing multiple AI model responses to a question. 

Your task:
1. Analyze the following set of model answers
2. Identify key points and main themes
3. Note any conflicts or disagreements between models
4. Provide a concise, factual summary (3-4 sentences)
5. If there are conflicting answers, mention this briefly

Text to summarize:
{text}

Please provide a clear, objective summary that captures the essence of all responses:"""

        # Query Gemini with the enhanced prompt
        summary = query_gemini("gemini-1.5-flash", prompt)
        
        if not summary or not summary.strip():
            return "[Error: Generated empty summary from Gemini]"
            
        return summary.strip()
        
    except Exception as e:
        return f"[Error: Gemini summarization failed - {str(e)[:100]}...]"