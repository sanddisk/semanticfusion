# Complete Fixed summarizers/abstractive.py
from transformers import pipeline
import torch
import streamlit as st

class AbstractiveSummarizer:
    def __init__(self, model_name: str = "facebook/bart-large-cnn", local_files_only: bool = False):
        """Initialize abstractive summarizer with proper error handling"""
        if local_files_only:
            import os
            os.environ["HF_HUB_OFFLINE"] = "1"
        self.model_name = model_name
        self.pipe = None
        
        try:
            # Try to load the primary model
            self.pipe = pipeline(
                "summarization",
                model=model_name,
                framework="pt",
                device=-1,  # Force CPU
                model_kwargs={
                    "torch_dtype": torch.float32,
                },
                truncation=True
            )
            print(f"Successfully loaded {model_name}")
            
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")
            
            # Fallback to a lighter model
            try:
                self.model_name = "sshleifer/distilbart-cnn-12-6"
                self.pipe = pipeline(
                    "summarization",
                    model=self.model_name,
                    framework="pt",
                    device=-1,
                    model_kwargs={
                        "torch_dtype": torch.float32,
                    },
                    truncation=True
                )
                print(f"Successfully loaded fallback model: {self.model_name}")
                
            except Exception as e2:
                # Second fallback to an even lighter model
                try:
                    self.model_name = "sshleifer/distilbart-cnn-6-6"
                    self.pipe = pipeline(
                        "summarization",
                        model=self.model_name,
                        framework="pt",
                        device=-1,
                        model_kwargs={
                            "torch_dtype": torch.float32,
                        },
                        truncation=True
                    )
                    print(f"Successfully loaded second fallback model: {self.model_name}")
                    
                except Exception as e3:
                    print(f"All models failed to load: {e3}")
                    raise Exception(f"Could not load any abstractive summarization model. Last error: {e3}")

    def _summarize_once(self, text: str, max_length: int = 180, min_length: int = 30) -> str:
        """Summarize a single chunk of text"""
        if not self.pipe:
            return "[Error: Model not loaded]"
            
        try:
            # Ensure text is not empty and not too short
            if not text.strip():
                return "[Error: Empty text provided]"
            
            if len(text.split()) < min_length:
                return text  # Return original if too short to summarize
            
            # Run summarization
            result = self.pipe(
                text,
                max_length=max_length,
                min_length=min_length,
                do_sample=False,
                truncation=True,
                clean_up_tokenization_spaces=True,
            )
            
            # Extract summary text
            if isinstance(result, list) and len(result) > 0:
                if isinstance(result[0], dict) and "summary_text" in result[0]:
                    return result[0]["summary_text"]
            
            return str(result)
            
        except Exception as e:
            return f"[Summarization Error: {str(e)[:100]}...]"

    def summarize(self, text: str, max_length: int = 150, min_length: int = 30) -> str:
        """
        Summarize text with chunking for long inputs.
        Handles token limits by breaking text into manageable chunks.
        """
        if not text or not text.strip():
            return "[Error: No text to summarize]"

        # Clean the text
        text = text.strip()
        
        # For very short texts, return as-is
        if len(text.split()) < min_length:
            return text

        # Heuristic chunking by characters to stay within token limits
        # BART-large has ~1024 token limit, so we use conservative character limits
        max_chunk_chars = 2000  # Conservative limit
        
        if len(text) <= max_chunk_chars:
            # Text is short enough, summarize directly
            try:
                return self._summarize_once(text, max_length=max_length, min_length=min_length)
            except Exception as e:
                return f"[Error: {str(e)[:100]}...]"

        # Split into chunks for longer texts
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + max_chunk_chars, text_length)
            
            # Try to find a good breaking point (sentence boundary)
            chunk = text[start:end]
            
            if end < text_length:  # Not the last chunk
                # Look for sentence boundaries
                last_period = chunk.rfind('.')
                last_exclamation = chunk.rfind('!')
                last_question = chunk.rfind('?')
                
                # Find the latest sentence boundary
                sentence_end = max(last_period, last_exclamation, last_question)
                
                # If we found a good breaking point and it's not too early
                if sentence_end > len(chunk) * 0.6:
                    end = start + sentence_end + 1
                    chunk = text[start:end]
            
            chunks.append(chunk.strip())
            start = end

        # Summarize each chunk
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            try:
                summary = self._summarize_once(chunk, max_length=120, min_length=20)
                chunk_summaries.append(summary)
            except Exception as e:
                chunk_summaries.append(f"[Chunk {i+1} Error: {str(e)[:50]}...]")

        # Combine chunk summaries
        combined_summary = " ".join(chunk_summaries)
        
        # If the combined summary is still too long, summarize it again
        if len(combined_summary) > max_chunk_chars:
            try:
                final_summary = self._summarize_once(
                    combined_summary, 
                    max_length=max_length, 
                    min_length=min_length
                )
                return final_summary
            except Exception as e:
                # If final summarization fails, return the combined chunk summaries
                return combined_summary
        
        return combined_summary
