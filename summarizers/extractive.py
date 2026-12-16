# Complete Fixed summarizers/extractive.py
import re
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
from sumy.summarizers.luhn import LuhnSummarizer
from sumy.summarizers.lsa import LsaSummarizer


def _english_tokenizer():
    """Use deterministic regex sentence splitting without downloading NLTK data."""
    import nltk
    tokenizer = Tokenizer.__new__(Tokenizer)
    tokenizer._language = "english"
    tokenizer._sentence_tokenizer = nltk.RegexpTokenizer(r"(?<=[.!?])\s+", gaps=True)
    class RegexWordTokenizer:
        def tokenize(self, text):
            return re.findall(r"[^\W\d_]+(?:['-][^\W\d_]+)*", text, flags=re.UNICODE)
    tokenizer._word_tokenizer = RegexWordTokenizer()
    return tokenizer

def _summarize_with(summarizer, text: str, sentences_count: int = 2) -> str:
    """Helper function to apply any sumy summarizer to text"""
    try:
        if not text or not text.strip():
            return "[Error: Empty text provided]"
        
        # Create parser and tokenizer
        parser = PlaintextParser.from_string(text, _english_tokenizer())
        
        # Check if document has enough sentences
        if len(parser.document.sentences) < sentences_count:
            # If text has fewer sentences than requested, return the original text
            return text
        
        # Generate summary
        summary_sentences = summarizer(parser.document, sentences_count)
        
        # Convert sentences to string
        summary_text = " ".join(str(sentence) for sentence in summary_sentences)
        
        if not summary_text.strip():
            return "[Error: Generated empty summary]"
            
        return summary_text
        
    except Exception as e:
        return f"[Error: {str(e)[:100]}...]"

def summarize_lexrank(text: str, sentences_count: int = 2) -> str:
    """Generate extractive summary using LexRank algorithm (Graph-based)"""
    summarizer = LexRankSummarizer()
    summarizer.stop_words = ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']
    return _summarize_with(summarizer, text, sentences_count)

def summarize_luhn(text: str, sentences_count: int = 2) -> str:
    """Generate extractive summary using Luhn algorithm (Frequency-based)"""
    summarizer = LuhnSummarizer()
    summarizer.stop_words = ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']
    return _summarize_with(summarizer, text, sentences_count)

def summarize_lsa(text: str, sentences_count: int = 2) -> str:
    """Generate extractive summary using LSA algorithm (Latent Semantic Analysis)"""
    summarizer = LsaSummarizer()
    summarizer.stop_words = ['the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by']
    return _summarize_with(summarizer, text, sentences_count)
