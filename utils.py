import re
import string

def clean_text(text: str) -> str:
    """
    Cleans Tamil text by removing special characters, numbers, and extra spaces.
    Preserves Tamil characters and basic punctuation if needed.
    """
    if not isinstance(text, str):
        return ""
    
    # Remove URLS
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove mentions/hashtags
    text = re.sub(r'@\w+|#\w+', '', text)
    
    # Keep Tamil characters (\u0B80-\u0BFF), English letters, and spaces
    # You might want to remove English if strict Tamil only, but often names are in English.
    # The prompt says "Clean Tamil text", usually implies removing noise.
    # Keeping punctuation might be useful, but standard is often to remove.
    # Let's keep Tamil script, English script, and spaces.    
    # text = re.sub(r'[^\u0B80-\u0BFFa-zA-Z\s]', '', text) 
    
    # Remove punctuation but keep ? and !
    # Create a translator that removes all punctuation EXCEPT ? and !
    remove_punct = str.maketrans('', '', string.punctuation.replace('?', '').replace('!', ''))
    text = text.translate(remove_punct)
    
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text
