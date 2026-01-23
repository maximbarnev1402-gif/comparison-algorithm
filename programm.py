import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import ollama

model_name="all-MiniLM-L6-v2"
ol_model = "gemma3:4b"

def get_article_text(url):
    #Получает текст статьи по URL
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()

    #Парсинг
    soup = BeautifulSoup(response.text, "html.parser").get_text(separator="\n").strip()
    return soup

def extract_title(article_text, model=ol_model):
    prompt = f"""
    The text of the article is shown below. Your task is to determine which object you are talking about. 
    Just give me the short name.
    The text of the article:
    {article_text[:4096]}
    """
    resp = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
    print(resp["message"]["content"].strip())
    return resp["message"]["content"].strip()

def get_embeddings(urls, titles, model_name="all-MiniLM-L6-v2"):
    #Создаёт эмбеддинги
    texts = [get_article_text(url) for url in urls]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts)

    print("Пример первого эмбеддинга:", embeddings[0])

def main():
    '''urls = [
        "https://en.wikipedia.org/wiki/Cat",
        "https://en.wikipedia.org/wiki/Dog",
    ]'''
    url = "https://en.wikipedia.org/wiki/Cat"
    titles = ["Кошка", "Собака"]

    print("Парсинг статей...")

    text = get_article_text(url)
    extract_title(text)

if __name__ == "__main__":
    main()
