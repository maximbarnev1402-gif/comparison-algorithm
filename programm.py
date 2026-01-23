import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
model_name="all-MiniLM-L6-v2"

def get_article_text(url):
    """Получает текст статьи по URL"""
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    paragraphs = soup.find_all("p")
    text = "".join([p.get_text() for p in paragraphs])

    return text

def get_embeddings(urls, titles, model_name="all-MiniLM-L6-v2"):
    """
    Скачивает тексты и создаёт эмбеддинги.
    """
    texts = [get_article_text(url) for url in urls]

    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts)

    print("Пример первого эмбеддинга:", embeddings)

def main():
    urls = [
        "https://en.wikipedia.org/wiki/Cat",
        "https://en.wikipedia.org/wiki/Dog",
    ]
    titles = ["Кошка", "Собака"]

    print("Парсинг статей...")

    get_embeddings(urls, titles)

if __name__ == "__main__":
    main()
