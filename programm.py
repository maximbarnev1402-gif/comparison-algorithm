import requests
from bs4 import BeautifulSoup


def get_article_text(url):
    """Получает текст статьи по URL"""
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()

    return response.text


def main():
    urls = [
        "https://en.wikipedia.org/wiki/Cat",
        "https://en.wikipedia.org/wiki/Dog",
    ]

    print("Парсинг статей...")
    for url in urls:
        text = get_article_text(url)
        print(url, "->", text)


if __name__ == "__main__":
    main()
