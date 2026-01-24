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
    #Получает из LLM название объекта статьи
    prompt = f"""
    The text of the article is shown below. Your task is to determine which object you are talking about. 
    Just give me the short name.
    The text of the article:
    {article_text[:2000]}
    """
    response = ollama.chat(model=model, messages=[{"role": "user", "content": prompt}])
    result = response["message"]["content"].strip()
    print('Объект: ', result)
    return result

def extract_params(article_text, title, model=ol_model):
    #Использует LLM для извлечения параметров и их значений в формате CSV.
    prompt = f"""
    Analyze the web page with the article about the object "{title}".
    Extract the values of the taxonomic classification (ts-Taxonomy-rang-label and ts-Taxonomy-rang-name) and print it line by line strictly in the format: "Rank: Value" (example: "Domain: Eukaryotes").
    No explanations, no numbering, no extra lines.
    The text of the article:
    {article_text[:4096]}
    """
    response = ollama.chat(
        model=model,
        messages=[{'role': 'user', 'content': prompt}]
    )

    result = [line.strip() for line in response['message']['content'].split("\n") if line.strip()]
    print('Найдены параметры объекта: ', result)
    return result


def get_embeddings(fragments, model="all-MiniLM-L6-v2"):
    #Создаёт эмбеддинги по параметрам объекта
    model = SentenceTransformer(model_name)
    embeddings = model.encode(fragments)
    print("Пример первого эмбеддинга:", embeddings)
    return embeddings

def main():
    urls = [
        "https://en.wikipedia.org/wiki/Cat",
        "https://en.wikipedia.org/wiki/Dog",
    ]
    titles = []
    print("Парсинг статей...")
    for i, url in enumerate(urls):

        text = get_article_text(url)
        title = extract_title(text)
        titles.append(title)
        fragments = extract_params(text, title)
        get_embeddings(fragments)

if __name__ == "__main__":
    main()
