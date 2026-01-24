import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import ollama

st_model = SentenceTransformer("all-MiniLM-L6-v2")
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
    #Использует LLM для извлечения параметров и их значений в формате CSV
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


def get_result(path_a, path_b):
    """
    Жакар по узлам + общий префикс, итог 0..1
    """
    if not path_a or not path_b:
        return 0.0, 0.0, 0.0

    set_a, set_b = set(path_a), set(path_b)
    inter = len(set_a & set_b)
    union = len(set_a | set_b)
    jacc = inter / union if union else 0.0

    common_prefix = 0
    for x, y in zip(path_a, path_b):
        if x == y:
            common_prefix += 1
        else:
            break
    prefix = common_prefix / max(len(path_a), len(path_b))

    avarage = (jacc + prefix) / 2.0
    return jacc, prefix, avarage

def main():
    urls = [
        "https://en.wikipedia.org/wiki/Cat",
        "https://en.wikipedia.org/wiki/Dog",
    ]
    titles = []
    data = {} 
    print("Парсинг статей...")
    for i, url in enumerate(urls):
        text = get_article_text(url)
        title = extract_title(text)
        fragments = extract_params(text, title)
        if not fragments:
            print(f"Не найдено параметров для объекта '{title}'.")
        else:
            print(f"Извлечено параметров: {len(fragments)}")

        titles.append(title)
        data[title] = {"values": fragments}
    
    n = len(titles)
    if n < 2:
        print("\nНужно минимум 2 объекта для сравнения")
        return
    print("\n==================== Итоговое сравнения ====================")
    for i in range(n):
        for j in range(i + 1, n):
            t1, t2 = titles[i], titles[j]
            v1, v2 = data[t1]["values"], data[t2]["values"]
            jacc, pref, average = get_result(v1, v2)
            print(f"\n[{t1}]  <->  [{t2}]")
            print(f"  Таксономия: Jaccard={jacc:.3f}, Prefix={pref:.3f}, Итог={average:.3f}")

if __name__ == "__main__":
    main()
