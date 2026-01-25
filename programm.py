import requests
from bs4 import BeautifulSoup
from sentence_transformers import SentenceTransformer
import ollama
import faiss

st_model = SentenceTransformer("all-MiniLM-L6-v2")
ol_model = "gemma3:4b"

# Функция для получения текста статьи по URL
def get_article_text(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers)
    response.raise_for_status()

    #Парсинг
    soup = BeautifulSoup(response.text, "html.parser").get_text(separator="\n").strip()
    return soup

# Функция для извлечения названия объекта статьи
def extract_title(article_text, model=ol_model):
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

# Функция для извелчения параметров объекта
def extract_params(article_text, title, model=ol_model):
    prompt = f"""
    Analyze the web page with the article about the object "{title}".
    Extract the values of the Scientific classification (class="taxonrow") and print it line by line strictly in the format: "Rank: Value" (example: "Domain: Eukaryotes").
    No explanations, no numbering, no extra lines.
    The text of the article:
    {article_text[:4096]}
    """
    response = ollama.chat(
        model=model,
        messages=[{'role': 'user', 'content': prompt}]
    )

    result = [line.strip() for line in response['message']['content'].split("\n") if line.strip()]
    return result

# Функция сравнения строк по методу Жаккара и через поиск общего префикса, с приведением к среднему показателю схожести строк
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

# Функция для получения эмбеддингов
def get_embeddings(st_model, fragments):
    embeddings = st_model.encode(fragments)
    return embeddings

# Функция ищет наиболее похожий фрагмент query_frag в target_index
# Для IndexFlatL2 FAISS возвращает L2-расстояние (меньше = ближе)
def get_relevant_fragment(query_frag, target_index, st_model, target_frag, top_k=1):
    embs = st_model.encode([query_frag])
    D, I = target_index.search(embs, top_k)

    if len(I[0]) > 0 and I[0][0] != -1:
        idx = int(I[0][0])
        return target_frag[idx], float(D[0][0])
    return None, None
    
# Функция классифицирует результаты вычислений в соответствии с заданным отрезком
def get_classify(score, explicit=0.001, implicit=0.15):
    if score < explicit:
        return "Явное сходство"
    elif score < implicit:
        return "Неявное сходство"
    else: 
        return None 

# Функция для перевода L2 расстояния в similarity (0..1].
def l2_to_similarity(l2_distance):
    if l2_distance is None:
        return 0.0
    return 1.0 / (1.0 + float(l2_distance))

def main():
    urls = [
        "https://en.wikipedia.org/wiki/Cat",
        "https://en.wikipedia.org/wiki/Dog",
        "https://en.wikipedia.org/wiki/Anser_(bird)"
    ]
    titles = []
    data = {} 

    # Словари для хранения данных по каждой ссылке
    all_fragments = {}  # title -> fragments
    all_indices = {}  # title -> faiss index (fragments)

    print("Парсинг статей...")
    for i, url in enumerate(urls):
        text = get_article_text(url)
        title = extract_title(text)
        fragments = extract_params(text, title)
        if not fragments:
            print(f"Не найдено параметров для объекта '{title}'.")
        else:
            print(f"Извлечено параметров: {len(fragments)}")

        data[title] = {"values": fragments}

        # Получаем эмбединги
        embeddings = st_model.encode(fragments)

        # Создаём и сохраняем FAISS индексы
        index_fragments = faiss.IndexFlatL2(embeddings.shape[1])
        index_fragments.add(embeddings)

        all_fragments[title] = fragments
        all_indices[title] = index_fragments

    titles = list(all_fragments.keys())
    n = len(titles)
    if n < 2:
        print("\nНужно минимум 2 объекта для сравнения")
        return
    
    print("\n==================== Сравнение параметров двух объектов ====================")

    avg_sims = {}

    for i, t1 in enumerate(titles):
        for j, t2 in enumerate(titles):
            if i == j:
                continue  # Пропускаем сравнение с собой

            print(f"\n--- Поиск схожих параметров у '{t1}' и '{t2}' ---")
            source_names = all_fragments[t1]
            target_index = all_indices[t2]
            target_names = all_fragments[t2]

            similarity = []

            for frag1 in source_names:
                frag2, score = get_relevant_fragment(frag1, target_index, st_model, target_names)

                if frag2 is None:
                    continue

                similarity.append(l2_to_similarity(score))

                classification = get_classify(score)

                if classification is None:
                    continue

                print(f"  '{frag1}' -> '{frag2}' (расстояние: {score:.3f}), классификация: {classification})")

            avg_sim = sum(similarity) / len(similarity) if similarity else 0.0

            avg_sims[(t1, t2)] = avg_sim

            print(f"\nСредняя близость параметров (эмбеддингов) для [{t1}] -> [{t2}]: {avg_sim:.3f}")

    print("\n==================== Сравнение параметров ====================")
    for i in range(n):
        for j in range(i + 1, n):
            t1, t2 = titles[i], titles[j]
            avg_res = (avg_sims.get((t1, t2), 0.0) + avg_sims.get((t2, t1), 0.0)) / 2 *100

            print(f"\n[{t1}]  <->  [{t2}]")
            print(f"Средняя схожесть: {avg_res:.2f}%")

if __name__ == "__main__":
    main()