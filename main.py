import re
import time
import random
import os
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import seaborn as sns
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.util import ngrams
import networkx as nx
import warnings
warnings.filterwarnings('ignore')


RESULTS_FOLDER = "results"
if not os.path.exists(RESULTS_FOLDER):
    os.makedirs(RESULTS_FOLDER)

nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
stop_words_uk = set(stopwords.words('ukrainian')) if 'ukrainian' in stopwords.fileids() else set()
stop_words_en = set(stopwords.words('english'))
stop_words = stop_words_uk.union(stop_words_en)

POSITIVE_WORDS = {
    'супер', 'круто', 'добре', 'відмінно', 'задоволений', 'гарний', 'класний',
    'чудовий', 'рекомендую', 'якісний', 'потужний', 'швидкий', 'зручний',
    'легкий', 'компактний', 'надійний', 'топ', 'ідеальний', 'прекрасний',
    'вдячний', 'сподобався', 'рекомендуємо', 'задоволена', 'найкращий',
    'відмінна', 'чудова', 'хороший', 'хороша', 'працює', 'добре працює'
}

NEGATIVE_WORDS = {
    'погано', 'жаль', 'не працює', 'недостатньо', 'слабкий', 'не рекоменду',
    'проблема', 'не задоволений', 'розчарований', 'брак', 'дефект', 'шлюб',
    'глючить', 'ламається', 'неякісний', 'жах', 'жахливо', 'поганий',
    'несправний', 'не вартий', 'обман', 'повернув', 'повернення', 'не підходить',
    'не відповідає', 'не працював', 'не працювала'
}


def label_by_text(text):
    text_lower = text.lower()

    pos_score = sum(1 for word in POSITIVE_WORDS if word in text_lower)
    neg_score = sum(1 for word in NEGATIVE_WORDS if word in text_lower)

    if pos_score > neg_score:
        return 'positive'
    elif neg_score > pos_score:
        return 'negative'
    else:
        if any(w in text_lower for w in ['рекомендую', 'раджу', 'найкращий']):
            return 'positive'
        elif any(w in text_lower for w in ['не раджу', 'не рекомендую', 'жаль']):
            return 'negative'
        return 'neutral'

def get_reviews_from_rozetka(driver, url):
    driver.get(url)

    time.sleep(random.uniform(3, 5))

    reviews_data = []

    try:
        last_height = driver.execute_script("return document.body.scrollHeight")
        scroll_count = 0
        max_scrolls = 10

        while scroll_count < max_scrolls:
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
            time.sleep(random.uniform(1.5, 2.5))
            new_height = driver.execute_script("return document.body.scrollHeight")
            if new_height == last_height:
                break
            last_height = new_height
            scroll_count += 1

        review_elements = driver.find_elements(By.CSS_SELECTOR,
                                               "[class*='comment__body-wrapper'], [class*='review__text']")
        print(f"  Знайдено {len(review_elements)} відгуків")

        for elem in review_elements:
            review_text = elem.text.strip()
            if not review_text or len(review_text) < 10:
                continue

            review_text = re.sub(r'\nПереваги:.*$', '', review_text, flags=re.DOTALL)
            review_text = re.sub(r'\nНедоліки:.*$', '', review_text, flags=re.DOTALL)

            label = label_by_text(review_text)

            reviews_data.append({
                'text': review_text,
                'label': label
            })

    except Exception as e:
        print(f"  Помилка: {e}")

    return reviews_data

products = [
    {'id': '1', 'name': 'Акумуляторний шуруповерт 12V',
     'url': 'https://rozetka.com.ua/ua/shurupovert-akkumulyatorniy-so-smennymi-nasadkami-i-naborom-bit-i-sverl-s-zapasnym-akkumulyatorom-12v-v-keyse/g73636183/comments/'},
    {'id': '2', 'name': 'Мікрохвильова піч Sharp MS01EB Black',
     'url': 'https://bt.rozetka.com.ua/ua/mikrovolnovaya-pech-sharp-yc-ms01e-s/g52380534/comments/'},
    {'id': '3', 'name': 'Ігрова консоль Sony PlayStation 5',
     'url': 'https://rozetka.com.ua/ua/sony-playstation-5-slim-digital-edition-2-gejmpadi-dualsense/p447352004/comments/'},
    {'id': '4', 'name': 'Секатор площинний Fiskars SingleStep P26',
     'url': 'https://rozetka.com.ua/ua/fiskars_111260/p165660/comments/'},
    {'id': '5', 'name': 'Зарядна станція Ecoflow Delta 3',
     'url': 'https://rozetka.com.ua/ua/ecoflow-efdelta1500-eu/p551741049/comments/'},
]

options = uc.ChromeOptions()
options.add_argument('--disable-blink-features=AutomationControlled')
options.add_argument(
    '--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36')

driver = uc.Chrome(options=options)
all_reviews = []

try:
    for i, product in enumerate(products):
        print(f"\n[{i + 1}/{len(products)}] Збір даних для товару: {product['name']}")

        reviews = get_reviews_from_rozetka(driver, product['url'])

        for rev in reviews:
            rev['product_id'] = product['id']
            rev['product_name'] = product['name']

        all_reviews.extend(reviews)
        print(f"  Зібрано {len(reviews)} відгуків")

        if i < len(products) - 1:
            wait_time = random.uniform(8, 15)
            print(f"  Пауза {wait_time:.0f} секунд...")
            time.sleep(wait_time)

finally:
    driver.quit()

df_reviews = pd.DataFrame(all_reviews)
print(f"\nВсього зібрано {len(df_reviews)} відгуків")
df_reviews.to_csv(os.path.join(RESULTS_FOLDER, 'scraped_reviews.csv'), index=False, encoding='utf-8-sig')
print("\nРозподіл міток після розмітки:")
print(df_reviews['label'].value_counts())


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^а-щьюяґєіїa-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [t for t in tokens if t not in stop_words and len(t) > 2]
    return ' '.join(tokens)


df_reviews['clean_text'] = df_reviews['text'].apply(preprocess_text)

df_reviews = df_reviews[df_reviews['label'].isin(['positive', 'negative'])]
print(f"\nПісля видалення нейтральних: {len(df_reviews)} записів")
print("Розподіл міток:")
print(df_reviews['label'].value_counts())

df_reviews = df_reviews[df_reviews['clean_text'].str.len() > 0]
print(f"Після видалення порожніх текстів: {len(df_reviews)} записів")

X = df_reviews['clean_text']
y = df_reviews['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nРозмір навчальної вибірки: {len(X_train)}")
print(f"Розмір тестової вибірки: {len(X_test)}")

vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=2)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

clf = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
clf.fit(X_train_tfidf, y_train)

y_pred = clf.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred, average='weighted')

print(f"\nТочність класифікації: {accuracy:.4f}")
print(f"F1-score: {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

if len(set(y_test)) > 1:
    cm = confusion_matrix(y_test, y_pred, labels=['positive', 'negative'])
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['positive', 'negative'],
                yticklabels=['positive', 'negative'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, 'confusion_matrix.png'))
    plt.close()

pos_texts = df_reviews[df_reviews['label'] == 'positive']['clean_text'].tolist()
neg_texts = df_reviews[df_reviews['label'] == 'negative']['clean_text'].tolist()

def word_lengths(texts):
    if not texts:
        return []
    words = ' '.join(texts).split()
    return [len(w) for w in words]

pos_lengths = word_lengths(pos_texts)
neg_lengths = word_lengths(neg_texts)

plt.figure(figsize=(12, 5))
if pos_lengths:
    plt.subplot(1, 2, 1)
    plt.hist(pos_lengths, bins=range(1, 20), alpha=0.7, color='green', edgecolor='black')
    plt.title('Позитивні відгуки')
    plt.xlabel('Довжина слова')
    plt.ylabel('Частота')
if neg_lengths:
    plt.subplot(1, 2, 2)
    plt.hist(neg_lengths, bins=range(1, 20), alpha=0.7, color='red', edgecolor='black')
    plt.title('Негативні відгуки')
    plt.xlabel('Довжина слова')
    plt.ylabel('Частота')
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_FOLDER, 'word_length_distribution.png'))
plt.close()

def get_top_bigrams(texts, n=10):
    if not texts:
        return []
    all_text = ' '.join(texts)
    tokens = word_tokenize(all_text.lower())
    tokens = [t for t in tokens if t.isalpha() and t not in stop_words and len(t) > 2]
    if len(tokens) < 2:
        return []
    bigrams = list(ngrams(tokens, 2))
    bigram_freq = Counter(bigrams)
    return bigram_freq.most_common(n)

pos_bigrams = get_top_bigrams(pos_texts)
neg_bigrams = get_top_bigrams(neg_texts)

def plot_bigram_network(bigrams, title, filename):
    if not bigrams:
        return
    G = nx.Graph()
    for (w1, w2), cnt in bigrams[:15]:
        G.add_edge(w1, w2, weight=cnt)
    plt.figure(figsize=(12, 8))
    pos = nx.spring_layout(G, seed=42, k=2)
    nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=2000,
            font_size=10, font_weight='bold', edge_color='gray',
            width=[G[u][v]['weight'] / 20 for u, v in G.edges()])
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_FOLDER, filename))
    plt.close()

if pos_bigrams:
    plot_bigram_network(pos_bigrams, 'Граф біграм (позитивні відгуки)', 'bigram_network_positive.png')
if neg_bigrams:
    plot_bigram_network(neg_bigrams, 'Граф біграм (негативні відгуки)', 'bigram_network_negative.png')
