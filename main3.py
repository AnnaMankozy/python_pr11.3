import nltk
from nltk.corpus import gutenberg, stopwords
from nltk.probability import FreqDist
import string
import matplotlib.pyplot as plt

nltk.download('gutenberg')
nltk.download('stopwords')

words = gutenberg.words('melville-moby_dick.txt')

print("Загальна кількість слів:", len(words))

fdist = FreqDist(words)
top_ten = fdist.most_common(10)
print("10 найбільш вживаних слів (без фільтрації):", top_ten)

plt.figure(figsize=(10,5))
plt.bar([w[0] for w in top_ten], [w[1] for w in top_ten])
plt.title("10 найбільш вживаних слів у тексті (без фільтрації)")
plt.xlabel('Слова та символи')
plt.ylabel('Частота')
plt.show()

stop_words = set(stopwords.words("english"))
table = str.maketrans('', '', string.punctuation)

words_cleaned = [
    w.translate(table).lower() 
    for w in words 
    if w.lower() not in stop_words and w.translate(table).isalpha()
]

fdist_cleaned = FreqDist(words_cleaned)
top_ten_cleaned = fdist_cleaned.most_common(10)
print("10 найбільш вживаних слів після очищення:", top_ten_cleaned)

plt.figure(figsize=(10,5))
plt.bar([w[0] for w in top_ten_cleaned], [w[1] for w in top_ten_cleaned])
plt.title("10 найбільш вживаних слів після очищення тексту")
plt.xlabel('Слова')
plt.ylabel('Частота')
plt.show()