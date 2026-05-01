import numpy as np
import torch
import torch.nn as nn
from collections import Counter
from sklearn.model_selection import train_test_split
import random

base_patterns = {
    "what_to_do": [
        "що робити", "як діяти", "куди йти", "алгоритм дій",
        "мої дії при тривозі", "як поводитись", "порадьте що робити",
        "що мені робити", "як бути", "що робити зараз"
    ],
    "where_shelter": [
        "де укриття", "найближче укриття", "де сховатись",
        "куди бігти", "де знаходиться укриття", "де бомбосховище",
        "де підвал", "де можна сховатися", "найближчий бункер"
    ],
    "when_end": [
        "коли закінчиться", "скільки ще триватиме", "довго ще",
        "коли відбій", "скільки часу", "коли стихне",
        "скільки триватиме", "коли закінчиться тривога"
    ],
    "is_cancelled": [
        "скасували", "відбій", "тривога закінчилась", "вже безпечно",
        "чи закінчилась тривога", "можна виходити", "сирена закінчилась"
    ],
    "what_to_take": [
        "що взяти", "що брати з собою", "тривожна валіза",
        "список речей", "що покласти в сумку", "що потрібно",
        "що мати при собі", "тривожний рюкзак"
    ],
    "children_pets": [
        "дитина", "з дитиною", "що робити з дитиною",
        "тварини", "як заспокоїти дитину", "домашні улюбленці",
        "що робити з собакою", "немовля"
    ],
    "greeting": [
        "привіт", "добрий день", "вітаю", "доброго ранку",
        "добрий вечір", "здрастуйте", "доброго дня"
    ],
    "fallback": [
        "як справи", "хто ти", "що вмієш", "допоможи",
        "як тебе звати", "розкажи щось"
    ]
}

synonyms = {
    "робити": ["робити", "діяти", "вчинити"],
    "тривога": ["тривога", "сирена", "небезпека"],
    "укриття": ["укриття", "бомбосховище", "підвал", "сховище"],
    "йти": ["йти", "направлятися", "бігти"],
    "закінчиться": ["закінчиться", "скінчиться", "припиниться"],
    "взяти": ["взяти", "покласти", "зібрати"],
    "дитина": ["дитина", "малюк", "немовля"],
}

def generate_variations(pattern, num=12):
    variations = set([pattern])

    for _ in range(num * 3):
        var = pattern
        for word, syns in synonyms.items():
            if word in var and random.random() < 0.3:
                var = var.replace(word, random.choice(syns))
        if random.random() < 0.3:
            prefixes = ["підкажіть ", "скажіть ", "порадьте "]
            var = random.choice(prefixes) + var
        if random.random() < 0.3:
            suffixes = [" зараз", " під час тривоги", " негайно"]
            var = var + random.choice(suffixes)

        variations.add(var)

    return list(variations)[:num]

patterns_list = []
tags_list = []

for intent, patterns in base_patterns.items():
    intent_patterns = []
    for pattern in patterns:
        variations = generate_variations(pattern, num=15)
        intent_patterns.extend(variations)

    intent_patterns = list(set(intent_patterns))
    if intent != "fallback":
        intent_patterns = intent_patterns[:60]
    else:
        intent_patterns = intent_patterns[:30]

    for pattern in intent_patterns:
        patterns_list.append(pattern)
        tags_list.append(intent)

combined = list(zip(patterns_list, tags_list))
random.shuffle(combined)
patterns_list, tags_list = zip(*combined)
patterns_list = list(patterns_list)
tags_list = list(tags_list)

print(f"\nВсього: {len(patterns_list)} прикладів")

responses_dict = {
    "what_to_do": "Пройдіть до найближчого укриття. Вимкніть світло, газ та воду. Візьміть документи, ліки та тривожну валізу.",
    "where_shelter": "Найближче укриття знаходиться в підвалі будинку. Зайдіть у найближчу будівлю та спустіться в підвал.",
    "when_end": "Тривалість повітряної тривоги неможливо передбачити. Слідкуйте за офіційними каналами та дочекайтеся сигналу 'Відбій'.",
    "is_cancelled": "Тривога триває. Дочекайтеся трьох коротких сигналів 'Відбій тривоги'. Не залишайте укриття.",
    "what_to_take": "Візьміть: документи, ліки, воду, їжу, power bank, ліхтарик, теплі речі, зарядний пристрій, гроші.",
    "children_pets": "Заспокойте дитину, візьміть за руку. Для тварини візьміть повідець, переноску та їжу.",
    "greeting": "Вітаю! Я бот-помічник при повітряній тривозі. Запитайте мене, що робити, де укриття або що взяти з собою.",
    "fallback": "Вибачте, я не зрозумів. Запитайте: що робити, де укриття, що взяти з собою, або коли закінчиться тривога."
}

unique_tags = list(responses_dict.keys())
tag_to_idx = {tag: i for i, tag in enumerate(unique_tags)}
idx_to_tag = {i: tag for tag, i in tag_to_idx.items()}

def tokenize(text):
    return text.lower().split()


all_words = []
for p in patterns_list:
    all_words.extend(tokenize(p))

word_counts = Counter(all_words)
vocab = {word: i + 1 for i, (word, _) in enumerate(word_counts.most_common(200))}
vocab['<PAD>'] = 0
vocab['<UNK>'] = len(vocab)

print(f"\nРозмір словника: {len(vocab)}")

MAX_SEQ_LEN = 10


def text_to_sequence(text, max_len=MAX_SEQ_LEN):
    words = tokenize(text)[:max_len]
    seq = [vocab.get(w, vocab['<UNK>']) for w in words]
    if len(seq) < max_len:
        seq = seq + [0] * (max_len - len(seq))
    return np.array(seq)


X = np.array([text_to_sequence(p) for p in patterns_list])
y = np.array([tag_to_idx[t] for t in tags_list])

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Тренувальних: {len(X_train)}")
print(f"Валідаційних: {len(X_val)}")

class IntentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_classes, n_layers=2):
        super(IntentLSTM, self).__init__()
        self.encoder = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, n_layers, batch_first=True, dropout=0.3)
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.encoder(x)
        out, (hidden, cell) = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        out = self.fc(out)
        return out


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = IntentLSTM(
    vocab_size=len(vocab),
    embedding_dim=64,
    hidden_dim=128,
    num_classes=len(unique_tags),
    n_layers=2
).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

BATCH_SIZE = 16


def get_batch(X, y, batch_size):
    indices = np.random.choice(len(X), batch_size, replace=False)
    return torch.LongTensor(X[indices]).to(device), torch.LongTensor(y[indices]).to(device)

n_epochs = 50
best_val_acc = 0

for epoch in range(n_epochs):
    model.train()
    total_loss = 0

    for _ in range(max(1, len(X_train) // BATCH_SIZE)):
        X_batch, y_batch = get_batch(X_train, y_train, BATCH_SIZE)
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if epoch == 0 or epoch == n_epochs - 1 or epoch % 10 == 0:
        model.eval()
        with torch.no_grad():
            X_val_tensor = torch.LongTensor(X_val).to(device)
            y_val_tensor = torch.LongTensor(y_val).to(device)
            val_outputs = model(X_val_tensor)
            val_loss = criterion(val_outputs, y_val_tensor)
            val_acc = (val_outputs.argmax(1) == y_val_tensor).float().mean()

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'vocab': vocab,
                    'tag_to_idx': tag_to_idx,
                    'idx_to_tag': idx_to_tag,
                    'max_seq_len': MAX_SEQ_LEN,
                    'responses_dict': responses_dict,
                }, 'crisis_bot_model.pth')

            print(f"Epoch {epoch+1:3d} | Loss: {total_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Best: {best_val_acc:.4f}")