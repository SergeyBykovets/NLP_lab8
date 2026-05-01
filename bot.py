import os
import warnings
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
import speech_recognition as sr
import torch
import torch.nn as nn
from gtts import gTTS
import pygame
from openai import OpenAI
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings("ignore")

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


def load_lstm_model(model_path='crisis_bot_model.pth'):
    if not os.path.exists(model_path):
        print(f"Попередження: Файл {model_path} не знайдено")
        return None, None, None, None, None, None

    checkpoint = torch.load(model_path, map_location=device)
    vocab = checkpoint['vocab']
    tag_to_idx = checkpoint['tag_to_idx']
    idx_to_tag = checkpoint['idx_to_tag']
    max_seq_len = checkpoint['max_seq_len']
    responses_dict = checkpoint['responses_dict']

    model = IntentLSTM(
        vocab_size=len(vocab),
        embedding_dim=64,
        hidden_dim=128,
        num_classes=len(idx_to_tag),
        n_layers=2
    ).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    return model, vocab, idx_to_tag, max_seq_len, responses_dict, device


def tokenize(text):
    return text.lower().split()


def predict_intent(text, model, vocab, idx_to_tag, max_seq_len, device):
    if model is None:
        return None
    words = tokenize(text)[:max_seq_len]
    seq = [vocab.get(w, vocab.get('<UNK>', 0)) for w in words]
    seq = seq + [0] * (max_seq_len - len(seq))
    input_tensor = torch.LongTensor([seq]).to(device)
    with torch.no_grad():
        output = model(input_tensor)
        pred_idx = output.argmax(1).item()
    return idx_to_tag[pred_idx]


def get_lstm_response(intent, responses_dict):
    if responses_dict is None:
        return None
    return responses_dict.get(intent, responses_dict.get("fallback", None))

def build_llm_prompt(user_text, intent):
    prompt_templates = {
        "what_to_do": f"КОРИСТУВАЧ ПИТАЄ: Як діяти під час повітряної тривоги? Його конкретне питання: \"{user_text}\"\nВІДПОВІДЬ: Напиши чітку покрокову інструкцію дій при повітряній тривозі українською мовою (до 20 слів).",

        "where_shelter": f"КОРИСТУВАЧ ПИТАЄ: Де знайти безпечне укриття під час повітряної тривоги? Питання: \"{user_text}\"\nВІДПОВІДЬ: Порадь, як знайти найближче укриття, українською мовою (до 20 слів).",

        "when_end": f"КОРИСТУВАЧ ПИТАЄ: Коли закінчиться повітряна тривога? Питання: \"{user_text}\"\nВІДПОВІДЬ: Поясни, що неможливо точно знати тривалість тривоги, але треба чекати сигналу відбій, українською (до 20 слів).",

        "is_cancelled": f"КОРИСТУВАЧ ПИТАЄ: Чи скасували повітряну тривогу? \"{user_text}\"\nВІДПОВІДЬ: Порадь перевіряти офіційні канали та чекати трьох коротких сигналів відбій, українською (до 20 слів).",

        "what_to_take": f"КОРИСТУВАЧ ПИТАЄ: Що взяти з собою при повітряній тривозі? \"{user_text}\"\nВІДПОВІДЬ: Назви список найважливіших речей (документи, ліки, воду, ліхтарик, power bank) українською (до 20 слів).",

        "children_pets": f"КОРИСТУВАЧ ПИТАЄ: Як діяти з дитиною або твариною? \"{user_text}\"\nВІДПОВІДЬ: Порадь, як заспокоїти дитину або взяти тварину в укриття, українською (до 20 слів).",

        "greeting": f"КОРИСТУВАЧ ВІТАЄТЬСЯ: \"{user_text}\"\nВІДПОВІДЬ: Привітайся та коротко представся як бот-помічник при повітряній тривозі, запропонуй допомогу (до 20 слів).",

        "fallback": f"КОРИСТУВАЧ ЗАПИТАВ: \"{user_text}\"\nВІДПОВІДЬ: Ввічливо скажи, що не зрозумів питання, і запропонуй запитати про: дії при тривозі, укриття, що взяти з собою, українською (до 20 слів)."
    }

    system_prompt = "Ти бот допомоги при повітряній тривозі. Відповідай українською мовою ОДНИМ коротким реченням. Не використовуй списки, маркери, емодзі або зайві пояснення."

    # Якщо інтент не визначений або немає шаблону - використовуємо fallback
    template = prompt_templates.get(intent, prompt_templates["fallback"])

    return system_prompt, template


def create_client():
    return OpenAI(
        base_url="https://router.huggingface.co/v1",
        api_key=,
    )

def safe_request_with_system(model, system_prompt, user_prompt, retries=2):
    client = create_client()

    for attempt in range(retries + 1):
        try:
            completion = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=50,
                temperature=0.7
            )

            response = completion.choices[0].message.content
            if response and len(response.strip()) > 5:
                return response.strip()

        except Exception as e:
            print(f"{model} (спроба {attempt + 1}): {e}")

        time.sleep(1)

    return None


def query_gemma(user_question, intent=None):
    system_prompt, user_prompt = build_llm_prompt(user_question, intent)
    return safe_request_with_system("google/gemma-4-31B-it:novita", system_prompt, user_prompt)


def query_qwen(user_question, intent=None):
    system_prompt, user_prompt = build_llm_prompt(user_question, intent)
    return safe_request_with_system("Qwen/Qwen2.5-72B-Instruct", system_prompt, user_prompt)


def query_llama(user_question, intent=None):
    system_prompt, user_prompt = build_llm_prompt(user_question, intent)
    return safe_request_with_system("meta-llama/Meta-Llama-3-8B-Instruct", system_prompt, user_prompt)

class ResponseAggregator:
    @staticmethod
    def aggregate(responses, lstm_fallback=None):
        valid = []

        for r in responses:
            if r and len(r) > 5:
                score = 0
                if len(r.split()) <= 25:
                    score += 1
                if not any(marker in r for marker in ['1.', '-', '*', '•']):
                    score += 1
                if 10 <= len(r.split()) <= 20:
                    score += 1
                if any(letter in r for letter in 'єіїґ'):
                    score += 1

                valid.append((score, r))

        if not valid:
            return lstm_fallback if lstm_fallback else "Не вдалося отримати відповідь."

        valid.sort(reverse=True)
        return valid[0][1]

pygame.mixer.init()

def speak(text):
    print(f"\nБот: {text}")
    filename = f"speech_{uuid.uuid4().hex[:8]}.mp3"
    try:
        tts = gTTS(text=text, lang='uk', slow=False)
        tts.save(filename)
        time.sleep(0.1)
        if os.path.exists(filename):
            pygame.mixer.music.load(filename)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy():
                time.sleep(0.1)
            pygame.mixer.music.unload()
            time.sleep(0.2)
            os.remove(filename)
    except Exception as e:
        print(f"Помилка озвучування: {e}")

def listen():
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("\nСлухаю...")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)
        try:
            audio = recognizer.listen(source, timeout=8, phrase_time_limit=8)
            print("Розпізнаю...")
            text = recognizer.recognize_google(audio, language="uk-UA")
            print(f"Ви: {text}")
            return text
        except sr.WaitTimeoutError:
            print("Час вичерпано")
            return None
        except sr.UnknownValueError:
            print("Не розпізнав")
            return None
        except sr.RequestError as e:
            print(f"Помилка сервісу: {e}")
            return None

def cleanup_old_audio():
    for f in os.listdir('.'):
        if f.startswith('speech_') and f.endswith('.mp3'):
            try:
                os.remove(f)
            except:
                pass

class CrisisBot:
    def __init__(self):

        self.lstm_model, self.vocab, self.idx_to_tag, self.max_seq_len, self.responses_dict, self.device = load_lstm_model()

        self.model_queries = [
            ("Gemma", query_gemma),
            ("Qwen", query_qwen),
            ("Llama", query_llama)
        ]

        self.aggregator = ResponseAggregator()
        cleanup_old_audio()

    def run(self):
        speak("Вітаю! Я бот-помічник при повітряній тривозі")
        speak("Скажіть ваше запитання:")

        while True:
            user_text = listen()
            if user_text is None:
                continue

            exit_words = ["до побачення", "вихід", "бувай", "завершити", "стоп", "на все добре", "пока"]
            if any(word in user_text.lower() for word in exit_words):
                speak("До побачення! Будьте в безпеці та бережіть себе!")
                break

            intent = None
            if self.lstm_model:
                intent = predict_intent(user_text, self.lstm_model, self.vocab,
                                        self.idx_to_tag, self.max_seq_len, self.device)

            if intent:
                _, prompt_preview = build_llm_prompt(user_text, intent)

            responses = []

            with ThreadPoolExecutor(max_workers=3) as executor:
                future_to_model = {
                    executor.submit(query_func, user_text, intent): name
                    for name, query_func in self.model_queries
                }

                for future in as_completed(future_to_model):
                    model_name = future_to_model[future]
                    try:
                        resp = future.result(timeout=45)
                        if resp:
                            responses.append(resp)
                        else:
                            pass
                    except Exception as e:
                        print(f"Помилка - {e}")

            fallback = get_lstm_response(intent, self.responses_dict) if intent else None

            final_response = self.aggregator.aggregate(responses, fallback)

            speak(final_response)
            time.sleep(0.5)

if __name__ == "__main__":
    try:
        bot = CrisisBot()
        bot.run()
    except KeyboardInterrupt:
        print("\n\nРоботу перервано користувачем.")
    except Exception as e:
        print(f"\nКритична помилка: {e}")
        import traceback

        traceback.print_exc()