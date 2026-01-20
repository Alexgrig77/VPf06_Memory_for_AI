import asyncio
import os
import logging
from collections import defaultdict, deque
from typing import Deque, Dict, List, TypedDict

from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message
from aiogram.filters import CommandStart
from aiogram.enums.parse_mode import ParseMode
from aiogram.client.default import DefaultBotProperties
from dotenv import load_dotenv

# OpenAI официальная SDK (Chat Completions)
from openai import OpenAI


# -----------------------------
# Константы и настройки
# -----------------------------
MAX_HISTORY_MESSAGES = 10  # хранить последние N сообщений (и пользователя, и бота)


class ChatMessage(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


# Память в оперативке: user_id -> кольцевая очередь последних сообщений
memory: Dict[int, Deque[ChatMessage]] = defaultdict(lambda: deque(maxlen=MAX_HISTORY_MESSAGES))


# Маршрутизатор aiogram 3.x
router = Router()


def require_env(var_name: str) -> str:
    """Проверяет наличие переменной окружения и возвращает её значение."""
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(f"Требуется переменная окружения {var_name}")
    return value


def build_messages_for_openai(user_id: int, user_text: str) -> List[ChatMessage]:
    """Формируем массив сообщений для Chat Completions.

    Включаем короткую память (историю) и текущее сообщение пользователя.
    Системный промпт задаёт стиль ответов бота.
    """
    history = list(memory[user_id])  # уже обрезанная до MAX_HISTORY_MESSAGES

    # Логируем историю для отладки
    logging.info(f"User {user_id}: история содержит {len(history)} сообщений")
    if history:
        # Логируем только вопросы пользователя для отладки
        user_messages = [msg["content"] for msg in history if msg["role"] == "user"]
        logging.info(f"Вопросы пользователя в истории: {user_messages}")
        logging.debug(f"Полная история: {history}")

    system_prompt: ChatMessage = {
        "role": "system",
        "content": (
            "Ты — дружелюбный и лаконичный помощник. У тебя есть полная память последних 10 сообщений диалога. "
            "ВСЯ история диалога передаётся тебе в каждом запросе. Ты ВИДИШЬ все предыдущие сообщения пользователя и свои ответы. "
            "Если пользователь просит перечислить вопросы, которые он задавал, или вспомнить предыдущие сообщения, "
            "ты ОБЯЗАН использовать историю диалога и перечислить все соответствующие сообщения из памяти. "
            "Не говори, что не можешь вспомнить - у тебя есть полный доступ к истории."
        ),
    }

    messages = [system_prompt, *history, {"role": "user", "content": user_text}]
    logging.info(f"Отправляем в OpenAI {len(messages)} сообщений (система + {len(history)} из истории + текущее)")
    return messages


async def generate_reply(client: OpenAI, model: str, messages: List[ChatMessage]) -> str:
    """Запрашиваем ответ у OpenAI Chat Completions."""
    logging.info(f"Отправляем запрос в OpenAI, модель: {model}")
    completion = await asyncio.to_thread(
        client.chat.completions.create,
        model=model,
        messages=messages,
        temperature=0.7,
        max_tokens=500,
    )
    reply_content = completion.choices[0].message.content or ""
    logging.info(f"Получен ответ от OpenAI (длина: {len(reply_content)}): {reply_content[:200]}")
    if not reply_content:
        logging.warning("⚠️ Получен ПУСТОЙ ответ от OpenAI!")
    return reply_content


@router.message(CommandStart())
async def on_start(message: Message) -> None:
    """Обработчик /start."""
    user_id = message.from_user.id if message.from_user else 0
    
    # Очищаем память при старте нового диалога (опционально)
    # memory[user_id].clear()
    
    reply_text = "Привет! Я бот с короткой памятью. Напиши мне сообщение — я запомню контекст последних 10 реплик."
    await message.answer(reply_text)
    
    # Сохраняем приветствие в память
    memory[user_id].append({"role": "assistant", "content": reply_text})


@router.message(F.text)
async def on_text(message: Message, bot: Bot) -> None:
    """Основной обработчик текстовых сообщений.
    
    Логика работы:
    1. Получаем сообщение пользователя
    2. Формируем запрос к OpenAI с историей + текущее сообщение
    3. Получаем ответ от модели
    4. Отправляем ответ пользователю
    5. Сохраняем в память сообщение пользователя и ответ бота
    """
    user_id = message.from_user.id if message.from_user else 0
    user_text = message.text or ""

    # Читаем необходимые ENV-переменные
    try:
        openai_api_key = require_env("OPENAI_API_KEY")
    except RuntimeError as e:
        await message.answer(str(e))
        return

    # Инициализируем OpenAI клиент
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        client = OpenAI(api_key=openai_api_key, base_url=base_url)
    else:
        client = OpenAI(api_key=openai_api_key)

    # Выбираем модель (можно переопределить через ENV MODEL)
    model = os.getenv("MODEL", "gpt-3.5-turbo")  # допускается gpt-4 или gpt-3.5

    # Строим вход для Chat Completions: короткая память + текущее сообщение
    # (текущее сообщение ещё не добавлено в память, чтобы избежать дублирования)
    messages_payload = build_messages_for_openai(user_id, user_text)

    try:
        reply_text = await generate_reply(client, model, messages_payload)
    except Exception as e:  # на случай сетевых/квотных ошибок
        logging.exception("OpenAI error")
        await message.answer("Не удалось получить ответ от модели. Попробуйте ещё раз позже.")
        return

    # Проверяем ответ перед отправкой
    if not reply_text or reply_text.strip() == "":
        logging.error(f"⚠️ Пустой ответ от OpenAI для вопроса: '{user_text}'")
        reply_text = "Извините, не удалось сформировать ответ. Попробуйте переформулировать вопрос."
    elif reply_text.strip() == user_text.strip():
        logging.warning(f"⚠️ Ответ совпадает с вопросом! Вопрос: '{user_text}', Ответ: '{reply_text}'")
        reply_text = "Извините, произошла ошибка при обработке запроса. Попробуйте ещё раз."

    # Отправляем ответ пользователю
    logging.info(f"Отправляем пользователю ответ: {reply_text[:100]}...")
    await message.answer(reply_text)

    # Добавляем в память сообщение пользователя и ответ ассистента
    memory[user_id].append({"role": "user", "content": user_text})
    memory[user_id].append({"role": "assistant", "content": reply_text})


async def main() -> None:
    """Главная функция запуска бота."""
    # Загружаем переменные окружения из файла .env
    load_dotenv()
    
    # Логирование (DEBUG для детальной отладки памяти)
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Можно включить DEBUG для детального логирования:
    # logging.getLogger().setLevel(logging.DEBUG)

    # Читаем токен бота из ENV
    bot_token = require_env("BOT_TOKEN")

    # Создаём бота и диспетчер
    bot = Bot(token=bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(router)

    # Стартуем лонг-поллинг
    logging.info("Бот запущен. Ожидаю сообщения...")
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        pass
