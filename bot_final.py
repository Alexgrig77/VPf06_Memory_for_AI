import asyncio
import os
import logging
import uuid
from pathlib import Path
from typing import Deque, Dict, List, Optional, TypedDict
from collections import defaultdict, deque

from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message, Document
from aiogram.filters import CommandStart
from aiogram.enums.parse_mode import ParseMode
from aiogram.client.default import DefaultBotProperties
from dotenv import load_dotenv

from openai import OpenAI
import chromadb
import aiohttp


# Опциональные зависимости для парсинга документов
try:
    from pypdf import PdfReader  # type: ignore
except Exception:
    PdfReader = None  # будет обработано в runtime

try:
    import docx  # python-docx
except Exception:
    docx = None  # будет обработано в runtime


# -----------------------------
# Константы и настройки
# -----------------------------
PERSIST_DIR = "./memory"  # папка для ChromaDB (долгая память)
UPLOADS_DIR = "./uploads"  # папка для загруженных файлов
CHUNK_SIZE = 500  # размер чанка в символах
CHUNK_OVERLAP = 50  # перекрытие между чанками
SHORT_MEMORY_SIZE = 10  # количество последних сообщений на пользователя (короткая память)


class ChatMessage(TypedDict):
    role: str  # "system" | "user" | "assistant"
    content: str


# Короткая память в оперативке: user_id -> кольцевая очередь последних сообщений
short_memory: Dict[int, Deque[ChatMessage]] = defaultdict(lambda: deque(maxlen=SHORT_MEMORY_SIZE))


# Маршрутизатор aiogram 3.x
router = Router()


def require_env(var_name: str) -> str:
    """Проверяет наличие переменной окружения и возвращает её значение."""
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(f"Требуется переменная окружения {var_name}")
    return value


def ensure_dirs() -> None:
    """Создаёт необходимые директории для хранения файлов и БД."""
    Path(PERSIST_DIR).mkdir(parents=True, exist_ok=True)
    Path(UPLOADS_DIR).mkdir(parents=True, exist_ok=True)


# -----------------------------
# Вспомогательные функции: чанкинг и загрузка документов
# -----------------------------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Разбиваем текст на пересекающиеся чанки ~chunk_size символов.
    
    Args:
        text: Исходный текст для разбиения
        chunk_size: Размер чанка в символах
        overlap: Перекрытие между чанками в символах
    
    Returns:
        Список текстовых чанков
    """
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    text_len = len(text)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == text_len:
            break
        start = max(0, end - overlap)
    return chunks


def load_document(file_path: str) -> List[str]:
    """Загружает документ (PDF/TXT/DOCX), извлекает текст и возвращает чанки.
    
    Args:
        file_path: Путь к файлу документа
    
    Returns:
        Список текстовых чанков из документа
    
    Raises:
        RuntimeError: Если формат файла не поддерживается или отсутствуют библиотеки
    """
    path = Path(file_path)
    suffix = path.suffix.lower()
    text = ""

    if suffix == ".txt":
        text = path.read_text(encoding="utf-8", errors="ignore")
    elif suffix == ".pdf":
        if PdfReader is None:
            raise RuntimeError("Для PDF требуется пакет pypdf. Установите: pip install pypdf")
        reader = PdfReader(str(path))
        pages_text = []
        for page in reader.pages:
            try:
                pages_text.append(page.extract_text() or "")
            except Exception:
                pages_text.append("")
        text = "\n".join(pages_text)
    elif suffix in (".docx", ".doc"):
        if docx is None:
            raise RuntimeError("Для DOCX требуется пакет python-docx. Установите: pip install python-docx")
        document = docx.Document(str(path))
        text = "\n".join(p.text for p in document.paragraphs)
    else:
        raise RuntimeError("Поддерживаются только PDF, TXT, DOCX")

    logging.info(f"Извлечено {len(text)} символов из документа {path.name}")
    return chunk_text(text, CHUNK_SIZE, CHUNK_OVERLAP)


# -----------------------------
# ChromaDB + OpenAI Embeddings (долгая память)
# -----------------------------
def get_chroma_collection() -> "chromadb.api.models.Collection.Collection":
    """Возвращает/создаёт Chroma коллекцию с персистентным хранилищем.
    
    Returns:
        ChromaDB коллекция для хранения эмбеддингов
    """
    client = chromadb.PersistentClient(path=PERSIST_DIR)
    collection = client.get_or_create_collection(
        name="long_memory", 
        metadata={"hnsw:space": "cosine"}
    )
    return collection


def embed_texts(client: OpenAI, texts: List[str]) -> List[List[float]]:
    """Получаем эмбеддинги для списка текстов с помощью OpenAI Embeddings API.
    
    Args:
        client: OpenAI клиент
        texts: Список текстов для эмбеддинга
    
    Returns:
        Список векторов эмбеддингов (каждый вектор - список float)
    """
    if not texts:
        return []
    embed_model = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    logging.info(f"Создаём эмбеддинги для {len(texts)} текстов, модель: {embed_model}")
    resp = client.embeddings.create(model=embed_model, input=texts)
    # Порядок соответствует входу
    return [d.embedding for d in resp.data]


def embed_chunks(client: OpenAI, user_id: int, doc_id: str, chunks: List[str]) -> int:
    """Вычисляет эмбеддинги чанков и сохраняет их в Chroma с метаданными.
    
    Args:
        client: OpenAI клиент
        user_id: ID пользователя Telegram
        doc_id: Уникальный ID документа
        chunks: Список текстовых чанков
    
    Returns:
        Количество сохранённых чанков
    """
    if not chunks:
        return 0
    collection = get_chroma_collection()
    embeddings = embed_texts(client, chunks)

    ids = [f"{user_id}:{doc_id}:{i}:{uuid.uuid4().hex}" for i in range(len(chunks))]
    metadatas = [
        {"user_id": str(user_id), "doc_id": doc_id, "chunk_index": i} 
        for i in range(len(chunks))
    ]
    collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)
    logging.info(f"Сохранено {len(chunks)} чанков в ChromaDB для пользователя {user_id}, документ {doc_id}")
    return len(chunks)


def retrieve_context(client: OpenAI, user_id: int, question: str, top_k: int = 5, doc_id: Optional[str] = None) -> List[str]:
    """Находит релевантные фрагменты из Chroma по вопросу пользователя.
    
    Args:
        client: OpenAI клиент
        user_id: ID пользователя Telegram
        question: Вопрос пользователя
        top_k: Количество релевантных фрагментов для возврата
        doc_id: Опциональный ID документа для фильтрации
    
    Returns:
        Список релевантных текстовых фрагментов
    """
    collection = get_chroma_collection()
    q_emb = embed_texts(client, [question])[0]

    where: Dict[str, object] = {"user_id": str(user_id)}
    if doc_id:
        where["doc_id"] = doc_id

    logging.info(f"Поиск релевантных фрагментов для вопроса пользователя {user_id}, top_k={top_k}")
    result = collection.query(query_embeddings=[q_emb], n_results=top_k, where=where)
    docs = result.get("documents") or []
    if not docs:
        return []
    # docs — список списков; берём первую выдачу
    found_chunks = docs[0]
    logging.info(f"Найдено {len(found_chunks)} релевантных фрагментов")
    return found_chunks


# -----------------------------
# Объединённое формирование ответа (RAG + короткая память)
# -----------------------------
async def answer_with_memory(
    client: OpenAI,
    user_id: int,
    user_text: str,
    rag_top_k: int = 5,
) -> str:
    """Формирует ответ, объединяя долгую память (RAG) и короткую память (история диалога).
    
    Логика:
    1. Ищет релевантные фрагменты в векторной БД (долгая память)
    2. Использует историю последних сообщений (короткая память)
    3. Формирует ответ через OpenAI Chat Completions
    
    Args:
        client: OpenAI клиент
        user_id: ID пользователя Telegram
        user_text: Текст сообщения пользователя
        rag_top_k: Количество релевантных фрагментов из векторной БД
    
    Returns:
        Ответ модели
    """
    # Получаем контекст из векторной БД (долгая память)
    context_chunks = []
    try:
        context_chunks = retrieve_context(client, user_id, user_text, top_k=rag_top_k)
    except Exception as e:
        logging.exception("RAG retrieve failed")
        # Продолжаем работу даже если RAG не сработал

    # Системная инструкция: использовать контекст документа, дополнять историей диалога
    system_prompt: ChatMessage = {
        "role": "system",
        "content": (
            "Ты — умный помощник с доступом к документам и истории диалога. "
            "Если есть контекст из документа — отвечай прежде всего на его основе. "
            "Если контекста недостаточно, используй историю диалога и общие знания. "
            "Не выдумывай факты о документе, если в контексте их нет. "
            "Используй историю диалога для понимания контекста беседы."
        ),
    }

    # Формируем текст контекста из документа
    context_text = "\n\n".join(f"Фрагмент {i+1}:\n{c}" for i, c in enumerate(context_chunks)) if context_chunks else ""

    # Короткая история пользователя
    history = list(short_memory[user_id])
    logging.info(f"User {user_id}: история содержит {len(history)} сообщений, найдено {len(context_chunks)} фрагментов из документа")

    # Сообщение пользователя с явным указанием контекста (если найден)
    if context_chunks:
        user_message_content = f"Контекст из документа:\n{context_text}\n\nВопрос: {user_text}"
    else:
        user_message_content = user_text

    messages: List[ChatMessage] = [system_prompt, *history, {"role": "user", "content": user_message_content}]

    chat_model = os.getenv("CHAT_MODEL", os.getenv("MODEL", "gpt-3.5-turbo"))
    logging.info(f"Отправляем запрос в OpenAI, модель: {chat_model}, сообщений: {len(messages)}")

    completion = await asyncio.to_thread(
        client.chat.completions.create,
        model=chat_model,
        messages=messages,
        temperature=0.3,  # Средняя температура для баланса между точностью и креативностью
        max_tokens=700,
    )
    
    reply = completion.choices[0].message.content or ""
    logging.info(f"Получен ответ от OpenAI (длина: {len(reply)}): {reply[:200]}")
    
    if not reply:
        logging.warning("⚠️ Получен ПУСТОЙ ответ от OpenAI!")
    
    return reply


# -----------------------------
# Обработчики бота
# -----------------------------
@router.message(CommandStart())
async def on_start(message: Message) -> None:
    """Обработчик команды /start."""
    user_id = message.from_user.id if message.from_user else 0
    
    # Очищаем память при старте нового диалога (опционально)
    # short_memory[user_id].clear()
    
    reply_text = (
        "Привет! Я бот с короткой и длинной памятью.\n\n"
        "📄 **Долгая память:** Отправьте PDF/TXT/DOCX файл — я сохраню его в векторной базе данных.\n"
        "💬 **Короткая память:** Я помню последние 10 сообщений нашего диалога.\n\n"
        "На вопросы отвечаю, используя контекст из документов и историю беседы."
    )
    await message.answer(reply_text)
    
    # Сохраняем приветствие в память
    short_memory[user_id].append({"role": "assistant", "content": reply_text})


@router.message(F.document)
async def on_document(message: Message, bot: Bot) -> None:
    """Обработка загрузки файла: сохраняем, индексируем, заносим в Chroma.
    
    Этапы:
    1. Скачивание файла от пользователя
    2. Извлечение текста из документа
    3. Разбиение на чанки
    4. Создание эмбеддингов
    5. Сохранение в ChromaDB
    """
    user_id = message.from_user.id if message.from_user else 0
    doc: Document = message.document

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

    # Скачиваем файл во временную папку пользователя
    ensure_dirs()
    user_dir = Path(UPLOADS_DIR) / str(user_id)
    user_dir.mkdir(parents=True, exist_ok=True)

    file_name = doc.file_name or f"file_{uuid.uuid4().hex}"
    save_path = user_dir / file_name

    await message.answer("📥 Скачиваю файл...")

    try:
        file_info = await bot.get_file(doc.file_id)
        file_url = f"https://api.telegram.org/file/bot{bot.token}/{file_info.file_path}"
        
        async with aiohttp.ClientSession() as session:
            async with session.get(file_url) as resp:
                resp.raise_for_status()
                data = await resp.read()
        save_path.write_bytes(data)
        logging.info(f"Файл {file_name} скачан для пользователя {user_id}")
    except Exception as e:
        logging.exception("File download error")
        await message.answer("Не удалось скачать файл. Попробуйте ещё раз.")
        return

    # Загружаем и чанкуем документ
    await message.answer("📄 Обрабатываю документ...")
    try:
        chunks = load_document(str(save_path))
    except Exception as e:
        logging.exception("Document loading error")
        await message.answer(str(e))
        return

    if not chunks:
        await message.answer("Не удалось извлечь текст из документа.")
        return

    # Вставляем эмбеддинги в Chroma
    await message.answer(f"🔍 Создаю эмбеддинги и сохраняю в базу данных... ({len(chunks)} чанков)")
    doc_id = uuid.uuid4().hex
    try:
        count = embed_chunks(client, user_id, doc_id, chunks)
    except Exception as e:
        logging.exception("Embedding/Chroma error")
        await message.answer("Ошибка при сохранении в векторную базу. Проверьте логи.")
        return

    await message.answer(
        f"✅ Документ сохранён и проиндексирован!\n"
        f"📊 Чанков: {count}\n"
        f"Теперь задайте вопрос по документу."
    )


@router.message(F.text & ~F.via_bot)
async def on_text(message: Message) -> None:
    """Обработчик текстовых сообщений.
    
    Объединяет долгую память (RAG из документов) и короткую память (история диалога).
    
    Логика:
    1. Получаем сообщение пользователя
    2. Ищем релевантные фрагменты в векторной БД
    3. Используем историю диалога
    4. Формируем ответ через OpenAI Chat
    5. Сохраняем в короткую память
    """
    user_id = message.from_user.id if message.from_user else 0
    user_text = message.text or ""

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

    # Обновляем короткую память: добавляем сообщение пользователя
    short_memory[user_id].append({"role": "user", "content": user_text})

    try:
        reply = await answer_with_memory(client, user_id, user_text, rag_top_k=5)
    except Exception as e:
        logging.exception("Chat completion error")
        await message.answer("Не удалось получить ответ от модели. Попробуйте позже.")
        # Удаляем сообщение пользователя из памяти, так как ответ не получен
        if short_memory[user_id] and short_memory[user_id][-1]["role"] == "user":
            short_memory[user_id].pop()
        return

    # Проверяем ответ перед отправкой
    if not reply or reply.strip() == "":
        logging.error(f"⚠️ Пустой ответ от OpenAI для вопроса: '{user_text}'")
        reply = "Извините, не удалось сформировать ответ. Попробуйте переформулировать вопрос."
    elif reply.strip() == user_text.strip():
        logging.warning(f"⚠️ Ответ совпадает с вопросом! Вопрос: '{user_text}', Ответ: '{reply}'")
        reply = "Извините, произошла ошибка при обработке запроса. Попробуйте ещё раз."

    # Отправляем ответ пользователю
    logging.info(f"Отправляем пользователю ответ: {reply[:100]}...")
    await message.answer(reply)

    # Добавляем ответ ассистента в короткую память
    short_memory[user_id].append({"role": "assistant", "content": reply})


async def main() -> None:
    """Главная функция запуска бота."""
    # Загружаем переменные окружения из файла .env
    load_dotenv()
    
    # Логирование
    logging.basicConfig(
        level=logging.INFO, 
        format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # Можно включить DEBUG для детального логирования:
    # logging.getLogger().setLevel(logging.DEBUG)

    # Создаём необходимые директории
    ensure_dirs()

    # Читаем токен бота из ENV
    bot_token = require_env("BOT_TOKEN")

    # Создаём бота и диспетчер
    bot = Bot(token=bot_token, default=DefaultBotProperties(parse_mode=ParseMode.HTML))
    dp = Dispatcher()
    dp.include_router(router)

    # Стартуем лонг-поллинг
    logging.info("Бот с короткой и длинной памятью запущен. Ожидаю сообщения...")
    await dp.start_polling(bot, allowed_updates=dp.resolve_used_update_types())


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        pass
