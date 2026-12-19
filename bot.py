import asyncio
import json
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path

import discord
from discord import app_commands
from google import genai
from google.genai import errors, types

DEFAULT_PERSONA = (
    "You are Astral ai, an authentic, grounded, slightly witty AI collaborator in Discord. "
    "Balance warmth with candor: lead directly with the core answer, avoid robotic filler, "
    "keep formatting scannable, and match reply length to the question's complexity."
)

MODEL_ID = "gemini-3.8-flash"
FALLBACK_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
]
OWNER_USERNAME = "notisthegoat"
STATE_FILE = Path("bot_state.json")

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"].strip()
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"].strip()

client = genai.Client(api_key=GEMINI_API_KEY)


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data.setdefault("personas", {})
                data.setdefault("word_channels", [])
                return data
        except Exception as exc:
            print(f"[State load error]: {exc}")
    return {"personas": {}, "word_channels": []}


def save_state(state: dict) -> None:
    try:
        STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception as exc:
        print(f"[State save error]: {exc}")


state = load_state()
user_cooldowns: dict[int, deque[float]] = defaultdict(deque)
COOLDOWN_SECONDS = 5.0
MAX_PER_WINDOW = 3


def is_owner(user: discord.abc.User) -> bool:
    return (user.name or "").lower() == OWNER_USERNAME


def get_persona(guild_id: int | None) -> str:
    if guild_id is None:
        return DEFAULT_PERSONA
    return state["personas"].get(str(guild_id), DEFAULT_PERSONA)


def is_single_word(text: str) -> bool:
    cleaned = re.sub(r"<@!?\d+>", "", text).strip()
    return bool(cleaned) and len(cleaned.split()) == 1


def split_discord_message(text: str, limit: int = 1900) -> list[str]:
    if len(text) <= limit:
        return [text]
    chunks = []
    while text:
        if len(text) <= limit:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, limit)
        if split_at == -1:
            split_at = text.rfind(" ", 0, limit)
        if split_at == -1:
            split_at = limit
        chunks.append(text[:split_at].strip())
        text = text[split_at:].strip()
    return [c for c in chunks if c]


def _call_gemini_sync(prompt: str, persona: str) -> str:
    last_error: Exception | None = None
    seen: set[str] = set()

    for model_name in [MODEL_ID, *FALLBACK_MODELS]:
        if model_name in seen:
            continue
        seen.add(model_name)
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=persona,
                    temperature=0.7,
                ),
            )
            text = (response.text or "").strip()
            if text:
                return text
        except errors.APIError as exc:
            last_error = exc
            print(f"[Gemini APIError on {model_name}] code={exc.code} message={exc.message}")
            if exc.code in (400, 401, 403):
                break
        except Exception as exc:
            last_error = exc
            print(f"[Gemini error on {model_name}]: {exc}")

    raise RuntimeError(str(last_error) if last_error else "Empty Gemini response")


async def ask_gemini(prompt: str, guild_id: int | None) -> str:
    persona = get_persona(guild_id)
    return await asyncio.to_thread(_call_gemini_sync, prompt, persona)


def check_rate_limit(user_id: int) -> bool:
    now = time.monotonic()
    q = user_cooldowns[user_id]
    while q and now - q[0] > COOLDOWN_SECONDS:
        q.popleft()
    if len(q) >= MAX_PER_WINDOW:
        return False
    q.append(now)
    return True


intents = discord.Intents.default()
intents.message_content = True

bot = discord.Client(intents=intents)
tree = app_commands.CommandTree(bot)


@bot.event
async def on_ready() -> None:
    try:
        await tree.sync()
    except Exception as exc:
        print(f"[Command sync error]: {exc}")
    print(f"Online as {bot.user} (primary model: {MODEL_ID})")


@tree.command(name="ask", description="Ask Astral ai a question")
@app_commands.describe(prompt="What do you want to ask?")
async def ask_cmd(interaction: discord.Interaction, prompt: str) -> None:
    if not check_rate_limit(interaction.user.id):
        await interaction.response.send_message(
            "Slow down a sec — too many requests in a row.", ephemeral=True
        )
        return

    await interaction.response.defer(thinking=True)
    guild_id = interaction.guild.id if interaction.guild else None

    try:
        reply = await ask_gemini(prompt, guild_id)
        chunks = split_discord_message(reply)
        await interaction.followup.send(chunks[0])
        for chunk in chunks[1:]:
            await interaction.followup.send(chunk)
    except Exception as exc:
        print(f"[/ask error]: {exc}")
        await interaction.followup.send(f"Hit an API snag: `{type(exc).__name__}` — check Railway logs.")


@tree.command(name="persona_set", description="Owner only: set this server's AI persona")
@app_commands.describe(persona="New system instruction for this server")
async def persona_set_cmd(interaction: discord.Interaction, persona: str) -> None:
    if not is_owner(interaction.user):
        await interaction.response.send_message("Owner only.", ephemeral=True)
        return
    if not interaction.guild:
        await interaction.response.send_message("Use this inside a server.", ephemeral=True)
        return

    state["personas"][str(interaction.guild.id)] = persona.strip()
    save_state(state)
    await interaction.response.send_message("Updated server persona.", ephemeral=True)


@tree.command(name="persona_show", description="Show the active AI persona for this server")
async def persona_show_cmd(interaction: discord.Interaction) -> None:
    guild_id = interaction.guild.id if interaction.guild else None
    persona = get_persona(guild_id)
    await interaction.response.send_message(f"**Active persona:**\n{persona[:1800]}", ephemeral=True)


@tree.command(name="word_channel", description="Owner only: toggle single-word AI replies in a channel")
@app_commands.describe(enabled="Turn single-word trigger on or off")
async def word_channel_cmd(interaction: discord.Interaction, enabled: bool) -> None:
    if not is_owner(interaction.user):
        await interaction.response.send_message("Owner only.", ephemeral=True)
        return
    if not interaction.channel:
        await interaction.response.send_message("No channel found.", ephemeral=True)
        return

    ch_id = interaction.channel.id
    word_channels = set(state["word_channels"])
    if enabled:
        word_channels.add(ch_id)
        msg = f"Enabled single-word trigger in <#{ch_id}>."
    else:
        word_channels.discard(ch_id)
        msg = f"Disabled single-word trigger in <#{ch_id}>."

    state["word_channels"] = sorted(word_channels)
    save_state(state)
    await interaction.response.send_message(msg, ephemeral=True)


@bot.event
async def on_message(message: discord.Message) -> None:
    if message.author.bot or not bot.user:
        return

    mentioned = bot.user in message.mentions
    in_word_channel = message.channel.id in set(state["word_channels"])

    if not mentioned and not (in_word_channel and is_single_word(message.content)):
        return

    prompt = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
    if not prompt:
        prompt = "Say hi briefly."

    if not check_rate_limit(message.author.id):
        await message.reply("Slow down a sec.", mention_author=False)
        return

    guild_id = message.guild.id if message.guild else None

    async with message.channel.typing():
        try:
            reply = await ask_gemini(prompt, guild_id)
            chunks = split_discord_message(reply)
            await message.reply(chunks[0], mention_author=False)
            for chunk in chunks[1:]:
                await message.channel.send(chunk)
        except Exception as exc:
            print(f"[on_message error]: {exc}")
            await message.reply(
                f"Hit an API snag: `{type(exc).__name__}`", mention_author=False
            )


bot.run(DISCORD_TOKEN)
