import json
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path
import discord
from discord import app_commands
from google import genai
from google.genai import types

DEFAULT_PERSONA = """
You are Gemini—an authentic, grounded, slightly witty AI collaborator in Discord.
Balance warmth with candor: lead directly with the core answer in sentence 1,
avoid robotic filler ("Here is a list of...", "In conclusion:"), keep formatting
scannable, and correct misinformation gently like a helpful peer rather than a
rigid lecturer. Match reply length to the question's complexity.
"""

MODEL_ID = "gemini-2.5-flash"
OWNER_USERNAME = "notisthegoat"
STATE_FILE = Path("bot_state.json")


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return {
                "persona": data.get("persona") or DEFAULT_PERSONA.strip(),
                "word_channels": set(int(c) for c in data.get("word_channels", [])),
            }
        except Exception:
            pass
    return {"persona": DEFAULT_PERSONA.strip(), "word_channels": set()}


def save_state(persona: str, word_channels: set[int]) -> None:
    payload = {
        "persona": persona,
        "word_channels": sorted(word_channels),
    }
    STATE_FILE.write_text(json.dumps(payload, indent=2), encoding="utf-8")


state = load_state()
current_persona: str = state["persona"]
word_channels: set[int] = state["word_channels"]

intents = discord.Intents.default()
intents.message_content = True

client = discord.Client(intents=intents)
tree = app_commands.CommandTree(client)
ai = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

histories: dict[int, deque[str]] = defaultdict(lambda: deque(maxlen=12))
last_used: dict[int, float] = {}


def is_notisthegoat(user: discord.abc.User) -> bool:
    names = {
        (user.name or "").lower(),
        (getattr(user, "global_name", None) or "").lower(),
    }
    return OWNER_USERNAME in names


def split_chunks(text: str, limit: int = 2000) -> list[str]:
    if not text:
        return ["(no response)"]
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    chunks.append(text)
    return chunks


def on_cooldown(user_id: int, seconds: float = 3.0) -> bool:
    now = time.monotonic()
    if now - last_used.get(user_id, 0.0) < seconds:
        return True
    last_used[user_id] = now
    return False


async def generate_reply(channel_id: int, author: str, prompt: str) -> str:
    history = histories[channel_id]
    history.append(f"{author}: {prompt}")
    context = "\n".join(history)

    try:
        response = await ai.aio.models.generate_content(
            model=MODEL_ID,
            contents=context,
            config=types.GenerateContentConfig(
                system_instruction=current_persona,
                temperature=0.75,
            ),
        )
        reply = (response.text or "").strip() or "(no response)"
    except Exception as exc:
        reply = f"Hit an API snag: `{type(exc).__name__}`"

    history.append(f"Gemini: {reply}")
    return reply


@tree.command(name="ask", description="Ask the bot directly")
@app_commands.describe(prompt="What you want to say")
async def ask_cmd(interaction: discord.Interaction, prompt: str):
    if on_cooldown(interaction.user.id, 2.5):
        await interaction.response.send_message("Slow down a sec.", ephemeral=True)
        return

    await interaction.response.defer(thinking=True)
    reply = await generate_reply(
        interaction.channel_id or 0,
        interaction.user.display_name,
        prompt,
    )
    chunks = split_chunks(reply)
    await interaction.followup.send(chunks[0], allowed_mentions=discord.AllowedMentions.none())
    for chunk in chunks[1:]:
        await interaction.followup.send(chunk, allowed_mentions=discord.AllowedMentions.none())


@tree.command(name="persona_set", description="Edit the bot's personality (Notisthegoat only)")
@app_commands.describe(personality="New system personality prompt")
async def persona_set_cmd(interaction: discord.Interaction, personality: str):
    global current_persona
    if not is_notisthegoat(interaction.user):
        await interaction.response.send_message(
            "Only `Notisthegoat` can edit my personality.",
            ephemeral=True,
        )
        return

    current_persona = personality.strip()
    save_state(current_persona, word_channels)
    await interaction.response.send_message("Personality updated.", ephemeral=True)


@tree.command(name="persona_show", description="View the bot's current personality")
async def persona_show_cmd(interaction: discord.Interaction):
    preview = current_persona[:1800]
    await interaction.response.send_message(f"```text\n{preview}\n```", ephemeral=True)


@tree.command(name="persona_reset", description="Reset personality to default (Notisthegoat only)")
async def persona_reset_cmd(interaction: discord.Interaction):
    global current_persona
    if not is_notisthegoat(interaction.user):
        await interaction.response.send_message(
            "Only `Notisthegoat` can reset my personality.",
            ephemeral=True,
        )
        return

    current_persona = DEFAULT_PERSONA.strip()
    save_state(current_persona, word_channels)
    await interaction.response.send_message("Personality reset to default.", ephemeral=True)


@tree.command(name="word_channel", description="Toggle single-word reply mode for a channel")
@app_commands.describe(
    enabled="Turn single-word replies on or off",
    channel="Target channel (defaults to current channel)",
)
async def word_channel_cmd(
    interaction: discord.Interaction,
    enabled: bool,
    channel: discord.TextChannel | None = None,
):
    if not is_notisthegoat(interaction.user):
        await interaction.response.send_message(
            "Only `Notisthegoat` can change single-word channels.",
            ephemeral=True,
        )
        return

    target = channel or interaction.channel
    if target is None:
        await interaction.response.send_message("No channel found.", ephemeral=True)
        return

    if enabled:
        word_channels.add(target.id)
        msg = f"Single-word reply mode **ON** in {target.mention}."
    else:
        word_channels.discard(target.id)
        msg = f"Single-word reply mode **OFF** in {target.mention}."

    save_state(current_persona, word_channels)
    await interaction.response.send_message(msg)


@tree.command(name="clear_history", description="Clear chat memory for this channel")
async def clear_history_cmd(interaction: discord.Interaction):
    histories.pop(interaction.channel_id or 0, None)
    await interaction.response.send_message("Channel memory cleared.", ephemeral=True)


@client.event
async def on_ready():
    await tree.sync()
    await client.change_presence(
        activity=discord.Activity(type=discord.ActivityType.listening, name="@pings & /ask")
    )
    print(f"Online as {client.user}")


@client.event
async def on_message(message: discord.Message):
    if message.author.bot or not client.user:
        return

    is_dm = isinstance(message.channel, discord.DMChannel)
    is_pinged = client.user in message.mentions
    is_word_channel = message.channel.id in word_channels
    stripped = re.sub(rf"<@!?{client.user.id}>", "", message.content).strip()
    is_single_word = bool(stripped) and len(stripped.split()) == 1

    should_reply = is_dm or is_pinged or (is_word_channel and is_single_word)
    if not should_reply:
        return

    if on_cooldown(message.author.id, 3.0):
        return

    prompt = stripped if stripped else "yo"
    async with message.channel.typing():
        reply = await generate_reply(message.channel.id, message.author.display_name, prompt)

    for chunk in split_chunks(reply):
        await message.reply(
            chunk,
            mention_author=False,
            allowed_mentions=discord.AllowedMentions.none(),
        )


client.run(os.environ["DISCORD_TOKEN"])
