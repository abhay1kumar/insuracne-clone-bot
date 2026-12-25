import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LLM_MODE"] = "offline"
os.environ["OFFICE_HOURS_MODE"] = "open"
os.environ["BACKEND_MODE"] = "local"
os.environ["DEEPGRAM_API_KEY"] = ""

import pytest  # noqa: E402


class FakeRecorder:
    """Wraps the real FakeBackend but records writes in memory instead of JSONL files."""

    def __init__(self, status=None):
        from app.backend.service import FakeBackend
        self._real = FakeBackend()
        self.mode = "test"
        self.summaries, self.sms, self.callbacks = [], [], []
        self.status = status or {"status": "open", "agents_available": True}

    def lookup_members(self, *a):
        return self._real.lookup_members(*a)

    def get_member_data(self, *a):
        return self._real.get_member_data(*a)

    def hours_of_operation(self):
        return self._real.hours_of_operation()

    def call_center_status(self):
        return self.status

    def save_call_summary(self, payload):
        self.summaries.append(payload)
        return {"status": "SUCCESS"}

    def send_sms(self, to, body):
        self.sms.append((to, body))
        return {"status": "SUCCESS"}

    def schedule_callback(self, number, session_id, reason):
        self.callbacks.append(number)
        return {"status": "SUCCESS"}


class Call:
    def __init__(self, bot, lob=None, caller="+12025550199"):
        self.bot = bot
        self.session, self.turn = bot.start_call(caller=caller, channel="test", lob=lob)
        self.log = [("bot", self.turn.text)]

    def say(self, text):
        assert self.turn.action == "listen", f"call already ended: {self.turn.action}"
        self.turn = self.bot.reply(self.session, text)
        self.log += [("caller", text), ("bot", self.turn.text)]
        return self.turn.text

    def silence(self):
        self.turn = self.bot.reply(self.session, None, event="timeout")
        self.log += [("caller", "<silence>"), ("bot", self.turn.text)]
        return self.turn.text

    def authenticate(self, dob, zip_, ssn, name):
        self.say(dob)
        self.say(zip_)
        self.say(ssn)
        return self.say(name)

    def dump(self):
        return "\n".join(f"{r}: {t}" for r, t in self.log)


@pytest.fixture
def backend():
    return FakeRecorder()


@pytest.fixture
def make_call(backend):
    from app.bot import VoiceBot
    from app.config import get_settings
    get_settings.cache_clear()
    bot = VoiceBot(backend=backend)

    def _make(lob=None, **kw):
        return Call(bot, lob=lob, **kw)

    return _make
