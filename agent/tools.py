"""Booking tools exposed to the LLM: get_slots, check_slots, create_booking.

These wrap the booking-v2 webhook (see booking_client.py). Two pieces of
business logic live here rather than only in the prompt, so they can't be
skipped by an LLM that "forgets" an instruction:

- check_slots must be called immediately before create_booking for the exact
  same service/employee/date/time, or create_booking refuses and tells the
  model to check first. This prevents the double-booking race where two
  callers are quoted the same free slot. "Immediately" is enforced as a
  maximum age (CHECK_SLOTS_MAX_AGE_SEC), not only as "the last check
  matched": before 2026-09-21 the prompt had the model check_slots, THEN
  collect the caller's name/email/phone, THEN create_booking, and since
  nothing expired the check, a two-minute-old availability result was
  accepted as if it were fresh. The prompt now puts check_slots after data
  collection; the age limit makes a drift back to the old order fail
  safely (a forced re-check) instead of silently booking on stale data.
- if the company doesn't support `multiple_services_online`, create_booking
  refuses more than one service per call (the webhook itself doesn't enforce
  this).

"any employee" handling: the caller only ever says whether they care who does
the work (`any_person`); which employees are actually eligible for the
selected service(s) is computed here from the company's `init` data, not left
to the LLM to reconstruct. If a service has exactly one eligible employee,
`_resolve_person` pins the booking to that employee (`any_person=False`)
whatever the LLM passed — see its docstring. With several eligible
employees, `_employee_selection_error` refuses a call that names someone who
doesn't perform the service, or makes no staff choice at all.

Known upstream caveat (booking-v2 workflow, not fixable from here): a create
call can report failure to us (e.g. a downstream notification-insert error)
even though the appointment row itself was already committed. Our
check-slots-immediately-before-create gate below is what actually protects
against a blind retry re-booking the *same* slot — after any create_booking
attempt (success or failure) `_last_check_key` is cleared, so a retry is
forced to re-run check_slots, which will see the slot as taken by the
already-committed row. It cannot undo an upstream partial success (e.g. an
orphaned appointment row left behind if a later step failed) — that requires
a workflow-level fix (transactional writes, ID generation via a real
sequence instead of max()+1).

Filler speech for create_booking: since a normal (non-timeout) create call can
still take several seconds — the workflow's confirmation-email/SMS tail runs
before responding — create_booking wraps the webhook call in
`context.with_filler(...)`, the framework's built-in mechanism for exactly
this: if the session has been continuously idle for 4.5s, it speaks a filler
line ("Super, vas vpisujem, samo trenutek.") without blocking the underlying
call. This does not change the 45s timeout — it just fills dead air.

Timeout handling for create_booking specifically: a client-side timeout on
"create" does NOT mean the booking failed — the workflow inserts the
appointment early, then does a long tail (confirmation email via an LLM node,
SMS queueing) that can outlast our timeout even though the booking itself
already went through. So a timeout is treated as an ambiguous outcome, not a
plain failure: we tell the LLM to say the reservation may already exist and
that it's checking, rather than the ordinary "technical error, trying again"
line — which previously led to a confusing "sorry, error, retrying" followed
immediately by "oh, that slot's taken" when the original attempt had in fact
succeeded.

any_person retries after an ambiguous outcome are handled DIFFERENTLY from
specific-employee ones (see _ambiguous_outcome_result) — this is
intentional, not an oversight to "clean up" later. A specific employee_id
retry is safe because check_slots on that same employee/slot correctly
reflects whether an earlier attempt already succeeded. An any_person retry
is NOT safe: it re-runs "is ANY eligible employee free", which can still
say yes via a genuinely-free DIFFERENT employee even though the original
attempt already succeeded with someone else — producing a real duplicate
booking for the same customer/time with two different staff members. This
happened for real during Phase 5 testing (two live Termini rows for the
same customer/slot, different employees) and was root-caused to exactly
this retry pattern, not to any staleness in n8n's check-slots query.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time as time_module
import unicodedata
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from livekit.agents import RunContext, function_tool

from agent import booking_client
from agent.booking_extras import BookingExtras, answers_note
from agent.business_info import booking_window_days
from agent.call_policy import normalize_phone
from agent.company_prompt import spoken_employee_names
from agent.dates import spoken_date_label
from agent.languages import pack
from agent.spoken_time import spoken_time, spoken_time_list, spoken_time_map, lists_times, times_said
from agent.booking_client import (
    BookingError,
    BookingMalformedResponseError,
    BookingTimeoutError,
)

logger = logging.getLogger("receptionistplus-worker.tools")

# Filler right after a tool starts while the caller still waits (_filler_delay).
FILLER_AFTER_SILENCE_SEC = 0.7

_TIMEZONE = ZoneInfo("Europe/Ljubljana")

# How old a successful check_slots may be when create_booking consumes it.
# In the intended flow check_slots and create_booking run back-to-back in one
# LLM turn (seconds apart), so this only bites when a caller-facing exchange —
# typically data collection — happened in between. Generous enough that a
# slow webhook plus a spoken filler never trips it on the intended path.
CHECK_SLOTS_MAX_AGE_SEC = 60.0

# Time-of-day buckets for get_slots' "time_of_day" summary. Evening starts at
# 18:00 — what a Slovenian speaker calls "zvečer"; 17:xx is still "popoldan".
_AFTERNOON_START = "12:00"
_EVENING_START = "18:00"

# "/" is allowed inside the tag name: "</antml/parameter>" (observed in a
# real booking's notes 2026-09-22) slipped past the earlier [\w:.-] class.
_MARKUP_PATTERN = re.compile(r"</?[A-Za-z][\w:./-]*(?:\s+[^<>]*)?/?>")


def _sanitize_free_text(value: str) -> str:
    """Strip markup-like fragments from freeform, optional tool-call args.

    Observed 2026-08-14: `notes` came back from the LLM containing a stray
    tag resembling internal tool-call markup (`</antml parameter>`) with no
    actual caller-provided content. Root cause unconfirmed, but whatever
    produces it has no business ending up in a booking record the owner
    reads — strip it defensively rather than passing it through verbatim.
    """
    return _MARKUP_PATTERN.sub("", value).strip()


# Caller-facing phrasing suggested to the model for the two ambiguous
# create_booking outcomes: LanguagePack.ambiguous_retry_unsafe /
# ambiguous_checking (agent/languages.py). Before 2026-09-08 these were
# hardcoded Slovenian, so an English call got Slovenian suggested wording at
# the single most delicate moment in the flow. The surrounding instructions
# stay in English: those are addressed to the model, not spoken to the caller.


def _ambiguous_outcome_result(
    any_person: bool, *, error: str, language: str = "sl"
) -> dict:
    """Build the LLM-facing result for an ambiguous create_booking outcome
    (BookingTimeoutError or BookingMalformedResponseError) — the appointment
    may already have been created server-side.

    DELIBERATELY ASYMMETRIC — do not "simplify" this back to one shared
    retry message for both any_person values. Root-caused 2026-08-17: an
    any_person=True booking has no stable identity across a retry. For a
    specific employee_id, check_slots on that same employee/slot correctly
    reflects whether an earlier attempt already succeeded, so the normal
    "check_slots, then maybe retry" pattern is safe. For any_person=True,
    a retry's check_slots/create_booking re-runs "is ANY eligible employee
    free" — if the original attempt already succeeded with employee A,
    a retry can still find employee B genuinely free and create a second,
    real, independent booking for the same customer/time with different
    staff. This happened for real (two live Termini rows, OB-000046 and
    OB-000047, same customer/slot, different employees — see the
    check-slots "staleness" investigation; check-slots itself was never
    stale, it was correctly answering an any-person query that retried).
    So any_person=True must never retry create_booking after an ambiguous
    outcome — take the message-taken path instead.

    Note that single-eligible-employee services can no longer reach the
    any_person branch at all: _resolve_person pins them to that one employee
    with any_person=False, which is the safe-to-retry path — and genuinely
    safe, since there is no second employee for a retry to land on.
    """
    if any_person:
        return {
            "success": False,
            "error": f"{error}_any_person",
            "message": (
                "The booking call's outcome is unknown, and any_person was "
                "True — retrying is NOT safe here, even via check_slots "
                "first. A fresh 'any free employee' query could succeed "
                "with a DIFFERENT employee than an earlier attempt that "
                "may have already gone through, creating a real duplicate "
                "booking. Do NOT call check_slots or create_booking again "
                "for this request. Tell the caller something like "
                f"'{pack(language).ambiguous_retry_unsafe}' and end this "
                "booking attempt — do not try again this call."
            ),
        }
    return {
        "success": False,
        "error": error,
        "message": (
            "The booking call's outcome is unknown, but the appointment "
            "may already have been created server-side — this is NOT a "
            "plain failure. Tell the caller something like "
            f"'{pack(language).ambiguous_checking}' (do not "
            "say a plain error occurred). Then call check_slots for this "
            "exact slot/employee. If it now shows the slot as taken, tell "
            "the caller their booking is very likely confirmed and the "
            "owner will follow up if anything needs correcting — do not "
            "call create_booking again for this slot. Only call "
            "create_booking again if check_slots shows the slot is still "
            "free."
        ),
    }


def _filter_elapsed_times_today(slots_by_date: dict) -> None:
    """Drop already-elapsed HH:MM times from today's entry, in place.

    get_slots returns each open day's full schedule regardless of the
    current time of day — without this, a caller asking about "today" late
    in the day could be offered (and, in the worst case, actually book) a
    time slot that has already passed. Only touches today's date key; other
    days are untouched, and a day already marked closed (e.g. "unavailable")
    is left as-is.
    """
    now = datetime.now(_TIMEZONE)
    today_slots = slots_by_date.get(now.strftime("%Y-%m-%d"))
    if not isinstance(today_slots, list):
        return
    current_hhmm = now.strftime("%H:%M")
    slots_by_date[now.strftime("%Y-%m-%d")] = [
        t for t in today_slots if t >= current_hhmm
    ]


def _time_of_day_summary(slots_by_date: dict) -> dict:
    """Count each open day's free times per part of day.

    Returned to the model alongside the raw slots so that "dopoldan,
    popoldan ali zvečer?" is decided from counts computed here, not from
    the model scanning a list of HH:MM strings — and so "zvečer" is only
    ever offered when the day really has evening times. Days whose value
    isn't a list (e.g. "unavailable") are left out.
    """
    summary = {}
    for date, times in slots_by_date.items():
        if not isinstance(times, list):
            continue
        counts = {"morning": 0, "afternoon": 0, "evening": 0}
        for t in times:
            if t < _AFTERNOON_START:
                counts["morning"] += 1
            elif t < _EVENING_START:
                counts["afternoon"] += 1
            else:
                counts["evening"] += 1
        summary[date] = counts
    return summary


def _offer_times(slots_by_date: dict, per_part: int = 5) -> dict:
    """Per open day and part of the day, at most per_part free times spread
    across it: what to read out once the part of the day is known. Without
    it the model, faced with a long afternoon, asked "zgodaj ali pozneje
    popoldan?" instead of naming times (eval 2026-10-19)."""
    offer = {}
    for date, times in slots_by_date.items():
        if not isinstance(times, list):
            continue
        parts = {"morning": [], "afternoon": [], "evening": []}
        for t in sorted(times):
            key = "morning" if t < _AFTERNOON_START else ("afternoon" if t < _EVENING_START else "evening")
            parts[key].append(t)
        day = {}
        for key, ts in parts.items():
            if len(ts) > per_part:
                step = (len(ts) - 1) / (per_part - 1)
                ts = [ts[round(i * step)] for i in range(per_part)]
            if ts:
                day[key] = ts
        offer[date] = day
    return offer


def _say_times(offer: dict, language: str) -> dict:
    """offer_times as ready phrases, per day and part of the day ("ob enih,
    pol dveh ali dveh"): the model reads them out instead of wording HH:MM
    itself (agent/spoken_time.py says why)."""
    out = {}
    for date, parts in offer.items():
        day = {}
        for key, times in parts.items():
            phrase = spoken_time_list(times, language)
            if phrase:
                day[key] = phrase
        if day:
            out[date] = day
    return out


_PARTS = {
    "sl": {"morning": "dopoldan", "afternoon": "popoldan", "evening": "zvečer"},
    "en": {"morning": "the morning", "afternoon": "the afternoon", "evening": "the evening"},
}


def _join(words: list[str], last: str) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} {last} {words[-1]}"


def _day_ref(iso_date: str, language: str) -> str | None:
    """"Jutri", "V petek", "Danes" / "Tomorrow", "On Friday"."""
    try:
        d = datetime.strptime(iso_date, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None
    today = datetime.now(_TIMEZONE).date()
    delta = (d - today).days
    if language == "sl":
        if delta == 0:
            return "Danes"
        if delta == 1:
            return "Jutri"
        if 0 < delta < 7:
            return f"V {pack('sl').weekdays_for_filler[d.weekday()]}"
        label = _day_label(iso_date, "sl")
        if 7 <= delta < 14 and label and ", " in label:
            # "V torek, tretjega novembra," — the comma closes the insert.
            return f"V {pack('sl').weekdays_for_filler[d.weekday()]}, {label.split(', ', 1)[1]},"
        return None
    if language == "en":
        if delta == 0:
            return "Today"
        if delta == 1:
            return "Tomorrow"
        return f"On {pack('en').weekdays_for_filler[d.weekday()]}" if 0 < delta < 7 else None
    return None


def _ask_day(slots_by_date: dict, offer: dict, language: str, limit: int = 7) -> dict:
    """Per day, the sentence that offers it, made here so the parts of the
    day are named once and fit what is free (Tim, live call 2026-10-26:
    "V petek imamo proste termine tako dopoldan kot popoldan. Vam bolj
    ustreza dopoldan ali popoldan?" said them twice):
      several parts: "V petek imamo še kar nekaj prostih terminov. Vam bolj
                      ustreza dopoldan ali popoldan?"
      one part:      "V petek imamo prosto samo popoldan, ob enih ali pol
                      dveh. Vam kaj od tega ustreza?"
      three or fewer: those times;  none: "V petek je žal že vse zasedeno."
    Only Slovenian (two weeks ahead) and English (six days)."""
    parts_word = _PARTS.get(language)
    if not parts_word:
        return {}
    out = {}
    for date, times in list(slots_by_date.items())[:limit]:
        ref = _day_ref(date, language)
        if not ref:
            continue
        if not isinstance(times, list) or not times:
            # Closed or full: the caller hears the same.
            out[date] = (f"{ref} žal nimamo prostih terminov." if language == "sl"
                         else f"{ref} we have no openings, I'm afraid.")
            continue
        times = sorted(times)
        if len(times) <= 3:
            phrases = [spoken_time(t, language) for t in times]
            if language == "en":
                phrases = [p.removeprefix("at ") if p else p for p in phrases]
            if all(phrases):
                out[date] = (
                    f"{ref} imamo prosto le še {_join(phrases, 'ali')}. Vam kaj od tega ustreza?"
                    if language == "sl"
                    else f"{ref} we only have {_join(phrases, 'or')} left. Would any of those work?"
                )
                continue
        parts = [k for k in ("morning", "afternoon", "evening") if (offer.get(date) or {}).get(k)]
        if len(parts) == 1:
            say = spoken_time_list(offer[date][parts[0]], language)
            if say:
                out[date] = (
                    f"{ref} imamo prosto samo {parts_word[parts[0]]}, {say}. Vam kaj od tega ustreza?"
                    if language == "sl"
                    else f"{ref} we only have {parts_word[parts[0]]}, {say}. Would any of those work?"
                )
            continue
        names = [parts_word[k] for k in parts]
        if language == "sl":
            many = "še kar nekaj prostih terminov" if len(times) >= 6 else "še nekaj prostih terminov"
            out[date] = f"{ref} imamo {many}. Vam bolj ustreza {_join(names, 'ali')}?"
        else:
            many = "quite a few openings" if len(times) >= 6 else "a few openings"
            out[date] = f"{ref} we still have {many}. Would {_join(names, 'or')} suit you better?"
    return out


def _all_times(slots_by_date: dict) -> list[str]:
    return [t for times in slots_by_date.values() if isinstance(times, list) for t in times]


def _day_label(iso_date: str, language: str) -> str | None:
    try:
        return spoken_date_label(datetime.strptime(iso_date, "%Y-%m-%d").date(), language)
    except (TypeError, ValueError):
        return None


def _day_labels(dates, language: str) -> dict:
    """Map each YYYY-MM-DD to its weekday+date as ONE spoken string.

    Added 2026-09-21 after the model confirmed "torek, osemindvajsetega
    septembra" — the caller's weekday glued onto the first date of a
    get_slots result it was reading, when the 28th was a Monday. Raw ISO
    keys carry no weekday, so whatever weekday the model spoke next to one
    came from somewhere else. With the label computed here, a weekday and
    its date arrive as one string, and the prompt tells the model to copy
    both from it.
    """
    labels = {}
    for d in dates:
        label = _day_label(d, language)
        if label:
            labels[d] = label
    return labels


# Filler lines, spoken only if a tool call is still running after its delay
# (context.with_filler). Rewritten 2026-10-16 to sound like a person at a
# desk rather than a status message: they say what is being looked at ("v
# sredo") instead of announcing a process, and the booking one uses the
# receptionist's own verb ("vpisujem vas"). Each spoken line is recorded in
# BookingTools.spoken_fillers so worker.py's promise watchdog can tell them
# apart from a model turn that promised a check and then stopped — the line
# is paired with a real in-flight call that has its own timeout.
#
# The lines themselves are per language in agent/languages.py
# (get_slots_day_fillers / get_slots_range_fillers / check_slots_fillers /
# create_booking_fillers). check_slots runs as the last step before
# create_booking, right after the model's own "Samo še preverim, da je termin
# še prost." line — so its filler (only heard if the check takes >2.5s)
# continues that thought rather than repeating it, and must talk about
# CHECKING, never booking (2026-09-22: callers heard "rezerviram" while only
# the availability check was running).


def _weekday_for_filler(iso_date: str, language: str) -> str | None:
    try:
        d = datetime.strptime(iso_date, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None
    return pack(language).weekdays_for_filler[d.weekday()]


def _name_key(value: str) -> str:
    text = unicodedata.normalize("NFKD", str(value or "").casefold())
    return "".join(c for c in text if c.isalnum())


def _same_name(stored_first: str, stored_last: str, first: str, last: str) -> bool:
    """Same person by name, ignoring case, accents and spacing."""
    if _name_key(stored_first) != _name_key(first):
        return False
    return not stored_last or _name_key(stored_last) == _name_key(last)


class BookingTools:
    def __init__(
        self,
        company_slug: str,
        company_data: dict,
        language: str = "sl",
        *,
        on_booked=None,
        email_confirmation: bool = True,
    ) -> None:
        self._company_slug = company_slug
        # False when the company confirms by SMS: booking-v2 then skips its
        # confirmation email, so a known customer with a stored address
        # doesn't get both. The email is still sent along for matching.
        self._email_confirmation = email_confirmation
        self._company_data = company_data
        self._language = language
        # Same window as the online booking page (max_dnevi_rezervacija):
        # get_slots won't look past it, so the phone can't book further
        # ahead than the web.
        self._window_days = booking_window_days(company_data.get("company"))
        self._last_check_key: tuple | None = None
        self._last_check_at: float = 0.0
        # Set on the first successful create_booking this session, for
        # receptionist_calls.created_termin_id / outcome (Phase 3 call logging).
        self.created_termin_id: str | None = None
        # Every booking made in this call, for the owner's summary
        # (call_summary.py): exact day and time, not the transcript's words.
        self.booked: list[dict] = []
        # Free times per date from the last get_slots, to check the time
        # passed to check_slots/create_booking against the read-back.
        self._last_slots: dict = {}
        # Set when the caller was told the owner will check/follow up (an
        # ambiguous create_booking outcome). worker.py turns it into a
        # callback request on the call row, so the owner actually hears.
        self.owner_followup_reason: str | None = None
        # Round-robin step for filler variety within one call, and every
        # filler line actually handed to with_filler (see the note above
        # languages.py).
        self._filler_step = 0
        self.spoken_fillers: set[str] = set()
        # Set by the worker: True while the caller has finished and the agent
        # has said nothing yet in this reply.
        self.reply_pending = lambda: False
        # Set by the worker: True once the agent has said something since
        # the caller's last turn (the model's own "Pogledam." before a tool).
        self.agent_spoke = lambda: False
        # async callback(booking: dict) after a successful create_booking —
        # worker.py sends the SMS confirmation from it. Runs in the
        # background so the caller hears the confirmation straight away.
        self._on_booked = on_booked
        # The owner's before-booking questions and advice (booking_extras.py).
        self.extras = BookingExtras()
        self.background_tasks: set = set()
        # What the caller was after, for an "unfinished booking" note when
        # they hang up before create_booking: services + date (+ time once
        # a slot was checked). Not personal data beyond the call row.
        self.booking_interest: dict | None = None
        self._resource_map: dict = company_data.get("storitveResursiMap") or {}
        # Existing-customer guard for SPOKEN numbers (set_customer_lookup).
        self._customer_lookup = None
        self._caller_phone: str | None = None
        self._customer_by_phone: dict[str, dict | None] = {}
        # The customer the caller-ID number belongs to (worker.py).
        self._caller_customer: dict | None = None
        self._caller_customer_phone: str | None = None
        # Stored customer emails seen this call; the agent never speaks them
        # (ReceptionistAgent.llm_node / EmailMask).
        self.private_emails: set[str] = set()

    def _resources(self, service_ids: list[str]) -> list[int]:
        """Resource ids (rooms, beds, devices) the services need, from init's
        storitveResursiMap — the mapping the slots already respect. booking-v2
        checks and reserves resources only for the resursiIds it is sent, so
        without them a phone booking left the resource free for a second
        booking (found 2026-10-18)."""
        ids: set[int] = set()
        for sid in service_ids:
            for rid in self._resource_map.get(str(sid)) or []:
                try:
                    ids.add(int(rid))
                except (TypeError, ValueError):
                    continue
        return sorted(ids)

    def set_caller_customer(self, customer: dict | None, caller_phone: str | None) -> None:
        """A caller recognised by caller ID who confirmed who they are and
        books on that number gets their stored email even when the model
        leaves it empty (evals 2026-10-23: the prompt says to use the stored
        one, and the model sometimes passed nothing)."""
        self._caller_customer = customer or None
        self._caller_customer_phone = caller_phone

    def set_booking_extras(self, extras: BookingExtras) -> None:
        self.extras = extras

    def set_customer_lookup(self, lookup, caller_phone: str | None) -> None:
        """lookup: async (phone_e164) -> "Stranke" row or None. With it,
        create_booking won't book a spoken number that belongs to an
        existing customer under a different name until the caller has
        confirmed or denied being that customer. booking-v2 matches a
        customer by email, else phone + exact name, so a misheard surname
        would otherwise create a duplicate (live test call 2026-10-17)."""
        self._customer_lookup = lookup
        self._caller_phone = caller_phone

    async def _existing_customer(self, phone_e164: str) -> dict | None:
        if self._customer_lookup is None or not phone_e164.startswith("+"):
            return None
        if self._caller_phone and phone_e164 == self._caller_phone:
            return None  # caller ID: already matched at call start
        if phone_e164 not in self._customer_by_phone:
            try:
                row = await self._customer_lookup(phone_e164)
            except Exception:
                logger.exception("existing-customer lookup failed")
                row = None
            self._customer_by_phone[phone_e164] = row
        return self._customer_by_phone[phone_e164]

    def set_language(self, language: str) -> None:
        """Called when the call switches language (worker.py): fillers, day
        labels and suggested phrasings follow from then on."""
        self._language = language

    def _next_filler(self, variants, **fmt) -> str:
        text = variants[self._filler_step % len(variants)].format(**fmt)
        self._filler_step += 1
        self.spoken_fillers.add(text)
        return text

    def _sms_sentence(self, phone: str) -> str:
        """Where the SMS confirmation goes (Tim, live call 2026-12-02: "da
        boste dobili SMS na to številko"), decided here: the model said "s
        katere kličete" for a number the caller had dictated (evals)."""
        caller = self._caller_phone or getattr(self, "_caller_customer_phone", None)
        own_line = bool(caller) and normalize_phone(phone or "") == normalize_phone(caller)
        if self._language == "sl":
            return ("Potrdilo dobite po SMS-u na številko, s katere kličete." if own_line
                    else "Potrdilo dobite po SMS-u na številko, ki ste mi jo povedali.")
        return ("You'll get a text confirmation on the number you're calling from." if own_line
                else "You'll get a text confirmation on the number you gave me.")

    def _add_questions(self, result: dict, service_ids) -> None:
        """The owner's before-booking questions for these services only
        (booking_extras.render_extras_block lists none of the scoped ones)."""
        questions = self.extras.questions_for(list(service_ids or []))
        if questions:
            result["before_booking_questions"] = questions

    def _filler_delay(self, delay: float) -> float:
        """A tool call means the webhook and a second LLM pass still to come.
        When the caller has heard nothing since they stopped (already ~2 s of
        model time), the filler goes out almost at once rather than after
        `delay` more seconds: in the live call of 2026-12-02 a 2.44 s slot
        lookup stayed under the 2.5 s delay and the caller heard 10.6 s of
        silence. After a line of the agent's own, `delay` stands."""
        try:
            pending = bool(self.reply_pending())
        except Exception:
            pending = False
        return FILLER_AFTER_SILENCE_SEC if pending else delay

    def _agent_spoke(self) -> bool:
        try:
            return bool(self.agent_spoke())
        except Exception:
            return False

    def _get_slots_filler(self, start_date: str, end_date: str) -> str:
        # After the model's own "Pogledam." a second "Trenutek, pogledam, kaj
        # imamo prosto v petek." repeated it (live call 2026-12-03): carry on
        # with a short "Še trenutek, prosim." instead.
        if self._agent_spoke():
            return self._next_filler(pack(self._language).check_slots_fillers)
        day = _weekday_for_filler(start_date, self._language) if start_date == end_date else None
        if day:
            return self._next_filler(pack(self._language).get_slots_day_fillers, day=day)
        return self._next_filler(pack(self._language).get_slots_range_fillers)

    def _note_ambiguous_booking(
        self, date: str, time: str, first_name: str, last_name: str
    ) -> None:
        name = " ".join(p for p in (first_name, last_name) if p).strip()
        self.owner_followup_reason = (
            f"Rezervacija za {name or 'stranko'} ({date} ob {time}) morda ni bila "
            "potrjena — rezervacijski sistem ni vrnil jasnega odgovora. Preverite "
            "v koledarju in po potrebi pokličite stranko."
        )

    def _eligible_employee_ids(self, service_ids: list[str]) -> list[str]:
        by_service = self._company_data.get("employeesByServiceId", {})
        sets = [set(by_service.get(sid, [])) for sid in service_ids]
        if not sets:
            return []
        eligible = set.intersection(*sets) if len(sets) > 1 else sets[0]
        return sorted(eligible)

    def _resolve_person(
        self, service_ids: list[str], employee_id: str | None, any_person: bool
    ) -> tuple[str | None, bool, list[str]]:
        """Resolve the effective (employee_id, any_person, eligible_ids).

        Returns the EFFECTIVE values, which may differ from what the LLM
        passed — callers must rebind all three, not just employee_id.

        Single-eligible-employee services are pinned here rather than left to
        the prompt (2026-09-08). STATIC_PROMPT_* tells the model to skip the
        "do you have a staff preference?" question when a service lists only
        one eligible employee, but that's a conversational instruction: an
        LLM that follows it can still pass any_person=True (or an outright
        wrong employee_id) to the tool, and nothing downstream corrected it.
        Enforcing it here follows the same principle as the
        multiple_services_online check in create_booking — business rules the
        booking depends on are validated in code, not trusted to the model.

        Pinning also removes the ambiguous-outcome duplicate-booking hazard
        for these services: with any_person=False there is no "any free
        employee" requery for a retry to land on, and with exactly one
        eligible employee there is no second person it could pick anyway.
        """
        eligible_ids = self._eligible_employee_ids(service_ids)

        if len(eligible_ids) == 1:
            only_employee = eligible_ids[0]
            if any_person or employee_id != only_employee:
                logger.info(
                    "single eligible employee for services=%s: overriding "
                    "model-supplied employee_id=%r any_person=%s -> "
                    "employee_id=%r any_person=False",
                    service_ids,
                    employee_id,
                    any_person,
                    only_employee,
                )
            return only_employee, False, []

        if any_person:
            return None, True, eligible_ids
        return employee_id, False, []

    def _employee_selection_error(
        self, service_ids: list[str], employee_id: str | None, any_person: bool
    ) -> dict | None:
        """Refuse a staff choice that doesn't fit the service, before it's used.

        Only relevant when several employees perform the service: with one,
        _resolve_person pins the booking to them whatever was passed; with
        none listed there is nothing to validate against. Two cases:

        - No decision at all (2026-09-21): neither employee_id nor
          any_person=True. Observed when a caller switched from the one
          single-employee service ("masaža glave. Ne, masaža stopal.") to a
          multi-employee one and the model skipped the staff question for the
          new service, apparently still applying the "don't ask" note from the
          one just abandoned. This can't prove the question was asked (the
          model could still pass any_person=True unprompted) — it catches the
          silent-default case, which is the one observed.
        - An employee who doesn't perform the service (2026-09-22): OB-000057
          booked Refleksna masaža stopal with Luka, who isn't in that
          service's employeesByServiceId list, and the webhook accepted it —
          nothing on either side checked. Refused here with the names of who
          DOES perform it, so the model can put that choice to the caller.
          Enforced in get_slots and check_slots as well as create_booking, so
          it's caught before any availability is quoted for that employee,
          not after the caller's details have been collected.
        """
        eligible = self._eligible_employee_ids(service_ids)
        if len(eligible) <= 1 or any_person:
            return None
        if employee_id is None:
            return {
                "success": False,
                "error": "employee_preference_required",
                "message": (
                    "Several staff members perform this service and you "
                    "passed neither employee_id nor any_person=True. Ask the "
                    "caller the staff-preference question from your "
                    "instructions first, then call again with employee_id "
                    "(if they name someone) or any_person=True (if they "
                    "don't mind)."
                ),
            }
        if str(employee_id) not in {str(e) for e in eligible}:
            employees = self._company_data.get("employees_ui", [])
            names = spoken_employee_names(employees)
            requested = names.get(employee_id) or names.get(str(employee_id)) or str(employee_id)
            performers = ", ".join(
                f"{names.get(e, e)} (staff ID {e})" for e in eligible
            )
            logger.info(
                "refusing employee_id=%r for services=%s: not eligible (eligible=%s)",
                employee_id,
                service_ids,
                eligible,
            )
            return {
                "success": False,
                "error": "employee_not_eligible",
                "message": (
                    f"{requested} does not perform this service. It is "
                    f"performed by: {performers}. Tell the caller that "
                    f"{requested} doesn't do this service, and ask whether "
                    "one of these suits them or whether anyone is fine — "
                    "then call again with that person's employee_id, or "
                    "any_person=True. Do not book it with "
                    f"{requested}."
                ),
            }
        return None

    @function_tool
    async def get_slots(
        self,
        context: RunContext,
        service_ids: list[str],
        start_date: str,
        end_date: str,
        employee_id: str | None = None,
        any_person: bool = False,
    ) -> dict:
        """Free dates and times for one or more services over a date range.

        Args:
            service_ids: Service IDs from the company data (more than one
                only if the company allows it).
            start_date: First date, YYYY-MM-DD.
            end_date: Last date, YYYY-MM-DD (same as start_date for one day).
            employee_id: Staff ID, if the caller asked for someone.
            any_person: True if the caller doesn't mind who.

        The result has "day_labels" (weekday and spoken date per date) and
        "time_of_day" (free times per part of the day).
        """
        refusal = self._employee_selection_error(service_ids, employee_id, any_person)
        if refusal:
            return refusal
        window_note = None
        last_day = (
            datetime.now(_TIMEZONE).date() + timedelta(days=self._window_days - 1)
        ).isoformat()
        if start_date > last_day:
            return {
                "success": False,
                "error": "beyond_booking_window",
                "message": (
                    f"Bookings are only possible up to {self._window_days} days "
                    f"ahead (last bookable day {last_day}). Tell the caller and "
                    "offer either a date within that window or to pass the "
                    "request on to the owner with take_message."
                ),
            }
        if end_date > last_day:
            end_date = last_day
            window_note = (
                f"Only dates up to {last_day} were checked: bookings are open "
                f"{self._window_days} days ahead."
            )
        employee_id, any_person, eligible = self._resolve_person(
            service_ids, employee_id, any_person
        )
        try:
            async with context.with_filler(
                self._get_slots_filler(start_date, end_date),
                delay=3.0 if self._agent_spoke() else self._filler_delay(2.5),
            ):
                result = await booking_client.get_slots(
                    company_slug=self._company_slug,
                    service_ids=service_ids,
                    start_date=start_date,
                    end_date=end_date,
                    employee_id=employee_id,
                    any_person=any_person,
                    eligible_employee_ids=eligible,
                )
        except BookingError as exc:
            logger.error("get_slots failed: %s", exc)
            return {"success": False, "error": "technical_error", "message": str(exc)}
        if isinstance(result.get("slots"), dict):
            _filter_elapsed_times_today(result["slots"])
            result["time_of_day"] = _time_of_day_summary(result["slots"])
            result["offer_times"] = _offer_times(result["slots"])
            result["day_labels"] = _day_labels(result["slots"], self._language)
            self._last_slots.update({d: t for d, t in result["slots"].items() if isinstance(t, list)})
            say = _say_times(result["offer_times"], self._language)
            if say:
                result["say_times"] = say
            ask = _ask_day(result["slots"], result["offer_times"], self._language)
            if ask:
                result["ask_day"] = ask
            spoken = spoken_time_map(_all_times(result["slots"]), self._language)
            if spoken:
                result["spoken_times"] = spoken
        if window_note and isinstance(result, dict):
            result["note"] = window_note
        if isinstance(result, dict) and isinstance(result.get("slots"), dict):
            self._add_questions(result, service_ids)
            self.booking_interest = {
                "service_ids": list(service_ids),
                "date": start_date if start_date == end_date else None,
                "time": None,
            }
        return result

    def _readback_time(self, context, date: str, time: str) -> str:
        """The time the caller said yes to, when the model passes another.

        The model read back "ob pol dveh popoldan" (13:30), the caller
        confirmed, and it then called check_slots with 14:30 — "pol dveh"
        taken as English "half two" (evals 2026-10-26, 2 of 3 runs). The
        latest reply of ours that names a time from that day's free times is
        the read-back; if it names exactly one and that differs, it wins."""
        free = self._last_slots.get(date)
        if not isinstance(free, list) or not free or not isinstance(time, str):
            return time
        try:
            items = list(context.session.history.items)
        except Exception:
            return time
        for item in reversed(items):
            if getattr(item, "type", None) != "message" or getattr(item, "role", None) != "assistant":
                continue
            said = times_said(item.text_content or "", free, self._language)
            if not said:
                continue
            if lists_times(item.text_content or "", self._language):
                return time
            if len(said) == 1:
                agreed = next(iter(said))
                if agreed != time[:5]:
                    logger.warning("time %s replaced by the read-back's %s (%s)", time, agreed, date)
                    return agreed
            return time
        return time

    @function_tool
    async def check_slots(
        self,
        context: RunContext,
        service_ids: list[str],
        date: str,
        time: str,
        employee_id: str | None = None,
        any_person: bool = False,
    ) -> dict:
        """Is this exact slot still free? Call it last, right before
        create_booking in the same turn, with the same arguments.

        Args:
            service_ids: Same as for create_booking.
            date: YYYY-MM-DD.
            time: HH:MM, 24-hour.
            employee_id: Same as for create_booking.
            any_person: Same as for create_booking.
        """
        refusal = self._employee_selection_error(service_ids, employee_id, any_person)
        if refusal:
            return refusal
        time = self._readback_time(context, date, time)
        employee_id, any_person, eligible = self._resolve_person(
            service_ids, employee_id, any_person
        )
        try:
            async with context.with_filler(
                self._next_filler(pack(self._language).check_slots_fillers),
                delay=self._filler_delay(2.5),
            ):
                result = await booking_client.check_slots(
                    company_slug=self._company_slug,
                    service_ids=service_ids,
                    date=date,
                    time=time,
                    employee_id=employee_id,
                    any_person=any_person,
                    eligible_employee_ids=eligible,
                    resursi_ids=self._resources(service_ids),
                )
        except BookingError as exc:
            logger.error("check_slots failed: %s", exc)
            self._last_check_key = None
            return {"success": False, "error": "technical_error", "message": str(exc)}
        if result.get("available"):
            self.booking_interest = {"service_ids": list(service_ids), "date": date, "time": time}
            self._last_check_key = (
                tuple(service_ids),
                employee_id,
                any_person,
                tuple(eligible),
                date,
                time,
            )
            self._last_check_at = time_module.monotonic()
        else:
            self._last_check_key = None
        if result.get("available") and isinstance(result, dict):
            self._add_questions(result, service_ids)
        label = _day_label(date, self._language)
        if label and isinstance(result, dict):
            result["day_label"] = label
        said = spoken_time(time, self._language)
        if said and isinstance(result, dict):
            result["time_spoken"] = said
        return result

    @function_tool
    async def create_booking(
        self,
        context: RunContext,
        service_ids: list[str],
        date: str,
        time: str,
        first_name: str,
        phone: str,
        email: str = "",
        last_name: str = "",
        employee_id: str | None = None,
        any_person: bool = False,
        notes: str = "",
        not_the_stored_customer: bool = False,
        answers: list[str] | None = None,
    ) -> dict:
        """Reserve the appointment, right after check_slots for the same slot.

        Args:
            service_ids: Service ID(s) (more than one only if the company
                allows it).
            date: YYYY-MM-DD.
            time: HH:MM, 24-hour.
            first_name: Caller's first name.
            phone: Phone number for the booking.
            email: The caller's email — or the stored one for a confirmed
                existing customer (always pass it then). Empty only when
                confirmations go by SMS and none was given.
            last_name: Caller's last name, if given.
            employee_id: Staff ID, when any_person is False.
            any_person: True if the caller doesn't mind who.
            notes: Extra note from the caller.
            not_the_stored_customer: True only after the caller said they
                are NOT the existing customer this tool named.
            answers: The caller's answers to the owner's before-booking
                questions for this service, "<question> — <answer>".
        """
        time = self._readback_time(context, date, time)
        if (
            not self._company_data["company"].get("multiple_services_online")
            and len(service_ids) > 1
        ):
            return {
                "success": False,
                "error": "multiple_services_not_supported",
                "message": (
                    "This company only allows one service per online booking. "
                    "Book the first service now and offer to write the rest "
                    "down for the owner, phrased naturally as in the company "
                    "data — don't describe the mechanics to the caller."
                ),
            }

        questions = self.extras.questions_for(service_ids)
        answers = [a for a in (_sanitize_free_text(str(a)) for a in (answers or [])) if a]
        if len(answers) < len(questions):
            return {
                "success": False,
                "error": "questions_not_asked",
                "questions": questions,
                "message": (
                    "The owner needs these answered before booking this service. Ask the "
                    "ones not asked yet, one at a time, then call create_booking again with "
                    "every answer in `answers`."
                ),
            }

        last_name = _sanitize_free_text(last_name)
        notes = " ".join(p for p in (_sanitize_free_text(notes), answers_note(answers)) if p)
        # Spoken numbers arrive as "041 555 123"; the customer record and its
        # matching use E.164, like caller ID.
        phone = normalize_phone(phone) or phone

        existing = None if not_the_stored_customer else await self._existing_customer(phone)
        if existing:
            stored_first = (existing.get("Ime") or "").strip()
            stored_last = (existing.get("Priimek") or "").strip()
            stored_email = (existing.get("Email stranke") or "").strip()
            if stored_email:
                self.private_emails.add(stored_email)
            if not _same_name(stored_first, stored_last, first_name, last_name):
                full = " ".join(p for p in (stored_first, stored_last) if p)
                return {
                    "success": False,
                    "error": "existing_customer",
                    "first_name": stored_first,
                    "last_name": stored_last,
                    "email": stored_email,
                    "message": (
                        f"This phone number belongs to an existing customer, {full}. "
                        f"Ask once, without explaining why: \"Termin vpišem na ime {full}?\" "
                        f"(in English: \"Shall I put it under {full}?\"; otherwise in the call's language). If yes: call create_booking again "
                        "with exactly these first_name, last_name"
                        + (" and email (never read it aloud)" if stored_email else "")
                        + ". If no: call create_booking again with the caller's "
                        "details and not_the_stored_customer=true. The slot check "
                        "still stands; don't mention any lookup."
                    ),
                }
            if not email and stored_email:
                email = stored_email  # same person: keep their address
        elif (
            not email
            and not not_the_stored_customer
            and self._caller_customer
            and phone == self._caller_customer_phone
            and _same_name(
                (self._caller_customer.get("Ime") or "").strip(),
                (self._caller_customer.get("Priimek") or "").strip(),
                first_name,
                last_name,
            )
        ):
            email = (self._caller_customer.get("Email stranke") or "").strip()

        refusal = self._employee_selection_error(service_ids, employee_id, any_person)
        if refusal:
            return refusal

        employee_id, any_person, eligible = self._resolve_person(
            service_ids, employee_id, any_person
        )
        key = (
            tuple(service_ids),
            employee_id,
            any_person,
            tuple(eligible),
            date,
            time,
        )
        check_age = time_module.monotonic() - self._last_check_at
        if self._last_check_key == key and check_age > CHECK_SLOTS_MAX_AGE_SEC:
            logger.info(
                "create_booking: matching check_slots is %.0fs old (max %.0fs) "
                "— forcing a fresh check",
                check_age,
                CHECK_SLOTS_MAX_AGE_SEC,
            )
            self._last_check_key = None
        if self._last_check_key != key:
            return {
                "success": False,
                "error": "must_check_slots_first",
                "message": (
                    "You must call check_slots with these exact same "
                    "parameters right before create_booking (a check older "
                    "than a minute doesn't count). Call check_slots now, then "
                    "retry create_booking — no need to ask the caller "
                    "anything first."
                ),
            }

        self._last_check_key = None  # single use — force a fresh check per booking
        try:
            async with context.with_filler(
                self._next_filler(pack(self._language).create_booking_fillers),
                delay=self._filler_delay(4.5),
            ):
                result = await booking_client.create_booking(
                    company_slug=self._company_slug,
                    service_ids=service_ids,
                    date=date,
                    time=time,
                    first_name=first_name,
                    last_name=last_name,
                    email=email,
                    phone=phone,
                    employee_id=employee_id,
                    any_person=any_person,
                    eligible_employee_ids=eligible,
                    notes=notes,
                    language=self._language,
                    send_email_confirmation=self._email_confirmation,
                    resursi_ids=self._resources(service_ids),
                )
        except BookingTimeoutError as exc:
            logger.error("create_booking timed out (ambiguous outcome): %s", exc)
            self._note_ambiguous_booking(date, time, first_name, last_name)
            return _ambiguous_outcome_result(
                any_person, error="ambiguous_timeout", language=self._language
            )
        except BookingMalformedResponseError as exc:
            logger.error(
                "create_booking got an empty/unparseable response (ambiguous "
                "outcome): %s",
                exc,
            )
            self._note_ambiguous_booking(date, time, first_name, last_name)
            return _ambiguous_outcome_result(
                any_person,
                error="ambiguous_malformed_response",
                language=self._language,
            )
        except BookingError as exc:
            logger.error("create_booking failed: %s", exc)
            return {
                "success": False,
                "error": "technical_error",
                "message": (
                    "The booking call failed. Tell the caller plainly that "
                    "something went wrong, then call check_slots again for "
                    "this slot before trying create_booking again — do not "
                    "retry blindly, the appointment may already exist."
                ),
            }
        logger.info(
            "create_booking outcome: success=%s terminId=%s error=%s",
            result.get("success"),
            result.get("terminId"),
            result.get("error"),
        )
        if result.get("error") == "resurs_taken":
            # The room/bed/device the service needs filled up since the check.
            return {
                "success": False,
                "error": "slot_no_longer_free",
                "message": (
                    "That time has just been taken (the room or equipment this "
                    "service needs is in use). Tell the caller plainly, call "
                    "get_slots for that day again and offer other times — "
                    "booking step 5. Don't mention rooms or equipment unless asked."
                ),
            }
        if result.get("success") and result.get("terminId"):
            self.created_termin_id = result["terminId"]
            self.booked.append(
                {
                    "date": date,
                    "time": time,
                    "service_ids": list(service_ids),
                    "employee": result.get("oseba") or "",
                    "name": " ".join(p for p in (first_name, last_name) if p),
                }
            )
            # A retry after an ambiguous outcome went through cleanly.
            self.owner_followup_reason = None
            if self._on_booked is not None:
                task = asyncio.create_task(
                    self._on_booked(
                        {
                            "terminId": result["terminId"],
                            "service_ids": list(service_ids),
                            "date": date,
                            "time": time,
                            "phone": phone,
                            "email": email,
                            "first_name": first_name,
                            "last_name": last_name,
                            "employee_name": result.get("oseba") or "",
                        }
                    ),
                    name="on_booked",
                )
                self.background_tasks.add(task)
                task.add_done_callback(self.background_tasks.discard)
        # Same label as get_slots/check_slots, for the final confirmation.
        label = _day_label(date, self._language)
        if label and isinstance(result, dict):
            result["day_label"] = label
        said = spoken_time(time, self._language)
        if said and isinstance(result, dict):
            result["time_spoken"] = said
        if isinstance(result, dict) and result.get("success") and not self._email_confirmation:
            result["say_confirmation"] = self._sms_sentence(phone)
            result["say_confirmation_message"] = (
                "Say this sentence once, after the booking summary, as the only mention of the SMS."
            )
        advice = self.extras.advice_for(service_ids)
        if advice and isinstance(result, dict) and result.get("success"):
            result["advice"] = advice
            result["advice_message"] = (
                "After confirming the booking, tell the caller this advice from the business "
                "briefly, in the call's language."
            )
        return result
