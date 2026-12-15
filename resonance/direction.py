"""Bounded live direction. Only mixer settings can change, never files or identity."""

import re

from .environment import DEFAULTS, settings

KNOBS = {
    "pitch": "pitch|register",
    "pace": "pace|speed|tempo|rate",
    "color": "brightness|treble",
    "reverb": "reverb|echo|reflections",
    "level": "background(?: noise)?|ambience|room noise",
    "size": "room size",
    "distance": "mic distance|microphone distance",
    "variation": "variation",
    "pause": "pauses?|sentence gap",
}
# Signed amounts in Studio slider units. These describe mix adjustments,
# not changes to the speaker's identity.
CHARACTER = {
    "warm mic|warm microphone": {"mic": "warm"},
    "warmer|darker|warm|less bright": {"color": -15},
    "brighter|crisper|bright|less warm": {"color": 15},
    "deeper|lower pitched|deeper voice": {"pitch": -17, "color": -8},
    "higher|higher pitched": {"pitch": 14},
    "lower": {"pitch": -14},
    "faster|quicker|speed up|speed it up": {"pace": 18},
    "slower|slow down|slow it down|slow your voice down|slow things down": {
        "pace": -18
    },
    "softer|gentler|gentle|calmer|relaxed|more relaxed|more soothing": {
        "color": -11,
        "pace": -13,
        "pitch": -4,
    },
    "more energetic|energetic|livelier|more upbeat|upbeat": {
        "color": 10,
        "pitch": 7,
        "pace": 15,
    },
    "closer|more intimate|intimate": {"distance": -20, "reverb": -12, "color": -10},
    "more distant|farther away|further away": {"distance": 25, "reverb": 12},
    "radio host|radio presenter|radio announcer|late night radio|podcast host": {
        "color": -13,
        "pitch": -10,
        "pace": -8,
        "mic": "warm",
    },
    "narrator|audiobook": {"performance": "measured", "pace": -12, "color": -8},
    "more casual|casual|more conversational|more natural": {
        "performance": "conversation"
    },
    "more measured|more deliberate": {"performance": "measured"},
    "phone call|telephone|phone mic": {"mic": "phone"},
    "clean mic|clean microphone": {"mic": "clean"},
}
ROOMS = {
    "office": "office",
    "cafe": "cafe",
    "coffee shop": "cafe",
    "home": "home",
    "outdoors": "outdoors",
    "construction": "construction",
    "car": "car",
    "kitchen": "kitchen",
    "studio": "studio",
}


def direct(text, current, previous=None, focus=None):
    """Return a complete validated mix or None for a normal conversation turn."""
    t = " ".join(
        re.sub(
            r"[^a-z0-9 ]",
            " ",
            text.lower().replace("é", "e").replace("'", "").replace("’", ""),
        ).split()
    )
    cfg = settings(current)
    if re.search(
        r"\b(dont|don t|do not|never|not|explain|what is|why|how do|how to|my voice|i said|he said|she said)\b",
        t,
    ):
        return None
    t = re.sub(
        r"^(?:(?:hey|okay|ok|please|eh|uh|actually|lets|let s|can you|could you|would you|can we|i want you to|just) )+",
        "",
        t,
    )
    t = t.removesuffix(" please")
    if (previous is not None or focus in KNOBS) and re.fullmatch(
        r"(?:turn |bring |take )?(?:that|it|this) (?:up|down)(?: a (?:bit|little))?", t
    ):
        old = settings(current if previous is None else previous)
        changed = [k for k in KNOBS if old[k] != cfg[k]]
        if focus in KNOBS:
            changed = [focus]
        if len(changed) == 1:
            key = changed[0]
            step = 8 if t.endswith(("bit", "little")) else 15
            cfg[key] = max(0, min(100, cfg[key] + (step if " up" in t else -step)))
            return cfg
    if t in ("undo", "undo that", "undo that change", "go back to the previous voice"):
        return settings(previous) if previous is not None else None
    if t in (
        "reset voice",
        "reset the voice",
        "reset the mix",
        "reset the controls",
        "reset your voice",
    ):
        return DEFAULTS.copy()
    if t in ("dry voice", "turn off the effects", "remove the effects"):
        return {
            **cfg,
            "mic": "clean",
            "environment": "studio",
            "reverb": 0,
            "color": 50,
            "distance": 0,
            "adapt": False,
        }
    if not re.match(
        r"(turn|put|raise|lower|increase|reduce|decrease|set|bring|change|adjust|add|remove|mute|cut|drop|take|switch|enable|disable|make|sound|talk|speak|slow|speed|use|give|move|go|try|a little|a bit|more|less|pitch|pace|faster|slower|warmer|brighter|deeper|higher|softer|calmer|your voice|the voice|your pitch|your pace)\b",
        t,
    ):
        return None
    if re.search(
        r"\b(weather|temperature|sales pitch|baseball|walking pace|music|song|my car|my office|my kitchen|the lights)\b",
        t,
    ):
        return None
    if re.search(
        r"\b(?:make|give|turn|use|put|talk|speak) (?:the |a |your )?(?:story|room warmer|room colder|coffee|soup|tea|pizza|food|shower|light|dinner|car faster|computer|video|tv|screen|it home)\b",
        t,
    ):
        return None
    recognized = False
    t = (
        re.sub(
            r"\b(up|down) (?:lets )?(?=(?:the )?(?:pitch|pace|speed|reverb|background)\b)",
            r"\1 and ",
            t,
        )
        if re.search(
            r"\b(?:pitch|pace|speed|reverb|background) (?:up|down) (?:the )?(?:pitch|pace|speed|reverb|background)\b",
            t,
        )
        else t
    )
    parts = re.split(
        r"\b(?:and|then|but|also|plus)\b|(?<= up) (?=turn )|(?<= down) (?=turn )", t
    )
    for clause in parts:
        factor = (
            0.5
            if re.search(r"\b(bit|little|slightly|touch)\b", clause)
            else 2
            if re.search(r"\b(lot|way|much|really)\b", clause)
            else 1
        )

        def adjust(key, step, factor=factor):
            cfg[key] = max(0, min(100, cfg[key] + round(step * factor)))

        if re.search(r"\b(adapt|adaptation|noise adaptation)\b", clause):
            cfg["adapt"] = not re.search(r"\b(off|disable|remove)\b", clause)
            recognized = True
            continue
        if re.search(
            r"\b(mute|remove|off|no|cut)\b.*\b(background|room noise|ambience)\b|\b(background|ambience|room noise) off\b",
            clause,
        ):
            cfg["environment"] = "studio"
            recognized = True
            continue
        if re.search(
            r"\b(room|background|environment|sound like|sounds like|put me in|put us in|switch to|ambience)\b",
            clause,
        ):
            for word, room in ROOMS.items():
                if re.search(r"\b" + word + r"\b", clause):
                    cfg["environment"] = room
                    if not cfg["level"]:
                        cfg["level"] = 22
                    recognized = True
                    break
        matched = False
        for k, pattern in KNOBS.items():
            if not re.search(r"\b(?:" + pattern + r")\b", clause):
                continue
            number = re.search(r"\b(?:to|at) (\d{1,3})\b", clause)
            if number:
                cfg[k] = min(100, int(number[1]))
            elif re.search(r"\b(off|remove|zero|no)\b", clause):
                cfg[k] = 0
            elif re.search(
                r"\b(up|raise|higher|increase|more|faster|add|longer|louder|boost)\b",
                clause,
            ):
                adjust(k, 15)
            elif re.search(
                r"\b(down|lower|reduce|less|decrease|slower|drop|cut|shorter|quieter)\b",
                clause,
            ):
                adjust(k, -15)
            else:
                continue
            matched = recognized = True
        if matched:
            continue
        for pattern, delta in CHARACTER.items():
            if re.search(r"\b(?:" + pattern + r")\b", clause):
                for k, v in delta.items():
                    if isinstance(v, str):
                        cfg[k] = v
                    else:
                        adjust(k, v)
                recognized = True
                break
    return settings(cfg) if recognized else None


# The chat model can select acoustic traits, never executable actions or filenames.
STYLES = {
    "gentle": "gentler",
    "energetic": "energetic",
    "intimate": "more intimate",
    "authoritative": "deeper and more measured",
    "crisp": "crisper",
    "conversational": "more conversational",
}


def interpret(text, current, brain, endpoint):
    """Reserve structured inference for explicit voice descriptions, never ordinary turns."""
    import json
    from urllib.request import Request, urlopen

    if not re.search(
        r"\b(?:make (?:your voice|the voice|it) sound|sound more like|speak like|talk like|give (?:the|your) voice|make (?:the|your) voice|change (?:the|your) voice)\b",
        text,
        re.IGNORECASE,
    ) or re.search(
        r"\b(?:don['’]?t|never|not|stop|explain|why|how do|how to)\b",
        text,
        re.IGNORECASE,
    ):
        return None
    prompt = "Choose the best voice style for this situation. Options: gentle (soft, slow, comforting), energetic (fast, exciting, animated), intimate (warm and close), authoritative (low and steady), crisp (clear and precise), conversational (friendly, natural), neutral. Respond with one word."
    data = {
        "model": brain,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": text},
        ],
        "options": {"num_predict": 8, "temperature": 0, "num_ctx": 2048},
    }
    try:
        with urlopen(
            Request(
                endpoint + "chat",
                json.dumps(data).encode(),
                {"Content-Type": "application/json"},
            ),
            timeout=6,
        ) as response:
            style = json.load(response)["message"]["content"]
        instruction = (
            STYLES.get(style.strip().lower().rstrip("."))
            if isinstance(style, str)
            else None
        )
        return direct("Make it " + instruction, current) if instruction else None
    except (OSError, KeyError, TypeError, ValueError):
        return None


# Explicitly labelled synthetic presets. Never infer gender from a user's audio.
GROUPS = {
    "male": (
        "Theo",
        "Ravi",
        "Ellis",
        "Leon",
        "Finn",
        "Otis",
        "Wes",
        "Max",
        "Sol",
        "Ray",
        "Amir",
        "Hugo",
    ),
    "female": (
        "June",
        "Iris",
        "Bea",
        "Zoe",
        "Nora",
        "Ada",
        "Vera",
        "Mae",
        "Jules",
        "Kit",
        "Cleo",
        "Skye",
        "Mira",
    ),
    "neutral": ("Eden",),
}


def voice_request(message, names, current):
    """Return a requested library name. Ordinary questions stay in chat."""
    text = " ".join(
        re.sub(
            r"[^a-z0-9 ]", " ", message.lower().replace("’", "").replace("'", "")
        ).split()
    )
    if re.search(
        r"\b(dont|don t|do not|never|not|explain|how do|how to|what makes|why|tell me about|she said|he said)\b",
        text,
    ):
        return None
    text = re.sub(
        r"^(?:(?:hey|okay|ok|uh|um|like|please|well|yeah|so|actually|lets|can you|could you|would you|can we|will you|just|i want you to|i want|i would like|id like|let me hear) )+",
        "",
        text,
    )
    if re.match(r"^(?:what|when|how|where|who|is|are|did|does|tell|can a)\b", text):
        return None
    intent = re.match(
        r"^(?:switch|make|change|swap|give|use|sound|speak|try|go|turn|pick|choose|another|different|next|new|be|to hear|to try|to sound|talk|put|do|a |an |more |male|female|masculine|feminine|neutral|mans voice|womans voice)",
        text,
    )
    if not intent or re.search(
        r"\b(?:story about|about a|lyrics|quote|weather|song|movie|sounds like a|conversation about)\b",
        text,
    ):
        return None
    if re.search(
        r"\b(?:turn into|switch to|change to|speak as|use|try|give me|sound like|talk like|change (?:it|this|your voice|the voice) (?:to|into))\b",
        text,
    ):
        for name in names:
            if re.search(
                r"\b(?:to|into|as|use|try|like|me) (?:the voice of )?"
                + re.escape(name.casefold())
                + r"(?:s voice| voice)?(?: please| instead)?(?:$| and )",
                text,
            ):
                return name
    genders = re.findall(
        r"\b(woman|womans|women|womens|female|feminine|lady|ladys|girl|girls|man|mans|men|mens|guy|guys|male|masculine|androgynous|gender neutral|neutral|nonbinary)\b",
        text,
    )
    if not genders and re.search(
        r"\b(?:hear|try|use) (her|him) (?:instead|talk|speak)", text
    ):
        genders = ["woman" if " her " in text else "man"]
    if genders and (
        re.search(
            r"\b(?:voice|voices|sound|speak|switch|talk|change|swap|try|male|female|masculine|feminine|androgynous|gender neutral|neutral|nonbinary)\b",
            text,
        )
        or re.search(r"(?:man|woman|guy)(?: instead| please)?$", text)
    ):
        tag = genders[-1]
        kind = (
            "male"
            if tag in ("man", "mans", "men", "mens", "male", "guy", "guys", "masculine")
            else "neutral"
            if tag in ("androgynous", "gender neutral", "neutral", "nonbinary")
            else "female"
        )
        pool = GROUPS[kind]
        if re.search(r"\b(older|senior|elderly)\b", text) and kind != "neutral":
            pool = ("Ellis", "Max") if kind == "male" else ("Nora", "Ada")
        elif re.search(r"\b(young|younger)\b", text) and kind != "neutral":
            pool = ("Leon", "Finn") if kind == "male" else ("Jules", "Kit")
    elif re.search(
        r"\b(next voice|different voice|another voice|another one|different one|next speaker|another speaker|next one|switch voices)\b",
        text,
    ):
        pool = next(
            (p for p in GROUPS.values() if current in p and len(p) > 1), GROUPS["male"]
        )
    else:
        return None
    return pool[(pool.index(current) + 1) % len(pool)] if current in pool else pool[0]


def control_request(message):
    t = message.lower().replace("’", "").replace("'", "")
    return bool(
        re.search(
            r"\b(?:change|switch|swap|turn|make|give|use|try|sound|speak|talk|set|raise|lower|increase|decrease|adjust|reset|mute|undo|go back)\b",
            t,
        )
        and re.search(
            r"\b(?:voice|voices|speaker|pitch|pace|reverb|background|switch to|switch back|sound like|sound more|talk like|speak like|undo|go back to|turn (?:it|this|that) (?:up|down))\b",
            t,
        )
        and not re.search(r"\b(?:how do|why|explain|what makes|how to)\b", t)
    )
