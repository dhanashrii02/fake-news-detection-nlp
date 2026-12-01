"""Shared sample news articles and CSV batch samples for VeritasNLP UIs."""

from __future__ import annotations

SAMPLE_PRESETS = [
    {
        "id": "fake-health",
        "name": "Clickbait Health Miracle (Fake)",
        "category": "Health Misinformation",
        "title": "SHOCKING: Big Pharma hides 3-ingredient kitchen tonic that melts arterial plaque overnight!",
        "text": (
            "Whistleblowers inside a major medical cartel have finally leaked the suppressed formula they "
            "don't want you to know about—mixing lemon peel, baking soda, and crushed cloves supposedly "
            "clears blocked arteries in 48 hours 100% guaranteed! Insiders say executives earn trillions "
            "keeping patients sick and paid off regulatory boards to ban this miracle remedy. Wake up and "
            "share before deleted!"
        ),
    },
    {
        "id": "fake-subtle",
        "name": "Pseudo-Formal Policy Hoax (Subtle Fake)",
        "category": "Civic Rumor",
        "title": "Unpublished policy memo reportedly recommends mandatory curfew for urban commuters",
        "text": (
            "According to an unverified document shared by anonymous commentators, municipal planners have "
            "quietly drafted an emergency curfew restricting private vehicle travel after 8 p.m. starting "
            "next month. Commentators circulating the screenshot claim officials intentionally omitted the "
            "proposal from public council agendas to prevent commuter protests."
        ),
    },
    {
        "id": "real-science",
        "name": "Peer-Reviewed Energy Report (Real)",
        "category": "Science & Tech",
        "title": "Materials scientists demonstrate solid-state electrolyte stability at room temperature",
        "text": (
            "Researchers at two collaborating universities reported a ceramic-polymer composite separator "
            "that maintained 89 percent capacity retention after 900 charge-discharge cycles in laboratory "
            "cells, according to a study published in a peer-reviewed materials journal. While the prototype "
            "metrics are promising, battery manufacturing specialists noted that scaling thin ceramic layers "
            "to automotive production speeds remains an engineering challenge."
        ),
    },
    {
        "id": "real-finance",
        "name": "Central Bank Policy Brief (Real)",
        "category": "Finance & Markets",
        "title": "Central bank holds benchmark rate steady amid cooling services inflation",
        "text": (
            "Monetary policymakers voted unanimously on Wednesday to keep the overnight policy rate "
            "unchanged at 4.75 percent, citing gradual moderation in core services prices and softer "
            "hiring momentum. Bond yields dipped three basis points following the statement, as economists "
            "noted the central bank avoided committing to a fixed timeline for future rate reductions."
        ),
    },
]
