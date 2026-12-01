"""Domain-diverse news corpus generator for Fake News Detection training & benchmarking."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


TOPICS = [
    {
        "domain": "Health",
        "subjects": [
            "seasonal flu vaccination guidance",
            "new blood pressure medication trial",
            "municipal drinking water mineral levels",
            "hospital dietary fiber study",
            "antibiotic resistance monitoring program",
            "pediatric sleep duration survey",
            "citrus extract metabolic research",
            "air quality respiratory clinic report",
        ],
        "institutions": [
            "National Health Institute",
            "University Medical Center",
            "Public Epidemiology Board",
            "Regional Hospital Consortium",
            "Department of Preventive Medicine",
        ],
    },
    {
        "domain": "Politics",
        "subjects": [
            "parliamentary digital privacy bill",
            "municipal commuter transit budget",
            "national election audit rules",
            "urban evening traffic ordinance",
            "cross-border trade customs directive",
            "regional infrastructure bond measure",
            "public utility rate oversight review",
            "school curriculum textbook procurement",
        ],
        "institutions": [
            "Parliamentary Oversight Committee",
            "Municipal Planning Council",
            "Electoral Integrity Commission",
            "Department of Transportation",
            "Office of Budget Accountability",
        ],
    },
    {
        "domain": "Science & Tech",
        "subjects": [
            "solid-state battery electrolyte research",
            "5G municipal telecom antenna deployment",
            "smartphone operating system security patch",
            "enterprise VPN encryption advisory",
            "exoplanet atmospheric spectroscopy",
            "electric vehicle charging grid load",
            "open-source software library audit",
            "solar microgrid inverter efficiency",
        ],
        "institutions": [
            "Institute of Materials Engineering",
            "National Cybersecurity Center",
            "Astrophysics Observatory Consortium",
            "Applied Physics Laboratory",
            "Standards and Technology Bureau",
        ],
    },
    {
        "domain": "Finance",
        "subjects": [
            "central bank benchmark interest rate",
            "regional retail bank liquidity ratio",
            "container shipping freight index",
            "automated algorithmic market trading",
            "digital payment settlement framework",
            "pension fund climate disclosure rule",
            "quarterly manufacturing export survey",
            "household inflation relief tax credit",
        ],
        "institutions": [
            "Central Monetary Authority",
            "Financial Market Supervisory Board",
            "Chamber of Commerce Research Desk",
            "Treasury Fiscal Analysis Office",
            "Banking Regulatory Commission",
        ],
    },
    {
        "domain": "Climate",
        "subjects": [
            "mountain watershed spring snowmelt",
            "coastal marsh breakwater restoration",
            "utility-scale wind turbine output",
            "regional forestry prescribed burn plan",
            "upper-atmosphere aircraft contrail study",
            "offshore seismic tsunami buoy network",
            "arctic sea-ice satellite calibration",
            "urban heat island tree canopy survey",
        ],
        "institutions": [
            "Meteorological Research Service",
            "Geological Survey Division",
            "Oceanographic Monitoring Center",
            "National Forestry Agency",
            "Environmental Hydrology Institute",
        ],
    },
    {
        "domain": "Society",
        "subjects": [
            "imported grain food safety inspection",
            "highway bridge structural maintenance",
            "public library digital literacy program",
            "metro contactless fare capping trial",
            "industrial apprenticeship enrollment",
            "school cafeteria nutrition audit",
            "automated intersection traffic camera",
            "historical newspaper digitization archive",
        ],
        "institutions": [
            "Food Standards Inspection Agency",
            "State Highway Engineering Office",
            "Department of Workforce Training",
            "Metropolitan Transit Authority",
            "Public Education Audit Board",
        ],
    },
]

REAL_TITLE_TEMPLATES = [
    "{inst} releases quarterly review on {subj}",
    "Researchers publish new findings examining {subj}",
    "Officials outline updated guidelines for {subj}",
    "Annual audit tracks steady progress in {subj}",
    "Report details data trends behind {subj}",
    "Specialists evaluate long-term impact of {subj}",
    "Panel reviews regulatory updates for {subj}",
    "Survey documents regional shifts in {subj}",
]

REAL_OPENINGS = [
    "According to a peer-reviewed report published Tuesday by the {inst}, analysts evaluated {n_obs} records covering {subj} over a {months}-month period.",
    "Officials at the {inst} released formal documentation on Wednesday summarizing recent measurements related to {subj}.",
    "In a statistical briefing prepared for public review, researchers examined {subj} across {n_sites} participating regional centers.",
    "Data compiled by the {inst} indicates a {pct} percent shift in key benchmarks tied to {subj} compared with the prior baseline.",
    "An independent audit conducted with the {inst} reviewed operational logs and public filings concerning {subj}.",
]

REAL_MIDDLES = [
    "Lead investigators noted that while preliminary metrics appear consistent, longitudinal monitoring remains necessary to account for seasonal variation.",
    "Spokespersons for the agency emphasized that full methodology tables and raw datasets have been indexed in the public registry.",
    "Economists and technical reviewers cautioned that regional differences and sample size constraints limit direct extrapolation across every district.",
    "Committee members scheduled follow-up hearings next quarter to reconcile cost estimates and verify compliance timelines with local stakeholders.",
    "Engineers involved in the assessment reported that calibration checks reduced measurement variance without altering core conclusions.",
]

REAL_CLOSINGS = [
    "\"Transparent verification and reproducible data are essential before updating long-term policy,\" a senior researcher stated in the summary.",
    "Further technical briefings are expected after independent peer reviewers complete sensitivity checks later this year.",
    "No emergency disruptions were reported, and agency coordinators advised residents to consult official bulletins for updates.",
    "Analysts added that updated quarterly figures will clarify whether the modest trend persists through the next fiscal cycle.",
    "Participating institutions confirmed they will publish open-access appendices alongside the main evaluation.",
]

FAKE_TITLE_TEMPLATES = [
    "SHOCKING LEAK: Secret truth behind {subj} EXPOSED!!",
    "BOMBSHELL: Insiders reveal {subj} is a 100% rigged cover-up!",
    "URGENT WARNING: What they don't want you to know about {subj}!",
    "BANNED REPORT: Miracle breakthrough in {subj} suppressed overnight!!",
    "WAKE UP: Hidden agenda behind {subj} catches officials red-handed!",
    "UNBELIEVABLE: Anonymous whistleblower leaks classified {subj} plot!",
    "SHARE BEFORE DELETED: Terrifying danger inside {subj} revealed!",
    "EXCLUSIVE SCANDAL: Mainstream media hides explosive {subj} truth!",
]

FAKE_SUBTLE_TITLE_TEMPLATES = [
    "Unverified memo reportedly exposes hidden changes to {subj}",
    "Anonymous insider claims secret directive alters {subj} nationwide",
    "Viral bulletin alleges officials quietly suspended rules on {subj}",
    "Online sources claim unpublished report overturns {subj} consensus",
]

FAKE_OPENINGS = [
    "An anonymous insider has allegedly leaked a suppressed file proving powerful elites manipulated {subj} behind closed doors while mainstream media refuses to report it!",
    "URGENT! Viral posts circulating on private channels warn citizens that secret directives around {subj} are being hidden from the public starting this week!",
    "Shocking revelations buried in unverified screenshots claim authorities covered up massive failures in {subj} to protect corporate insiders!",
    "Forget everything official agencies told you—a bombshell thread claims {subj} is actually part of a covert scheme with 100% guaranteed consequences!",
    "According to an unverified document shared by anonymous commentators, officials quietly drafted emergency changes to {subj} without any public notice.",
]

FAKE_MIDDLES = [
    "Self-proclaimed whistleblowers offer zero verifiable lab logs or docket numbers, insisting every official registry was altered overnight.",
    "Commentators claim regulatory boards were paid off to scrub critical evidence from public textbooks and silence anyone asking questions.",
    "Viral chain messages urge readers to bypass official advisories and forward the alert to relatives before censorship algorithms erase the post!",
    "Promotional links embedded in the post promise exclusive insider secrets and miracle solutions for anyone registering within the next 15 minutes.",
    "Forum posts rely on cropped screenshots and dramatic claims while accusing independent monitors of participating in a coordinated cover-up.",
]

FAKE_CLOSINGS = [
    "Wake up and share this warning everywhere before it gets deleted from the internet!!",
    "Insiders promise even bigger bombshell arrests by the weekend as panic spreads online.",
    "Readers are urged to click the private sign-up link immediately before authorities shut down the page.",
    "Despite no official confirmation or named sources, viral accounts insist the secret plan takes effect Monday.",
    "Commenters demand immediate boycotts while spreading the unverified rumor across community chat groups.",
]


def build_fake_news_dataset(
    output_path: str | Path | None = None,
    samples_per_class: int = 450,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a balanced, topic-matched REAL vs FAKE news corpus."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    seen_docs: set[str] = set()

    def _generate_class(label: str, target_count: int) -> None:
        attempts = 0
        created = 0
        while created < target_count and attempts < target_count * 10:
            attempts += 1
            topic = TOPICS[attempts % len(TOPICS)]
            subj = rng.choice(topic["subjects"])
            inst = rng.choice(topic["institutions"])
            ctx = {
                "subj": subj,
                "inst": inst,
                "n_obs": rng.choice([420, 850, 1240, 2600, 3900, 5100]),
                "months": rng.choice([6, 12, 18, 24, 36]),
                "n_sites": rng.choice([8, 14, 22, 35]),
                "pct": rng.choice([4, 7, 11, 16, 23, 29]),
            }

            if label == "REAL":
                title = rng.choice(REAL_TITLE_TEMPLATES).format(**ctx)
                s1 = rng.choice(REAL_OPENINGS).format(**ctx)
                s2 = rng.choice(REAL_MIDDLES).format(**ctx)
                s3 = rng.choice(REAL_CLOSINGS).format(**ctx)
            else:
                # 25% subtle pseudo-formal misinformation, 75% sensational/clickbait misinformation
                if rng.random() < 0.25:
                    title = rng.choice(FAKE_SUBTLE_TITLE_TEMPLATES).format(**ctx)
                    s1 = FAKE_OPENINGS[-1].format(**ctx)
                else:
                    title = rng.choice(FAKE_TITLE_TEMPLATES).format(**ctx)
                    s1 = rng.choice(FAKE_OPENINGS[:-1]).format(**ctx)
                s2 = rng.choice(FAKE_MIDDLES).format(**ctx)
                s3 = rng.choice(FAKE_CLOSINGS).format(**ctx)

            structure = rng.random()
            if structure < 0.20:
                text = s1
            elif structure < 0.65:
                text = f"{s1} {s2}"
            else:
                text = f"{s1} {s2} {s3}"

            key = f"{title}||{text}"
            if key in seen_docs:
                continue
            seen_docs.add(key)
            rows.append(
                {
                    "title": title,
                    "text": text,
                    "domain": topic["domain"],
                    "subject": subj,
                    "label": label,
                }
            )
            created += 1

    _generate_class("REAL", samples_per_class)
    _generate_class("FAKE", samples_per_class)

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df
