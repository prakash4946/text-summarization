"""Synthetic document generation for extractive summarisation.

Each document is about one topic: a few *core* sentences carry the main
facts (and form the reference summary), plus distractor sentences from
other topics and generic filler.  This is a controlled synthetic setup
for comparing algorithms and ROUGE implementations, not real news text.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

TOPICS: dict[str, dict] = {
    "solar": {
        "core": [
            "Solar panels convert sunlight into electricity for homes and businesses.",
            "The cost of solar panels has fallen sharply over the past decade.",
            "Solar farms now supply a growing share of electricity in sunny regions.",
            "Battery storage helps solar power remain available after sunset.",
            "Engineers are improving solar cell efficiency with new materials.",
            "Governments offer incentives to encourage rooftop solar installation.",
        ],
        "detail": [
            "Installers said rooftop systems typically take two days to fit.",
            "A local homeowner described lower monthly electricity bills.",
            "The report mentioned panel warranties lasting twenty five years.",
        ],
    },
    "ocean": {
        "core": [
            "Ocean currents transport warm water from the equator toward the poles.",
            "Rising ocean temperatures threaten coral reefs and marine species.",
            "Scientists monitor ocean acidity caused by absorbed carbon dioxide.",
            "Coastal cities face flooding as ocean levels continue to rise.",
            "Fisheries depend on healthy ocean ecosystems for their catches.",
            "New satellites track ocean surface temperatures around the globe.",
        ],
        "detail": [
            "Divers photographed colourful fish near the reef last week.",
            "A fishing boat returned to harbour early on Tuesday morning.",
            "The museum exhibit included a model of a deep sea trench.",
        ],
    },
    "rail": {
        "core": [
            "High speed rail connects major cities with frequent fast trains.",
            "Rail travel produces fewer emissions per passenger than flying.",
            "New rail lines require years of planning and construction work.",
            "Modern trains use electric motors powered by overhead wires.",
            "Rail operators are adding services to meet passenger demand.",
            "Station upgrades improve accessibility for rail passengers.",
        ],
        "detail": [
            "A passenger bought coffee from the station kiosk before boarding.",
            "The timetable poster listed departures every thirty minutes.",
            "Workers painted the platform benches bright green this spring.",
        ],
    },
    "vaccine": {
        "core": [
            "Vaccines train the immune system to recognise harmful pathogens.",
            "Clinical trials test vaccine safety and effectiveness in volunteers.",
            "Public health campaigns encourage vaccination against seasonal flu.",
            "Cold storage keeps vaccines potent during transport to clinics.",
            "Researchers are developing vaccines for malaria and dengue fever.",
            "High vaccination coverage protects vulnerable people in a community.",
        ],
        "detail": [
            "The clinic waiting room had posters about hand washing.",
            "A nurse checked the appointment list at the front desk.",
            "Volunteers received a small sticker after their visit.",
        ],
    },
}

_FILLER = [
    "The committee published its annual report on Monday morning.",
    "Local residents attended a meeting at the community hall.",
    "Officials said further details would be announced next week.",
    "The survey collected responses from several hundred households.",
]


@dataclass
class Document:
    topic: str
    sentences: list[str]
    reference_summary: str
    core_indices: list[int]


def generate_documents(n: int = 60, seed: int = 7) -> list[Document]:
    """Generate documents with 3 core sentences among distractors/filler."""
    rng = random.Random(seed)
    topics = list(TOPICS)
    docs: list[Document] = []
    for _ in range(n):
        topic = rng.choice(topics)
        core = rng.sample(TOPICS[topic]["core"], 3)
        others = [t for t in topics if t != topic]
        distractors = []
        for other in rng.sample(others, 2):
            distractors.append(rng.choice(TOPICS[other]["core"]))
        detail = rng.sample(TOPICS[topic]["detail"], 2)
        filler = rng.sample(_FILLER, 2)
        sentences = core + distractors + detail + filler
        order = list(range(len(sentences)))
        rng.shuffle(order)
        shuffled = [sentences[i] for i in order]
        core_idx = sorted(order.index(i) for i in range(3))
        docs.append(Document(topic=topic, sentences=shuffled,
                             reference_summary=" ".join(core),
                             core_indices=core_idx))
    return docs
