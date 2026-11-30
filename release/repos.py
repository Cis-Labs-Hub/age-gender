"""Release targets for the age/gender models: one place for every Hub id, used by render_cards.py and publish.py.

Each size ships as two repos that share one backbone (see ../README.md, "Dual-head design"):
  dropin  audeering's exact layout (custom AgeGenderModel class). The id must contain "age-gender":
          localai-org/voice-detect.cpp routes its GGUF converter on that substring.
  auto    stock Wav2Vec2ForSequenceClassification, labels {age, female, male, child}. The id must NOT contain
          "age-gender" / "age_gender", or voice-detect.cpp would send it to the age/gender converter.
"""
ORG = "Cis-Labs"
GITHUB = "https://github.com/Cis-Labs-Hub/age-gender"  # training recipe + eval harness (create before release)
SPACE_ID = "Cis-Labs/voice-age-gender"                 # static in-browser demo (6L auto, int8 ONNX)
COLLECTION_TITLE = "Speaker Age & Gender"
COLLECTION_DESC = "Speaker age and gender estimation from speech, trained only on openly licensed data (Apache-2.0)."

AUDEERING = {
    "24L": "audeering/wav2vec2-large-robust-24-ft-age-gender",
    "6L": "audeering/wav2vec2-large-robust-6-ft-age-gender",
}

REPOS = {
    ("24L", "dropin"): f"{ORG}/wav2vec2-large-robust-24-age-gender",
    ("6L", "dropin"): f"{ORG}/wav2vec2-large-robust-6-age-gender",
    ("24L", "auto"): f"{ORG}/wav2vec2-large-robust-24-age-and-gender",
    ("6L", "auto"): f"{ORG}/wav2vec2-large-robust-6-age-and-gender",
}
# Founder principle (2026-11-30): one public model per task + dataset. Only these targets are uploaded; the others
# stay internal experiments (their cards still render for tests, but no published card links to them).
PUBLISHED = {("24L", "dropin")}
SIZES = ("24L", "6L")
VARIANTS = ("dropin", "auto")


def repo_id(size: str, variant: str) -> str:
    return REPOS[(size, variant)]


def check_names():
    for (size, variant), rid in REPOS.items():
        low = rid.lower()
        routed = "age-gender" in low or "age_gender" in low
        assert rid.startswith(ORG + "/"), rid
        assert routed == (variant == "dropin"), f"{rid}: 'age-gender' substring must be present iff variant is dropin"
        assert ("-24-" in rid) == (size == "24L") and ("-6-" in rid) == (size == "6L"), rid


check_names()
