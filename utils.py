"""Shared helpers used by BOTH the notebook and the app."""
import re

# RULE-BASED: team that handles each category
TEAMS = {"Network": "Network Operations Team", "Hardware": "Desktop Support Team",
         "Software": "Application Support Team", "Account": "Identity & Access Team",
         "Database": "Database Administration Team", "Server": "Server & Infrastructure Team"}

# RULE-BASED: priority keywords, checked from most to least urgent
PRIORITY_RULES = {
    "Critical": ["production", "outage", "everyone", "entire", "all users", "data loss",
                 "breach", "hacked", "ransomware", "smoke", "burning", "corrupted"],
    "High": ["urgent", "not turning on", "crash", "crashes", "crashing", "refused", "down", "unable", "cannot",
             "can't", "locked", "failed", "fails", "error", "team"],
    "Low": ["request", "need a", "please install", "how do i", "would like", "new ", "when possible"],
}

def clean_text(text):
    """Lowercase, remove symbols and extra spaces."""
    text = re.sub(r"[^a-z0-9\s]", " ", str(text).lower())
    return " ".join(text.split())

def get_priority(text):
    """RULE-BASED: first level with a matching whole word/phrase, else Medium."""
    text = str(text).lower()
    for level, words in PRIORITY_RULES.items():
        if any(re.search(r"\b" + re.escape(w.strip()) + r"\b", text) for w in words):
            return level
    return "Medium"
