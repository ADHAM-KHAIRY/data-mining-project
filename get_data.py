"""Downloads the three datasets and saves them as CSV files in data/.

Run once:   python get_data.py
"""
import email
import io
import os
import tarfile
import urllib.request
import zipfile
from email import policy

import pandas as pd

os.makedirs("data", exist_ok=True)


def fetch(url):
    print("downloading", url)
    return io.BytesIO(urllib.request.urlopen(url).read())


# ---------- 1) Spam e-mails (SpamAssassin public corpus) ----------
def email_to_text(raw_bytes):
    """Turn one raw e-mail file into 'subject + body' text."""
    msg = email.message_from_bytes(raw_bytes, policy=policy.default)
    body = msg.get_body(preferencelist=("plain", "html"))
    try:
        text = body.get_content() if body else ""
    except Exception:  # broken encoding in a few old e-mails
        text = (body.get_payload(decode=True) or b"").decode("latin-1", errors="ignore")
    return f"{msg.get('subject', '')}\n{text}"


base = "https://spamassassin.apache.org/old/publiccorpus/"
folders = {
    "20021010_easy_ham.tar.bz2": "ham",
    "20021010_hard_ham.tar.bz2": "ham",
    "20021010_spam.tar.bz2": "spam",
}

rows = []
for file_name, label in folders.items():
    archive = tarfile.open(fileobj=fetch(base + file_name), mode="r:bz2")
    for member in archive:
        if not member.isfile():
            continue
        raw = archive.extractfile(member).read()
        if raw.startswith(b"mv "):  # an index file, not an e-mail
            continue
        rows.append({"text": email_to_text(raw), "label": label})

pd.DataFrame(rows).to_csv("data/emails.csv", index=False)
print("saved data/emails.csv:", len(rows), "e-mails")

# ---------- 2) Energy consumption (UCI Appliances Energy Prediction) ----------
url = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
with zipfile.ZipFile(fetch(url)) as z:
    energy = pd.read_csv(z.open("energydata_complete.csv"))
energy.to_csv("data/energy.csv", index=False)
print("saved data/energy.csv:", len(energy), "rows")

# ---------- 3) Market baskets (UCI Online Retail) ----------
url = "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
with zipfile.ZipFile(fetch(url)) as z:
    retail = pd.read_excel(z.open("Online Retail.xlsx"))
retail.to_csv("data/online_retail.csv", index=False)
print("saved data/online_retail.csv:", len(retail), "rows")
