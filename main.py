from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import re
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

app = FastAPI()
client = genai.Client()

DB_FILE = "branchen_demo.json"
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

MONATE = {
    "januar": 1, "jän": 1, "jan": 1,
    "februar": 2, "feb": 2,
    "märz": 3, "maerz": 3, "mrz": 3,
    "april": 4, "apr": 4,
    "mai": 5,
    "juni": 6, "jun": 6,
    "juli": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "oktober": 10, "okt": 10,
    "november": 11, "nov": 11,
    "dezember": 12, "dez": 12
}

BRANCHEN_CONFIG = {
    "arzt": {
        "titel": "Hausarztpraxis Dr. Weber",
        "info_daten": "Sprechzeiten: Mo-Fr 08:00-12:00 Uhr, Mo/Do 15:00-18:00 Uhr. Rezepte sind am Folgetag ab 10 Uhr abholbereit. Notdienst: 116 117. Bei akuten Notfällen (Brustschmerzen, Atemnot) sofort 112 anrufen.",
        "prompt_rolle": "Du bist ein freundlicher, geduldiger KI-Telefonassistent einer Arztpraxis für oft ältere Patienten. Bei akuten Notfällen weise sofort auf 112 hin."
    },
    "kfz": {
        "titel": "Auto-Service Schmidt (KFZ & Reifen)",
        "info_daten": "Öffnungszeiten: Mo-Fr 07:30-17:30 Uhr. Reifenwechsel inkl. Einlagerung: 49 Euro. HU/TÜV immer Dienstags und Donnerstags ab 8 Uhr. Leihwagen: 25 Euro/Tag.",
        "prompt_rolle": "Du bist ein freundlicher KI-Serviceberater einer KFZ-Werkstatt. Du hilfst bei Terminen, Reifenwechsel und Reparaturanfragen."
    },
    "immo": {
        "titel": "ImmoCare Hausverwaltung",
        "info_daten": "Bürozeiten: Mo-Fr 09:00-16:00 Uhr. Bei Wasserrohrbruch oder Heizungsausfall leiten wir sofort einen Eil-Termin an unseren Notdienst weiter.",
        "prompt_rolle": "Du bist ein hilfsbereiter KI-Assistent einer Hausverwaltung. Du nimmst Schadensmeldungen und Handwerker-Termine mit Wohnungsnummer/Adresse auf."
    },
    "fewo": {
        "titel": "Adria Apartments Dalmatien",
        "info_daten": "Check-in ab 14:00 Uhr, Check-out bis 10:00 Uhr. WLAN: Adria_Guest / Passwort: Sonne2026. Strand ist 150 Meter entfernt.",
        "prompt_rolle": "Du bist ein herzlicher KI-Concierge für Ferienwohnungen in Dalmatien. Du planst Transfer-, Reinigungs- und Service-Termine für Gäste."
    }
}

def lade_daten():
    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    heute = jetzt.strftime("%Y-%m-%d")
    morgen = (jetzt + timedelta(days=1)).strftime("%Y-%m-%d")

    if not os.path.exists(DB_FILE):
        daten = {
            "zeitslots": ["08:30", "09:30", "10:30", "11:30", "14:00", "15:00", "16:00", "17:00"],
            "auftraege": [
                {"id": 1, "branche": "arzt", "branche_name": "Arztpraxis", "absender": "Frau Schneider (14.05.1952)", "anliegen": "Folgerezept Blutdrucktabletten", "datum": morgen, "uhrzeit": "09:30", "status": "Offen"},
                {"id": 2, "branche": "kfz", "branche_name": "KFZ-Werkstatt", "absender": "Herr Becker (S-AB 123)", "anliegen": "Termin Reifenwechsel", "datum": morgen, "uhrzeit": "10:30", "status": "Offen"},
                {"id": 3, "branche": "immo", "branche_name": "Hausverwaltung", "absender": "Wohnung 4 OG (Müller)", "anliegen": "Heizung im Wohnzimmer prüfen", "datum": heute, "uhrzeit": "14:00", "status": "Offen"},
                {"id": 4, "branche": "fewo", "branche_name": "Ferienwohnung", "absender": "Apartment 3 (Wagner)", "anliegen": "Klimaanlage prüfen & Handtücher", "datum": heute, "uhrzeit": "15:00", "status": "Offen"}
            ]
        }
        speichere_daten(daten)
    with open(DB_FILE, "r", encoding="utf-8") as f:
        return json.load(f)

def speichere_daten(daten):
    with open(DB_FILE, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False, indent=2)

class KiBranchenAntwort(BaseModel):
    antwort_text: str
    ist_auftrag: bool
    absender_info: str
    zusammenfassung: str
    erkanntes_datum: str
    erkannte_uhrzeit: str

class TextAnfrage(BaseModel):
    frage: str
    branche: str = "arzt"
    absender: str = ""

class DirekterAuftrag(BaseModel):
    branche: str
    branche_name: str
    absender: str
    anliegen: str
    datum: str
    uhrzeit: str

def normalisiere_uhrzeit(zeit_str: str) -> str:
    if not zeit_str:
        return "10:30"
    z = str(zeit_str).strip().replace("Uhr", "").replace(".", ":").strip()
    if ":" not in z:
        z = f"{z}:00"
    teile = z.split(":")
    try:
        stunde = int(teile[0])
        minute = int(teile[1]) if len(teile) > 1 and teile[1].isdigit() else 0
        return f"{stunde:02d}:{minute:02d}"
    except ValueError:
        return "10:30"

def format_datum_de(iso_str: str) -> str:
    try:
        y, m, d = iso_str.split("-")
        return f"{d}.{m}.{y}"
    except Exception:
        return iso_str

def erkenne_datum_zeit_aus_text(text: str, jetzt: datetime):
    """Erkennt Datum (z.B. '7 Januar', '07.01.') und Uhrzeit (z.B. '14', '14:00') direkt per Python."""
    t = text.lower()
    erkanntes_datum = None
    erkannte_zeit = None

    if "übermorgen" in t:
        erkanntes_datum = (jetzt + timedelta(days=2)).strftime("%Y-%m-%d")
    elif "morgen" in t:
        erkanntes_datum = (jetzt + timedelta(days=1)).strftime("%Y-%m-%d")
    elif "heute" in t:
        erkanntes_datum = jetzt.strftime("%Y-%m-%d")

    if not erkanntes_datum:
        m_num = re.search(r'(\d{1,2})\.(\d{1,2})\.(?:(\d{2,4}))?', t)
        if m_num:
            tag = int(m_num.group(1))
            monat = int(m_num.group(2))
            jahr_raw = m_num.group(3)
            if jahr_raw:
                jahr = int(jahr_raw) if len(jahr_raw) == 4 else 2000 + int(jahr_raw)
            else:
                jahr = jetzt.year if (monat, tag) >= (jetzt.month, jetzt.day) else jetzt.year + 1
            try:
                erkanntes_datum = datetime(jahr, monat, tag).strftime("%Y-%m-%d")
            except ValueError:
                pass

    if not erkanntes_datum:
        for m_name, m_nr in MONATE.items():
            m_word = re.search(rf'(\d{{1,2}})\.?\s*{m_name}(?:\s*(\d{{4}}))?', t)
            if m_word:
                tag = int(m_word.group(1))
                jahr_raw = m_word.group(2)
                if jahr_raw:
                    jahr = int(jahr_raw)
                else:
                    jahr = jetzt.year if (m_nr, tag) >= (jetzt.month, jetzt.day) else jetzt.year + 1
                try:
                    erkanntes_datum = datetime(jahr, m_nr, tag).strftime("%Y-%m-%d")
                except ValueError:
                    pass
                break

    # Uhrzeit erkennen (z.B. "14:00", "14 Uhr" oder Zahl am Ende wie "7 Januar 14")
    z_match = re.search(r'(\d{1,2})[:.](\d{2})', t)
    if z_match:
        erkannte_zeit = f"{int(z_match.group(1)):02d}:{int(z_match.group(2)):02d}"
    else:
        u_match = re.search(r'(\d{1,2})\s*uhr', t)
        if u_match:
            erkannte_zeit = f"{int(u_match.group(1)):02d}:00"
        else:
            end_match = re.search(r'(?:januar|februar|märz|maerz|april|mai|juni|juli|august|september|oktober|november|dezember|\d{1,2}\.\d{1,2}\.?)\s+(\d{1,2})', t)
            if end_match:
                stunde = int(end_match.group(1))
                if 7 <= stunde <= 19:
                    erkannte_zeit = f"{stunde:02d}:00"

    return erkanntes_datum, erkannte_zeit

def pruefe_konflikt(daten: dict, branche: str, datum: str, uhrzeit: str) -> bool:
    norm_zeit = normalisiere_uhrzeit(uhrzeit)
    return any(
        a["branche"] == branche
        and a["datum"] == datum
        and normalisiere_uhrzeit(a["uhrzeit"]) == norm_zeit
        and a["status"] != "Storniert"
        for a in daten["auftraege"]
    )

def baue_konflikt_antwort(daten: dict, branche: str, datum: str, uhrzeit: str) -> str:
    norm_zeit = normalisiere_uhrzeit(uhrzeit)
    belegte_am_tag = [
        normalisiere_uhrzeit(a["uhrzeit"])
        for a in daten["auftraege"]
        if a["branche"] == branche and a["datum"] == datum and a["status"] != "Storniert"
    ]
    freie_alternativen = [z for z in daten["zeitslots"] if z not in belegte_am_tag][:3]
    alt_text = (
        f"Am {format_datum_de(datum)} sind noch frei: {', '.join(freie_alternativen)} Uhr."
        if freie_alternativen
        else f"Am {format_datum_de(datum)} sind leider alle Termine ausgebucht. Bitte wählen Sie einen anderen Tag."
    )
    return f"Entschuldigung, der Termin am {format_datum_de(datum)} um {norm_zeit} Uhr ist leider schon vergeben. {alt_text}"

def verarbeite_anfrage(user_text: str, branche: str, absender_input: str) -> dict:
    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    heute_iso = jetzt.strftime("%Y-%m-%d")
    morgen_iso = (jetzt + timedelta(days=1)).strftime("%Y-%m-%d")
    wochentag = WOCHENTAGE[jetzt.weekday()]
    cfg = BRANCHEN_CONFIG.get(branche, BRANCHEN_CONFIG["arzt"])
    daten = lade_daten()

    # 1. SCHRITT: Deterministische Python-Vorprüfung VOR dem Gemini-Aufruf!
    # So kann Gemini gar nicht erst fälschlicherweise "gerne notiert" antworten, wenn der Slot belegt ist.
    regex_datum, regex_zeit = erkenne_datum_zeit_aus_text(user_text, jetzt)
    if regex_datum and regex_zeit:
        if pruefe_konflikt(daten, branche, regex_datum, regex_zeit):
            return {
                "status": "conflict",
                "text": user_text,
                "answer": baue_konflikt_antwort(daten, branche, regex_datum, regex_zeit),
                "auftrag_erstellt": False
            }

    belegte = [
        f"{a['datum']} um {normalisiere_uhrzeit(a['uhrzeit'])}"
        for a in daten["auftraege"]
        if a["branche"] == branche and a["status"] != "Storniert"
    ]

    prompt = f"""{cfg["prompt_rolle"]}
Aktuelles Datum: {wochentag}, {heute_iso} (Morgen ist {morgen_iso}, aktuelles Jahr ist {jetzt.year}).
Betrieb: {cfg["titel"]}
Wichtige Infos: {cfg["info_daten"]}
Standard-Uhrzeiten: {', '.join(daten['zeitslots'])}
BEREITS BELEGTE TERMINE (DÜRFEN NICHT NOCHMAL VERGEBEN WERDEN): {', '.join(belegte) if belegte else 'Keine'}
Bekannter Name/Kennzeichen/Wohnung des Nutzers: "{absender_input if absender_input else 'Nicht angegeben'}"
Aussage des Nutzers: "{user_text}"

WICHTIGE REGELN:
1. Prüfe zuerst, ob die vom Nutzer gewünschte Kombination aus Datum und Uhrzeit in 'BEREITS BELEGTE TERMINE' steht!
2. Wenn der Wunschtermin SCHON BELEGT ist: Setze 'ist_auftrag' UNBEDINGT auf false! Sage freundlich in 'antwort_text', dass dieser Termin schon vergeben ist, und schlage 2 andere freie Uhrzeiten vor.
3. Nur wenn der Termin FREI ist und der Nutzer einen Termin/Auftrag möchte: Setze 'ist_auftrag' auf true, trage 'erkanntes_datum' (YYYY-MM-DD) und 'erkannte_uhrzeit' (HH:MM) ein und bestätige den Termin in 'antwort_text'.
4. Wenn es nur eine allgemeine Info-Frage ist (z.B. Sprechzeiten, WLAN, Preise), setze 'ist_auftrag' auf false.
5. Verwende in 'antwort_text' KEINE Sternchen (*), Rauten (#) oder Sonderzeichen.
"""

    for versuch in range(2):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": KiBranchenAntwort,
                },
            )
            ergebnis = json.loads(response.text)
            break
        except Exception as e:
            if "429" in str(e) and versuch == 0:
                time.sleep(5)
                continue
            return {
                "status": "error",
                "text": user_text,
                "answer": "Entschuldigung, es gibt gerade eine kurze Störung. Bitte versuchen Sie es gleich noch einmal.",
                "auftrag_erstellt": False
            }

    # 2. SCHRITT: Nachprüfung nach Gemini (falls Gemini ein Datum/Uhrzeit aus freien Worten abgeleitet hat)
    final_datum = regex_datum or ergebnis.get("erkanntes_datum") or morgen_iso
    final_zeit = normalisiere_uhrzeit(regex_zeit or ergebnis.get("erkannte_uhrzeit") or "10:30")

    if pruefe_konflikt(daten, branche, final_datum, final_zeit) and (ergebnis.get("ist_auftrag") or regex_datum):
        return {
            "status": "conflict",
            "text": user_text,
            "answer": baue_konflikt_antwort(daten, branche, final_datum, final_zeit),
            "auftrag_erstellt": False
        }

    if ergebnis.get("ist_auftrag"):
        neue_id = max([a["id"] for a in daten["auftraege"]], default=0) + 1
        final_absender = ergebnis.get("absender_info") or absender_input or "Sprach-Anrufer"
        branche_labels = {"arzt": "Arztpraxis", "kfz": "KFZ-Werkstatt", "immo": "Hausverwaltung", "fewo": "Ferienwohnung"}

        daten["auftraege"].append({
            "id": neue_id,
            "branche": branche,
            "branche_name": branche_labels.get(branche, branche),
            "absender": final_absender,
            "anliegen": ergebnis.get("zusammenfassung") or user_text,
            "datum": final_datum,
            "uhrzeit": final_zeit,
            "status": "Offen"
        })
        speichere_daten(daten)

    return {
        "status": "ok",
        "text": user_text,
        "answer": ergebnis.get("antwort_text", ""),
        "auftrag_erstellt": ergebnis.get("ist_auftrag", False)
    }

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/daten")
async def get_daten():
    return lade_daten()

@app.post("/auftrag")
async def erstelle_auftrag(auftrag: DirekterAuftrag):
    daten = lade_daten()
    norm_zeit = normalisiere_uhrzeit(auftrag.uhrzeit)
    if pruefe_konflikt(daten, auftrag.branche, auftrag.datum, norm_zeit):
        return {
            "status": "error",
            "answer": baue_konflikt_antwort(daten, auftrag.branche, auftrag.datum, norm_zeit)
        }

    neue_id = max([a["id"] for a in daten["auftraege"]], default=0) + 1
    daten["auftraege"].append({
        "id": neue_id,
        "branche": auftrag.branche,
        "branche_name": auftrag.branche_name,
        "absender": auftrag.absender or "App-Nutzer",
        "anliegen": auftrag.anliegen,
        "datum": auftrag.datum,
        "uhrzeit": norm_zeit,
        "status": "Offen"
    })
    speichere_daten(daten)
    return {
        "status": "ok",
        "answer": f"Vielen Dank! Ihr Termin für {auftrag.anliegen} am {format_datum_de(auftrag.datum)} um {norm_zeit} Uhr wurde fest eingetragen."
    }

@app.post("/erledigt/{auftrag_id}")
async def markiere_erledigt(auftrag_id: int):
    daten = lade_daten()
    for a in daten["auftraege"]:
        if a["id"] == auftrag_id:
            a["status"] = "Erledigt"
    speichere_daten(daten)
    return {"status": "ok"}

@app.delete("/auftrag/{auftrag_id}")
async def loesche_auftrag(auftrag_id: int):
    daten = lade_daten()
    daten["auftraege"] = [a for a in daten["auftraege"] if a["id"] != auftrag_id]
    speichere_daten(daten)
    return {"status": "ok"}

@app.post("/reset-demo")
async def reset_demo():
    if os.path.exists(DB_FILE):
        os.remove(DB_FILE)
    lade_daten()
    return {"status": "ok"}

@app.post("/ask-text")
async def ask_text_endpoint(anfrage: TextAnfrage):
    return verarbeite_anfrage(anfrage.frage.strip(), anfrage.branche, anfrage.absender.strip())

@app.post("/transcribe")
async def transcribe_and_answer(file: UploadFile = File(...), branche: str = "arzt", absender: str = ""):
    audio_bytes = await file.read()
    recognizer = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio_data = recognizer.record(source)
    try:
        user_text = recognizer.recognize_google(audio_data, language="de-DE")
    except sr.UnknownValueError:
        return {
            "status": "error",
            "text": "",
            "answer": "Ich habe Sie leider nicht verstanden. Bitte drücken Sie auf den roten Knopf und sprechen Sie etwas deutlicher.",
            "auftrag_erstellt": False
        }
    except sr.RequestError as e:
        return {
            "status": "error",
            "text": "",
            "answer": f"Technischer Fehler bei der Spracherkennung: {e}",
            "auftrag_erstellt": False
        }
    return verarbeite_anfrage(user_text, branche, absender)
