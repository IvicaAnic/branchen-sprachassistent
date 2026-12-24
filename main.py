from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

app = FastAPI()
client = genai.Client()

DB_FILE = "branchen_demo.json"
WOCHENTAGE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]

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

def verarbeite_anfrage(user_text: str, branche: str, absender_input: str) -> dict:
    jetzt = datetime.now(ZoneInfo("Europe/Berlin"))
    heute_iso = jetzt.strftime("%Y-%m-%d")
    morgen_iso = (jetzt + timedelta(days=1)).strftime("%Y-%m-%d")
    wochentag = WOCHENTAGE[jetzt.weekday()]
    cfg = BRANCHEN_CONFIG.get(branche, BRANCHEN_CONFIG["arzt"])
    daten = lade_daten()

    belegte = [
        f"{a['datum']} um {a['uhrzeit']} ({a['anliegen']})"
        for a in daten["auftraege"]
        if a["branche"] == branche and a["status"] != "Storniert"
    ]

    prompt = f"""{cfg["prompt_rolle"]}
Aktuelles Datum: {wochentag}, {heute_iso} (Morgen ist {morgen_iso}, aktuelles Jahr ist {jetzt.year}).
Betrieb: {cfg["titel"]}
Wichtige Infos: {cfg["info_daten"]}
Mögliche Uhrzeiten: {', '.join(daten['zeitslots'])}
Bereits belegte Termine in dieser Branche: {', '.join(belegte) if belegte else 'Keine'}
Bekannter Name/Kennzeichen/Wohnung des Nutzers: "{absender_input if absender_input else 'Nicht angegeben'}"
Aussage des Nutzers: "{user_text}"

Aufgaben:
1. Antworte freundlich, kurz und leicht verständlich in 'antwort_text' (OHNE Sternchen *, Rauten # oder Sonderzeichen).
2. Wenn der Nutzer einen Termin buchen, ein Rezept bestellen oder einen Schaden melden möchte, setze 'ist_auftrag' auf true.
3. Trage das gewünschte Datum als YYYY-MM-DD in 'erkanntes_datum' ein (falls kein Jahr genannt wird, nutze {jetzt.year}; falls kein Tag genannt wurde, nutze {morgen_iso}) und die Uhrzeit als HH:MM in 'erkannte_uhrzeit' (z.B. "10:00" oder "10:30").
4. Fasse das Anliegen knapp in 'zusammenfassung' zusammen und übernehme Name/Kennzeichen/Wohnung in 'absender_info'.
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
                "answer": "Entschuldigung, es gibt gerade eine kurze Störung. Bitte versuchen Sie es gleich noch einmal."
            }

    if ergebnis.get("ist_auftrag"):
        neue_id = max([a["id"] for a in daten["auftraege"]], default=0) + 1
        final_absender = ergebnis.get("absender_info") or absender_input or "Sprach-Anrufer"
        final_datum = ergebnis.get("erkanntes_datum") or morgen_iso
        final_zeit = ergebnis.get("erkannte_uhrzeit") or "10:30"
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
    bereits_belegt = any(
        a["branche"] == auftrag.branche and a["datum"] == auftrag.datum and a["uhrzeit"] == auftrag.uhrzeit and a["status"] != "Storniert"
        for a in daten["auftraege"]
    )
    if bereits_belegt:
        return {"status": "error", "answer": f"Dieser Termin am {auftrag.datum} um {auftrag.uhrzeit} Uhr ist leider schon vergeben."}

    neue_id = max([a["id"] for a in daten["auftraege"]], default=0) + 1
    daten["auftraege"].append({
        "id": neue_id,
        "branche": auftrag.branche,
        "branche_name": auftrag.branche_name,
        "absender": auftrag.absender or "App-Nutzer",
        "anliegen": auftrag.anliegen,
        "datum": auftrag.datum,
        "uhrzeit": auftrag.uhrzeit,
        "status": "Offen"
    })
    speichere_daten(daten)
    return {
        "status": "ok",
        "answer": f"Vielen Dank! Ihr Termin für {auftrag.anliegen} am {auftrag.datum} um {auftrag.uhrzeit} Uhr wurde fest eingetragen."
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
            "answer": "Ich habe Sie leider nicht verstanden. Bitte drücken Sie auf den roten Knopf und sprechen Sie etwas deutlicher."
        }
    except sr.RequestError as e:
        return {
            "status": "error",
            "text": "",
            "answer": f"Technischer Fehler bei der Spracherkennung: {e}"
        }
    return verarbeite_anfrage(user_text, branche, absender)
