from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from google import genai
import speech_recognition as sr
import json
import io
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

app = FastAPI()
client = genai.Client()

DB_FILE = "branchen_demo.json"

BRANCHEN_CONFIG = {
    "arzt": {
        "titel": "Hausarztpraxis Dr. Weber",
        "info_daten": "Sprechzeiten: Mo-Fr 08:00-12:00 Uhr, Mo/Do 15:00-18:00 Uhr. Rezepte sind am Folgetag ab 10 Uhr abholbereit. Notdienst am Wochenende: 116 117.",
        "prompt_rolle": "Du bist ein freundlicher, geduldiger KI-Telefonassistent einer Arztpraxis für oft ältere Patienten."
    },
    "kfz": {
        "titel": "Auto-Service Schmidt (KFZ & Reifen)",
        "info_daten": "Öffnungszeiten: Mo-Fr 07:30-17:30 Uhr. Reifenwechsel inkl. Einlagerung: 49 Euro. HU/TÜV immer Dienstags und Donnerstags ab 8 Uhr. Leihwagen: 25 Euro/Tag.",
        "prompt_rolle": "Du bist ein freundlicher KI-Serviceberater einer KFZ-Werkstatt. Du hilfst bei Terminen, Reifenwechsel und Reparaturanfragen."
    },
    "immo": {
        "titel": "ImmoCare Hausverwaltung",
        "info_daten": "Bürozeiten: Mo-Fr 09:00-16:00 Uhr. Bei Wasserrohrbruch oder Heizungsausfall im Winter leiten wir den Auftrag sofort als Eilauftrag an unseren Notdienst weiter.",
        "prompt_rolle": "Du bist ein hilfsbereiter KI-Assistent einer Hausverwaltung. Du nimmst Schadensmeldungen (Heizung, Wasser, Elektrik, Schlüssel) strukturiert mit Wohnungsnummer/Adresse auf."
    },
    "fewo": {
        "titel": "Adria Apartments Dalmatien",
        "info_daten": "Check-in ab 14:00 Uhr (Türcode wird am Anreisetag freigeschaltet), Check-out bis 10:00 Uhr. WLAN: Adria_Guest / Passwort: Sonne2026. Strand ist 150 Meter entfernt.",
        "prompt_rolle": "Du bist ein herzlicher KI-Concierge für Ferienwohnungen in Dalmatien. Du beantwortest Fragen zu Check-in, WLAN, Klima und nimmst Wünsche der Gäste auf."
    }
}

def lade_daten():
    if not os.path.exists(DB_FILE):
        daten = {
            "auftraege": [
                {"id": 1, "branche": "arzt", "branche_name": "Arztpraxis", "absender": "Frau Schneider (Geb. 14.05.1952)", "anliegen": "Folgerezept Blutdrucktabletten (Ramipril 5mg)", "zeit": "09:15", "status": "Offen"},
                {"id": 2, "branche": "kfz", "branche_name": "KFZ-Werkstatt", "absender": "Herr Becker (Kennzeichen S-AB 123)", "anliegen": "Termin für Sommerreifen-Wechsel inkl. Wuchten", "zeit": "10:05", "status": "Offen"},
                {"id": 3, "branche": "immo", "branche_name": "Hausverwaltung", "absender": "Wohnung 4 OG rechts (Müller)", "anliegen": "Heizung im Wohnzimmer wird nicht warm", "zeit": "11:20", "status": "Offen"},
                {"id": 4, "branche": "fewo", "branche_name": "Ferienwohnung", "absender": "Apartment 3 (Familie Wagner)", "anliegen": "Klimaanlage kühlt nicht richtig + Bitte um 2 Strandtücher", "zeit": "12:10", "status": "Offen"}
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

class TextAnfrage(BaseModel):
    frage: str
    branche: str = "arzt"
    absender: str = ""

class DirekterAuftrag(BaseModel):
    branche: str
    branche_name: str
    absender: str
    anliegen: str

def verarbeite_anfrage(user_text: str, branche: str, absender_input: str) -> dict:
    jetzt = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M")
    cfg = BRANCHEN_CONFIG.get(branche, BRANCHEN_CONFIG["arzt"])
    daten = lade_daten()

    prompt = f"""{cfg["prompt_rolle"]}
Betrieb: {cfg["titel"]}
Wichtige Infos zu diesem Betrieb: {cfg["info_daten"]}
Bekannter Name/Kennzeichen/Wohnung des Nutzers: "{absender_input if absender_input else 'Nicht angegeben'}"
Aussage des Nutzers: "{user_text}"

Aufgaben:
1. Antworte freundlich, kurz und leicht verständlich in 'antwort_text' (OHNE Sternchen *, Rauten # oder Sonderzeichen, damit die Sprachausgabe flüssig vorliest).
2. Wenn der Nutzer ein Rezept bestellt, einen Termin wünscht, einen Schaden meldet oder einen Service anfordert, setze 'ist_auftrag' auf true und fasse das Anliegen knapp in 'zusammenfassung' zusammen.
3. Wenn es nur eine allgemeine Info-Frage ist (z.B. Öffnungszeiten, WLAN, Preise), setze 'ist_auftrag' auf false.
4. Falls der Nutzer seinen Namen, Kennzeichen oder Wohnungs-/Apartmentnummer im Satz nennt, trage das in 'absender_info' ein.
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
        branche_labels = {"arzt": "Arztpraxis", "kfz": "KFZ-Werkstatt", "immo": "Hausverwaltung", "fewo": "Ferienwohnung"}
        daten["auftraege"].append({
            "id": neue_id,
            "branche": branche,
            "branche_name": branche_labels.get(branche, branche),
            "absender": final_absender,
            "anliegen": ergebnis.get("zusammenfassung") or user_text,
            "zeit": jetzt,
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
    jetzt = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%H:%M")
    daten = lade_daten()
    neue_id = max([a["id"] for a in daten["auftraege"]], default=0) + 1
    daten["auftraege"].append({
        "id": neue_id,
        "branche": auftrag.branche,
        "branche_name": auftrag.branche_name,
        "absender": auftrag.absender or "App-Nutzer",
        "anliegen": auftrag.anliegen,
        "zeit": jetzt,
        "status": "Offen"
    })
    speichere_daten(daten)
    return {
        "status": "ok",
        "answer": f"Vielen Dank! Ihr Auftrag ({auftrag.anliegen}) wurde direkt an {auftrag.branche_name} übermittelt."
    }

@app.post("/erledigt/{auftrag_id}")
async def markiere_erledigt(auftrag_id: int):
    daten = lade_daten()
    for a in daten["auftraege"]:
        if a["id"] == auftrag_id:
            a["status"] = "Erledigt"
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
